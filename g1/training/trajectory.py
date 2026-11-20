"""Trajectory-sized accumulation around the upstream Transformers Trainer.

The objective is a mean over trajectories, each containing a token mean over
its assistant continuations. This is explicit, and is not a claim about the
unpublished paper loss weighting. Only one turn graph is alive at a time.
"""
from collections import OrderedDict
import math
import time

from g1.contracts import ContractError

LOSS_OBJECTIVE = "mean_trajectories(mean_assistant_tokens_within_trajectory)"


def group_trajectories(rows):
    groups = OrderedDict()
    for row in rows:
        key = row.get("trajectory_id")
        index, count = row.get("trajectory_step_index"), row.get("trajectory_step_count")
        if not isinstance(key, str) or not key or type(index) is not int or type(count) is not int or not 0 <= index < count:
            raise ContractError("Every step needs a trajectory ID and valid index/count")
        if type(row.get("supervised_tokens")) is not int or row["supervised_tokens"] <= 0:
            raise ContractError("Each trajectory step needs verified supervised_tokens")
        groups.setdefault(key, []).append(row)
    result = []
    for key, steps in groups.items():
        steps = sorted(steps, key=lambda row: row["trajectory_step_index"])
        if [row["trajectory_step_index"] for row in steps] != list(range(len(steps))) or any(row["trajectory_step_count"] != len(steps) for row in steps):
            raise ContractError("Incomplete or duplicate trajectory steps")
        result.append({"trajectory_id": key, "steps": steps,
                       "supervised_tokens": sum(row["supervised_tokens"] for row in steps)})
    if not result:
        raise ContractError("No trajectories to train")
    return result


def trajectory_collator(items):
    if len(items) != 1:
        raise ContractError("One complete trajectory per microbatch is required")
    # Keep rows on CPU; image tensors are materialized one turn at a time.
    return {"trajectory": items[0]}


def trajectory_training_step(trainer, model, inputs, num_items_in_batch=None):
    """Trainer.training_step implementation, separated for CPU regression tests."""
    import torch
    model.train()
    if callable(getattr(trainer.optimizer, "train", None)):
        trainer.optimizer.train()
    trajectory = inputs["trajectory"]
    denominator = trajectory["supervised_tokens"]
    accumulation = trainer.current_gradient_accumulation_steps
    detached = None
    for row in trajectory["steps"]:
        if time.monotonic() - trainer.g1_started > trainer.g1_max_seconds:
            raise TimeoutError("Training wall-time limit reached between trajectory turns")
        batch = trainer.g1_step_collator([row])
        tokens = int((batch["labels"] != -100).sum().item())
        if tokens != row["supervised_tokens"]:
            raise ContractError("Supervised token count drifted from native export")
        input_tokens = int(batch["input_ids"].numel())
        batch = trainer._prepare_inputs(batch)
        with trainer.compute_loss_context_manager():
            loss = model(**batch).loss
        if loss.ndim or not torch.isfinite(loss).item():
            raise ContractError("Nonfinite or nonscalar trajectory turn loss")
        scaled = loss * (tokens / denominator) / accumulation
        # Accelerate divides by its configured GA value, while the final group
        # may contain fewer trajectories. Cancel that fixed divisor; use the
        # actual group size above for both gradients and reported loss.
        trainer.accelerator.backward(scaled * trainer.accelerator.gradient_accumulation_steps)
        detached = scaled.detach() if detached is None else detached + scaled.detach()
        trainer.g1_counts["supervised_tokens"] += tokens
        trainer.g1_counts["input_tokens"] += input_tokens
        trainer.g1_counts["visual_inputs"] += len(row["image_paths"])
        trainer.g1_counts["turns"] += 1
        del batch, loss, scaled
    trainer.g1_counts["trajectories"] += 1
    return detached


def make_trajectory_trainer_class():
    from transformers import Trainer

    class TrajectoryTrainer(Trainer):
        training_step = trajectory_training_step

    return TrajectoryTrainer


def expected_updates(trajectories, epochs, accumulation):
    """Preserve the last partial batch in each epoch; never silently drop data."""
    return epochs * math.ceil(trajectories / accumulation)
