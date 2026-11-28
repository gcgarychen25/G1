"""Trajectory-sized accumulation around the upstream Transformers Trainer.

The objective is a mean over trajectories, each containing a token mean over
its assistant continuations. This is explicit, and is not a claim about the
unpublished paper loss weighting.
"""
from collections import OrderedDict
from contextlib import nullcontext
from itertools import chain, zip_longest
import math
import random
import time

from g1.contracts import ContractError

LOSS_OBJECTIVE = "mean_trajectories(mean_assistant_tokens_within_trajectory)"
TOKEN_LOSS_OBJECTIVE = "mean_assistant_tokens"
VALID_LOSS_OBJECTIVES = frozenset({LOSS_OBJECTIVE, TOKEN_LOSS_OBJECTIVE})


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
    # Keep rows on CPU; image tensors are materialized one turn at a time.
    return {"trajectory": items[0]} if len(items) == 1 else {"trajectories": items}


class TrajectoryLengthSampler:
    """Group similarly sized trajectories, then shuffle whole groups per epoch.

    For multi-rank DDP (`world_size > 1`), HuggingFace Accelerate wraps the
    DataLoader in `BatchSamplerShard` (round-robin `batch_idx % world_size == rank`).
    To avoid double-sharding AND eliminate cross-rank turn-length stragglers,
    this sampler yields the full epoch arranged in length-matched super-blocks
    of `batch_size * world_size` trajectories, shuffling whole super-blocks per
    epoch so all ranks receive matching turn counts on every microbatch.
    """

    def __init__(self, trajectories, batch_size, seed, *, rank=0, world_size=1):
        def length_key(index):
            steps = trajectories[index]["steps"]
            return len(steps), max(step["prompt_tokens"] + step["supervised_tokens"] for step in steps)

        ordered = sorted(range(len(trajectories)), key=length_key)
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0
        if world_size > 1:
            unit = batch_size * world_size
            padded_total = math.ceil(len(ordered) / unit) * unit
            if padded_total > len(ordered):
                ordered = ordered + [ordered[i % len(ordered)] for i in range(padded_total - len(ordered))]
            self.groups = [ordered[i:i + unit] for i in range(0, len(ordered), unit)]
            self.tail = []
            self.size = len(ordered)
        else:
            complete = len(ordered) // batch_size * batch_size
            self.groups = [ordered[i:i + batch_size] for i in range(0, complete, batch_size)]
            self.tail = ordered[complete:]
            self.size = len(ordered)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = self.groups.copy()
        rng.shuffle(groups)
        if self.world_size > 1:
            unit_mbs = len(groups[0]) // self.world_size if groups else 1
            out = []
            for block in groups:
                chunks = [block[i:i + unit_mbs] for i in range(0, len(block), unit_mbs)]
                rng.shuffle(chunks)
                out.extend(chain.from_iterable(chunks))
            return iter(out)
        # Keep the short group last so the DataLoader preserves its boundary.
        return chain.from_iterable([*groups, self.tail])

    def __len__(self):
        return self.size


def _batched_trajectory_step(
    trainer,
    model,
    trajectories,
    update_trajectories,
    *,
    update_tokens=None,
    is_last_microbatch=True,
    world_size=1,
    loss_objective=LOSS_OBJECTIVE,
):
    import torch
    from torch.nn.functional import cross_entropy

    update_loss = None
    turn_groups = list(zip_longest(*(trajectory["steps"] for trajectory in trajectories)))
    for turn_idx, turns in enumerate(turn_groups):
        if time.monotonic() - trainer.g1_started > trainer.g1_max_seconds:
            raise TimeoutError("Training wall-time limit reached between trajectory turns")
        active = [(row, trajectory["supervised_tokens"])
                  for row, trajectory in zip(turns, trajectories) if row is not None]
        rows, denominators = zip(*active)
        batch = trainer.g1_step_collator.batch_turns(rows)
        counts = [row["supervised_tokens"] for row in rows]
        if (batch["labels"] != -100).sum(dim=1).tolist() != counts:
            raise ContractError("Supervised token count drifted from native export")
        width = max(counts) + 1
        batch = trainer._prepare_inputs(batch)
        labels = batch.pop("labels")[:, -width + 1:]
        is_final_turn_of_update = is_last_microbatch and (turn_idx == len(turn_groups) - 1)
        sync_ctx = (
            model.no_sync()
            if world_size > 1 and not is_final_turn_of_update and hasattr(model, "no_sync")
            else nullcontext()
        )
        with sync_ctx:
            with trainer.compute_loss_context_manager():
                # Left padding aligns the response ends. Only the logits that
                # predict assistant tokens are needed, avoiding a full vocab
                # projection over the much longer image and prompt context.
                logits = model(**batch, logits_to_keep=width, use_cache=False).logits[:, :-1]
                losses = cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                                       ignore_index=-100, reduction="none").reshape_as(labels)
                if loss_objective == TOKEN_LOSS_OBJECTIVE:
                    if not update_tokens or update_tokens <= 0:
                        raise ContractError("Token-averaged loss requires positive update_tokens")
                    scaled = losses.sum() * (world_size / update_tokens)
                else:
                    weights = torch.tensor(denominators, dtype=torch.float32, device=labels.device)
                    scaled = (losses.sum(dim=1) / weights).sum() * (world_size / update_trajectories)
            if not torch.isfinite(scaled).item():
                raise ContractError("Nonfinite batched trajectory loss")
            trainer.accelerator.backward(scaled * trainer.accelerator.gradient_accumulation_steps)
        update_loss = scaled.detach() if update_loss is None else update_loss + scaled.detach()
        trainer.g1_counts["supervised_tokens"] += sum(counts)
        trainer.g1_counts["input_tokens"] += sum(row["prompt_tokens"] for row in rows) + sum(counts)
        trainer.g1_counts["visual_inputs"] += sum(len(row["image_paths"]) for row in rows)
        trainer.g1_counts["turns"] += len(rows)
        del logits, losses, scaled, batch
    trainer.g1_counts["trajectories"] += len(trajectories)
    return update_loss


def trajectory_training_step(trainer, model, inputs, num_items_in_batch=None):
    """Trainer.training_step implementation, separated for CPU regression tests."""
    import torch
    model.train()
    if callable(getattr(trainer.optimizer, "train", None)):
        trainer.optimizer.train()
    loss_objective = getattr(trainer, "g1_loss_objective", LOSS_OBJECTIVE)
    world_size = inputs.get("world_size", 1)
    if num_items_in_batch is not None or loss_objective == TOKEN_LOSS_OBJECTIVE or world_size > 1:
        trajectories = inputs["trajectories"] if "trajectories" in inputs else [inputs["trajectory"]]
        update_trajectories = num_items_in_batch if num_items_in_batch is not None else len(trajectories)
        update_tokens = inputs.get("update_tokens")
        if update_tokens is None and loss_objective == TOKEN_LOSS_OBJECTIVE:
            update_tokens = sum(t["supervised_tokens"] for t in trajectories)
        return _batched_trajectory_step(
            trainer,
            model,
            trajectories,
            update_trajectories,
            update_tokens=update_tokens,
            is_last_microbatch=inputs.get("is_last_microbatch_in_update", True),
            world_size=world_size,
            loss_objective=loss_objective,
        )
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
        group_trajectories_by_length = False
        log_microbatch = None
        g1_loss_objective = LOSS_OBJECTIVE
        g1_use_logits_to_keep = False

        def training_step(self, model, inputs, num_items_in_batch=None):
            if self.log_microbatch is None:
                return trajectory_training_step(self, model, inputs, num_items_in_batch)
            trajectories = inputs.get("trajectories") or [inputs["trajectory"]]
            lengths = [len(trajectory["steps"]) for trajectory in trajectories]
            progress = {
                "optimizer_step": self.state.global_step + 1,
                "microbatch": inputs["microbatch_index"],
                "microbatches_in_update": self.current_gradient_accumulation_steps,
                "trajectories": len(trajectories),
                "turns_per_trajectory": lengths,
                "forward_backward_passes": max(lengths),
                "max_turn_input_tokens": max(row["prompt_tokens"] + row["supervised_tokens"]
                                            for trajectory in trajectories for row in trajectory["steps"]),
            }
            started = time.monotonic()
            input_tokens_before = self.g1_counts["input_tokens"]
            self.log_microbatch({**progress, "event": "start"})
            try:
                loss = trajectory_training_step(self, model, inputs, num_items_in_batch)
            except Exception as exc:
                self.log_microbatch({**progress, "event": "failed",
                                     "error_type": type(exc).__name__,
                                     "duration_seconds": time.monotonic() - started})
                raise
            duration = time.monotonic() - started
            input_tokens = self.g1_counts["input_tokens"] - input_tokens_before
            self.log_microbatch({**progress, "event": "completed", "duration_seconds": duration,
                                 "input_tokens": input_tokens, "input_tokens_per_second": input_tokens / duration})
            return loss

        def _get_train_sampler(self, train_dataset=None):
            if self.group_trajectories_by_length:
                dataset = self.train_dataset if train_dataset is None else train_dataset
                seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
                return TrajectoryLengthSampler(
                    dataset,
                    self.args.per_device_train_batch_size,
                    seed,
                    rank=self.args.process_index,
                    world_size=self.args.world_size,
                )
            return super()._get_train_sampler(train_dataset)

        def get_batch_samples(self, epoch_iterator, num_batches, device):
            import torch
            batches, count = super().get_batch_samples(epoch_iterator, num_batches, device)
            local_trajs = sum(len(b["trajectories"]) if "trajectories" in b else 1 for b in batches)
            local_tokens = sum(
                t["supervised_tokens"]
                for b in batches
                for t in (b["trajectories"] if "trajectories" in b else [b["trajectory"]])
            )
            world_size = self.args.world_size
            if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
                stats = torch.tensor([local_trajs, local_tokens], dtype=torch.long, device=device)
                torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
                global_trajs, global_tokens = int(stats[0].item()), int(stats[1].item())
            else:
                global_trajs, global_tokens = local_trajs, local_tokens
            total_batches = len(batches)
            for index, batch in enumerate(batches, 1):
                batch["microbatch_index"] = index
                batch["is_last_microbatch_in_update"] = (index == total_batches)
                batch["update_tokens"] = global_tokens
                batch["world_size"] = world_size
            if (
                self.args.per_device_train_batch_size > 1
                or world_size > 1
                or self.g1_loss_objective == TOKEN_LOSS_OBJECTIVE
                or self.g1_use_logits_to_keep
            ):
                count = global_trajs
            return batches, count

    return TrajectoryTrainer


def expected_updates(trajectories, epochs, accumulation):
    """Preserve the last partial batch in each epoch; never silently drop data."""
    return epochs * math.ceil(trajectories / accumulation)
