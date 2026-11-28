"""Unit tests for Stage 0 SFT upgrades: token-mean loss, DDP sharding/no_sync, and S-LoRA configs."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from g1.contracts import ContractError, load_config
from g1.training.acceptance import ALL_TARGETS, ATTN_MLP7_TARGETS, SAFE8_TARGETS
from g1.training.config import resume_identity, validate_config
from g1.training.trajectory import (
    LOSS_OBJECTIVE,
    TOKEN_LOSS_OBJECTIVE,
    TrajectoryLengthSampler,
    group_trajectories,
    trajectory_collator,
    trajectory_training_step,
)


def _base_config():
    return load_config(Path(__file__).parents[2] / "configs/sft/real_cua_pilot.json")


def _row(key, index, count, tokens, prompt_tokens=2, target_ids=None):
    return {
        "trajectory_id": key,
        "trajectory_step_index": index,
        "trajectory_step_count": count,
        "supervised_tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "image_paths": ["image"],
        "sample_id": f"{key}:{index}",
        "target_ids": target_ids or [1] * tokens,
    }


def test_slora_stage_accepts_validated_target_profiles_and_token_loss():
    cfg = _base_config()
    for profile in (ALL_TARGETS, SAFE8_TARGETS, ATTN_MLP7_TARGETS):
        slora = {
            **cfg,
            "stage": "slora",
            "expected_trajectories": 5000,
            "num_train_epochs": 2,
            "max_steps": -1,
            "microbatch_size": 2,
            "gradient_accumulation_steps": 4,
            "lora_rank": 64,
            "lora_alpha": 128,
            "lora_target_modules": sorted(profile),
            "loss_objective": TOKEN_LOSS_OBJECTIVE,
            "dataloader_num_workers": 4,
            "require_fast_kernels": True,
            "skip_reload_generation": True,
            "init_adapter_path": "results/stage1-general/adapter",
        }
        validated = validate_config(slora)
        assert validated["loss_objective"] == TOKEN_LOSS_OBJECTIVE
        assert resume_identity(validated, "h") != resume_identity({**slora, "init_adapter_path": None}, "h")

    with pytest.raises(ContractError):
        validate_config({**cfg, "stage": "slora", "lora_target_modules": ["q_proj", "v_proj"]})
    with pytest.raises(ContractError):
        validate_config({**cfg, "stage": "slora", "loss_objective": "unknown_loss"})


def test_token_averaged_loss_and_ddp_scaling_match_exact_global_gradient():
    torch = pytest.importorskip("torch")
    from accelerate import Accelerator
    from g1.training.data import ActionCollator

    class TinyWithNoSync(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4) / 8)
            self.sync_calls = []
            self._in_no_sync = False

        @contextmanager
        def no_sync(self):
            prev = self._in_no_sync
            self._in_no_sync = True
            try:
                yield
            finally:
                self._in_no_sync = prev

        def forward(self, input_ids, labels=None, logits_to_keep=0, **kwargs):
            logits = self.weight[input_ids][:, -logits_to_keep:]
            self.sync_calls.append(not self._in_no_sync)
            return SimpleNamespace(loss=None, logits=logits)

    class Collator(ActionCollator):
        def __call__(self, rows):
            item = rows[0]
            ids = [0] * item["prompt_tokens"] + item["target_ids"]
            return {
                "input_ids": torch.tensor([ids]),
                "labels": torch.tensor([[-100] * item["prompt_tokens"] + item["target_ids"]]),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }

    # Unequal turn counts and unequal supervised token counts across 4 trajectories:
    # a: 2 turns (2 + 1 = 3 tokens), b: 1 turn (1 token), c: 3 turns (1+2+1 = 4 tokens), d: 1 turn (2 tokens)
    groups = group_trajectories([
        _row("a", 0, 2, 2, 2, [1, 2]),
        _row("a", 1, 2, 1, 3, [1]),
        _row("b", 0, 1, 1, 4, [2]),
        _row("c", 0, 3, 1, 2, [2]),
        _row("c", 1, 3, 2, 2, [1, 2]),
        _row("c", 2, 3, 1, 3, [1]),
        _row("d", 0, 1, 2, 2, [2, 1]),
    ])
    total_tokens = sum(g["supervised_tokens"] for g in groups)
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))

    # Exact global reference token-averaged cross-entropy
    ref_model = TinyWithNoSync()
    ref_losses = []
    for g in groups:
        for s in g["steps"]:
            ids = torch.tensor([[0] * s["prompt_tokens"] + s["target_ids"]])
            logits = ref_model(ids, logits_to_keep=s["supervised_tokens"] + 1).logits[:, :-1]
            labels = torch.tensor([s["target_ids"]])
            ref_losses.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum"))
    ref_loss = sum(ref_losses) / total_tokens
    ref_loss.backward()

    # Simulate 2-rank DDP: rank 0 gets [a, b] (max 2 turns), rank 1 gets [c, d] (max 3 turns)
    rank_grads = []
    rank_losses = []
    for rank_groups in ([groups[:2]], [groups[2:]]):
        m = TinyWithNoSync()
        trainer = SimpleNamespace(
            optimizer=None,
            accelerator=Accelerator(cpu=True, gradient_accumulation_steps=3),
            current_gradient_accumulation_steps=1,
            g1_started=time.monotonic(),
            g1_max_seconds=100,
            g1_step_collator=Collator(processor),
            _prepare_inputs=lambda b: b,
            compute_loss_context_manager=nullcontext,
            g1_counts=dict.fromkeys(["supervised_tokens", "input_tokens", "visual_inputs", "turns", "trajectories"], 0),
            g1_loss_objective=TOKEN_LOSS_OBJECTIVE,
        )
        batch = trajectory_collator(rank_groups[0])
        batch["update_tokens"] = total_tokens
        batch["is_last_microbatch_in_update"] = True
        batch["world_size"] = 2
        loss = trajectory_training_step(trainer, m, batch, num_items_in_batch=len(groups))
        # Crucially: EVERY rank must execute EXACTLY ONE synced backward regardless of unequal turn counts!
        assert sum(m.sync_calls) == 1
        assert m.sync_calls[-1] is True
        rank_grads.append(m.weight.grad)
        rank_losses.append(loss)

    ddp_avg_grad = (rank_grads[0] + rank_grads[1]) / 2
    ddp_avg_loss = (rank_losses[0] + rank_losses[1]) / 2
    torch.testing.assert_close(ddp_avg_grad, ref_model.weight.grad)
    torch.testing.assert_close(ddp_avg_loss, ref_loss.detach())


def test_distributed_length_sampler_balances_ranks_evenly():
    from torch.utils.data import BatchSampler
    from accelerate.data_loader import BatchSamplerShard

    groups = group_trajectories([
        _row(str(i), step, (i % 5) + 1, 2, prompt_tokens=10 + i)
        for i in range(33)
        for step in range((i % 5) + 1)
    ])
    # All ranks construct identical full-epoch super-block sampler; Accelerate's BatchSamplerShard
    # deals consecutive microbatches round-robin across ranks without double-sharding.
    sampler = TrajectoryLengthSampler(groups, batch_size=2, seed=42, rank=0, world_size=4)
    assert len(sampler) == 40  # 33 padded to multiple of batch_size*world_size (8) -> 40
    per_rank_ep0 = []
    for r in range(4):
        bs = BatchSampler(sampler, batch_size=2, drop_last=False)
        shard = BatchSamplerShard(bs, num_processes=4, process_index=r, split_batches=False, even_batches=True)
        batches = list(shard)
        assert len(batches) == 5  # 10 trajectories per rank = 40 total across 4 ranks
        per_rank_ep0.append([x for b in batches for x in b])
    covered = set().union(*per_rank_ep0)
    assert covered == set(range(33))
    # Different epochs reshuffle deterministically
    ep0_order = list(sampler)
    sampler.set_epoch(1)
    ep1_order = list(sampler)
    assert ep0_order != ep1_order
    # Also verify MBS=1 length grouping is permitted for slora stage
    cfg = _base_config()
    slora_mbs1 = {
        **cfg,
        "stage": "slora",
        "expected_trajectories": 5000,
        "num_train_epochs": 2,
        "max_steps": -1,
        "microbatch_size": 1,
        "gradient_accumulation_steps": 8,
        "trajectory_grouping": "length",
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_target_modules": sorted(SAFE8_TARGETS),
        "loss_objective": TOKEN_LOSS_OBJECTIVE,
    }
    assert validate_config(slora_mbs1)["trajectory_grouping"] == "length"
