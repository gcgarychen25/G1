"""Stage 7B/7C Qwen4-35B-A3B FSDP2 + PLE-Offload Online MoE RL Burst Learner.

Connects decoupled M1 BF16 vLLM rollouts (`0s` LoRA hot-swap) with 4x A100-80GB FSDP2
updates using the sparse-MoE objective suite (`g1.training.online_rl.moe_objective`):
  - Exact verbatim token-ID alignment (`build_exact_token_turn_tensors`): concatenates
    vLLM `prompt_token_ids` + `output_token_ids` verbatim without string re-tokenization
    (eliminating the Stage 7A `0.4961` `<think>` boundary-shift bug).
  - `logits_to_keep = r_len + 1` to avoid full-prompt `lm_head` projection (~14 GiB saved).
  - Fail-closed LoRA target discovery (`all_linear_moe` or `shared_backbone`), freezing
    MoE Router Gate (`mlp.gate`), Vision Encoder, and 41GB CPU-offloaded PLE table.
  - GSPO / CISPO / GRPO-TIS + Score Centering (`estimate_batch_tim_bias`) / TIS / R3
    stabilization against 256-expert MoE routing flips.
  - Optional `format_reward_weight` blending via `compute_qwen4_format_reward` for
    Stage 7C `Direct Zero-RL` (supports empty `--init-adapter` & frozen base KL ref).
  - Live hard drift abort guard (`mean|logp_trainer - logp_vllm| > max_engine_logp_drift`).
  - Persistent AdamW state across RL waves (`save_fsdp2_optimizer_state` / `load_fsdp2_optimizer_state`).
  - Atomic flat vLLM LoRA export (`save_fsdp2_lora_adapter`) ready for `0s` hot-swap on `M1`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from g1.training.online_rl.moe_objective import (
    MoERLConfig,
    compute_moe_turn_loss,
    compute_qwen4_format_reward,
    compute_rloo_advantages,
    estimate_batch_tim_bias,
)
from g1.training.qwen4_moe.fsdp2_runtime import (
    apply_qwen4_fsdp2,
    build_exact_token_turn_tensors,
    compute_sequence_policy_entropy,
    gather_response_logprobs,
    load_fsdp2_optimizer_state,
    load_lora_adapter_into_fsdp2,
    load_qwen4_fsdp2_model,
    save_fsdp2_lora_adapter,
    save_fsdp2_optimizer_state,
    set_fsdp2_grad_sync,
    verify_ple_cpu_offload,
)
from g1.training.qwen4_moe.lora_targets import (
    VALID_LORA_PROFILES,
    is_ple_cpu_offload_param,
    split_qwen4_lora_targets,
    summarize_trainable_params,
)


@dataclass(frozen=True)
class Qwen4MoERLConfig:
    """Validated configuration for a Stage 7B/7C Qwen4-35B-A3B FSDP2 MoE RL burst update."""

    model_path: str
    joined_jsonl: str
    images_dir: str
    output_adapter_dir: str
    init_adapter: str = ""
    ref_adapter: str = ""
    out_summary: str = ""
    init_optimizer: str = ""
    output_optimizer: str = ""
    lora_profile: str = "all_linear_moe"
    include_deltanet_in_proj: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    adapter_name: str = "policy"
    lr: float = 2e-5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    weight_decay: float = 0.01
    ppo_epochs: int = 1
    tasks_per_step: int = 2
    max_grad_norm: float = 0.5
    max_seq_len: int = 32768
    max_turns_per_episode: int = 42
    seed: int = 42
    mp_dtype: str = "bfloat16"
    reshard_after_forward: bool = True
    enable_grad_ckpt: bool = True
    host_ram_gb: float = 256.0
    attn_implementation: str = "sdpa"
    experts_implementation: str = "auto"
    local_files_only: bool = True
    ple_cache_path: str = ""
    # MoE RL objective hyperparameters (forwarded 1:1 to MoERLConfig)
    policy_loss_mode: str = "gspo"
    tim_correction_mode: str = "score_centering"
    advantage_mode: str = "grpo_std"
    loss_norm_mode: str = "trajectory_mean"
    eps_low: float = 0.20
    eps_high: float = 0.28
    cispo_eps_low: float = 0.20
    cispo_eps_high: float = 0.28
    tis_cap: float = 2.0
    dual_clip_c: float = 3.0
    score_center_clip: float = 2.0
    beta_kl: float = 0.002
    min_valid_group: int = 2
    var_eps: float = 1e-6
    format_reward_weight: float = 0.0
    require_think_format: bool = True
    max_engine_logp_drift: float = 0.25

    def to_moe_rl_config(self) -> MoERLConfig:
        cfg = MoERLConfig(
            policy_loss_mode=self.policy_loss_mode,
            tim_correction_mode=self.tim_correction_mode,
            advantage_mode=self.advantage_mode,
            loss_norm_mode=self.loss_norm_mode,
            eps_low=self.eps_low,
            eps_high=self.eps_high,
            cispo_eps_low=self.cispo_eps_low,
            cispo_eps_high=self.cispo_eps_high,
            tis_cap=self.tis_cap,
            dual_clip_c=self.dual_clip_c,
            score_center_clip=self.score_center_clip,
            beta_kl=self.beta_kl,
            min_valid_group=self.min_valid_group,
            var_eps=self.var_eps,
            format_reward_weight=self.format_reward_weight,
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.model_path or not self.model_path.strip():
            raise ValueError("model_path must be non-empty")
        if not self.joined_jsonl or not self.joined_jsonl.strip():
            raise ValueError("joined_jsonl must be non-empty")
        if not self.output_adapter_dir or not self.output_adapter_dir.strip():
            raise ValueError("output_adapter_dir must be non-empty")
        if self.lora_profile not in VALID_LORA_PROFILES:
            raise ValueError(
                f"Unsupported lora_profile={self.lora_profile!r}; expected one of {sorted(VALID_LORA_PROFILES)}"
            )
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise ValueError(f"lora_r ({self.lora_r}) and lora_alpha ({self.lora_alpha}) must be >= 1")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError(f"lora_dropout must lie in [0, 1), got {self.lora_dropout}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if not (0.0 < self.adam_beta1 < 1.0 and 0.0 < self.adam_beta2 < 1.0):
            raise ValueError(f"Adam betas must lie in (0, 1), got ({self.adam_beta1}, {self.adam_beta2})")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.ppo_epochs < 1:
            raise ValueError(f"ppo_epochs must be >= 1, got {self.ppo_epochs}")
        if self.tasks_per_step < 0:
            raise ValueError(f"tasks_per_step must be >= 0, got {self.tasks_per_step}")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}")
        if self.max_seq_len < 16:
            raise ValueError(f"max_seq_len must be >= 16, got {self.max_seq_len}")
        if self.max_turns_per_episode < 1:
            raise ValueError(f"max_turns_per_episode must be >= 1, got {self.max_turns_per_episode}")
        if self.mp_dtype not in {"bfloat16", "float16"}:
            raise ValueError(f"Unsupported mp_dtype={self.mp_dtype!r}")
        if self.host_ram_gb <= 0.0:
            raise ValueError(f"host_ram_gb must be > 0, got {self.host_ram_gb}")
        if self.max_engine_logp_drift <= 0.0:
            raise ValueError(f"max_engine_logp_drift must be > 0, got {self.max_engine_logp_drift}")
        # Delegate objective invariant checks to MoERLConfig.
        self.to_moe_rl_config()

    def torch_mp_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.mp_dtype == "bfloat16" else torch.float16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreparedMoERLTurn:
    """Single active RL turn storing exact verbatim vLLM prompt & output token IDs."""

    episode_key: str
    task_id: str
    sample_idx: int
    turn_idx: int
    advantage: float
    turn_weight: float
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    vllm_logprobs: list[float]
    image_paths: list[str]
    response_text: str = ""
    episode_total_tokens: int = 0
    is_offpolicy: bool = False
    is_done_call: bool = False


def _resolve_turn_image_paths(turn: dict[str, Any], images_dir: Path) -> list[str]:
    if isinstance(turn.get("image_paths"), list) and turn["image_paths"]:
        out: list[str] = []
        for raw_p in turn["image_paths"]:
            p = Path(str(raw_p))
            out.append(str(p if p.is_absolute() else (images_dir / p)))
        return out
    return [str(images_dir / f"{sha}.png") for sha in (turn.get("image_sha256s") or [])]


def _episode_format_reward(
    ep: dict[str, Any],
    *,
    max_turns_per_episode: int,
    require_think: bool,
    format_reward_fn: Callable[..., float],
) -> float:
    turns = (ep.get("turns") or [])[:max_turns_per_episode]
    if not turns:
        return 0.0
    scores: list[float] = []
    for t in turns:
        resp_text = t.get("response_text")
        if resp_text is None:
            resp_text = t.get("output_text", "")
        scores.append(float(format_reward_fn(str(resp_text), require_think=require_think)))
    return sum(scores) / float(len(scores))


def prepare_moe_rl_turns(
    episodes: list[dict[str, Any]],
    images_dir: Path,
    cfg: Qwen4MoERLConfig,
    *,
    format_reward_fn: Callable[..., float] = compute_qwen4_format_reward,
) -> tuple[list[PreparedMoERLTurn], dict[str, Any]]:
    """Group episodes by ``task_id``, optionally blend Qwen4 format rewards, and flatten exact-token turns.

    Strictly requires exact ``prompt_token_ids`` and ``output_token_ids`` on every kept turn
    (never silently falling back to string re-tokenization).
    """
    moe_cfg = cfg.to_moe_rl_config()
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_task[str(ep["task_id"])].append(ep)

    turns: list[PreparedMoERLTurn] = []
    n_tasks = len(by_task)
    n_active_tasks = 0
    n_dropped_zero_var = 0
    n_dropped_insufficient = 0
    n_active_episodes = 0
    n_masked_invalid = 0
    n_unmatched_skipped = 0
    n_missing_prompt_ids_skipped = 0
    pos_tokens = 0
    neg_tokens = 0
    fmt_scores_all: list[float] = []

    fmt_w = float(cfg.format_reward_weight)

    for task_id in sorted(by_task):
        group = sorted(by_task[task_id], key=lambda e: int(e.get("sample_idx", 0)))
        rewards: list[float | None] = []
        valid_mask: list[bool] = []
        for ep in group:
            is_valid = bool(ep.get("valid", False)) and bool(ep.get("all_turns_matched", True))
            if not ep.get("all_turns_matched", True):
                n_unmatched_skipped += 1
            if not is_valid:
                n_masked_invalid += 1
            valid_mask.append(is_valid)
            if not is_valid or ep.get("episode_return") is None:
                rewards.append(None)
                continue
            env_r = float(ep["episode_return"])
            if fmt_w > 0.0:
                ep_fmt = _episode_format_reward(
                    ep,
                    max_turns_per_episode=cfg.max_turns_per_episode,
                    require_think=cfg.require_think_format,
                    format_reward_fn=format_reward_fn,
                )
                fmt_scores_all.append(ep_fmt)
                blended_r = (1.0 - fmt_w) * env_r + fmt_w * ep_fmt
                rewards.append(blended_r)
            else:
                rewards.append(env_r)

        advs, is_active = compute_rloo_advantages(
            rewards,
            valid_mask,
            advantage_mode=moe_cfg.advantage_mode,
            min_valid_group=moe_cfg.min_valid_group,
            var_eps=moe_cfg.var_eps,
        )
        if not is_active:
            if sum(1 for v in valid_mask if v) < moe_cfg.min_valid_group:
                n_dropped_insufficient += 1
            else:
                n_dropped_zero_var += 1
            continue

        n_active_tasks += 1
        for ep, adv, is_valid in zip(group, advs, valid_mask):
            if not is_valid or abs(adv) <= 1e-12:
                continue
            ep_turns = (ep.get("turns") or [])[: cfg.max_turns_per_episode]
            if not ep_turns:
                continue
            ep_is_offpolicy = bool(ep.get("is_offpolicy", False))
            valid_turn_tuples: list[tuple[int, dict[str, Any], list[int], list[int], list[float]]] = []
            for idx, t in enumerate(ep_turns):
                prompt_ids = [int(x) for x in (t.get("prompt_token_ids") or [])]
                if not prompt_ids:
                    n_missing_prompt_ids_skipped += 1
                    continue
                out_ids = [int(x) for x in (t.get("output_token_ids") or [])]
                if not out_ids:
                    continue
                if ep_is_offpolicy:
                    vllm_lps = [0.0] * len(out_ids)
                else:
                    vllm_lps = [float(x) for x in (t.get("output_logprobs") or [])]
                    if len(out_ids) != len(vllm_lps):
                        continue
                valid_turn_tuples.append((idx, t, prompt_ids, out_ids, vllm_lps))

            if not valid_turn_tuples:
                continue

            ep_total_tokens = sum(len(out_ids) for _, _, _, out_ids, _ in valid_turn_tuples)
            n_active_episodes += 1
            ep_tag = "teacher" if ep_is_offpolicy else f"s{int(ep.get('sample_idx', 0)):02d}"

            for idx, t, prompt_ids, out_ids, vllm_lps in valid_turn_tuples:
                img_paths = _resolve_turn_image_paths(t, images_dir)
                if adv > 0.0:
                    pos_tokens += len(out_ids)
                else:
                    neg_tokens += len(out_ids)

                turns.append(
                    PreparedMoERLTurn(
                        episode_key=f"{task_id}#{ep_tag}",
                        task_id=task_id,
                        sample_idx=int(ep.get("sample_idx", 0)),
                        turn_idx=int(t.get("turn_idx", idx)),
                        advantage=float(adv),
                        turn_weight=float(t.get("turn_weight", 1.0)),
                        prompt_token_ids=prompt_ids,
                        output_token_ids=out_ids,
                        vllm_logprobs=vllm_lps,
                        image_paths=img_paths,
                        response_text=str(t.get("response_text", t.get("output_text", ""))),
                        episode_total_tokens=ep_total_tokens,
                        is_offpolicy=ep_is_offpolicy,
                        is_done_call=bool(t.get("is_done_call", False)),
                    )
                )

    stats: dict[str, Any] = {
        "n_tasks_total": n_tasks,
        "n_tasks_active": n_active_tasks,
        "n_tasks_dropped_zero_var": n_dropped_zero_var,
        "n_tasks_dropped_insufficient_valid": n_dropped_insufficient,
        "n_episodes_active": n_active_episodes,
        "n_episodes_masked_invalid": n_masked_invalid,
        "n_episodes_unmatched_skipped": n_unmatched_skipped,
        "n_turns_missing_prompt_ids_skipped": n_missing_prompt_ids_skipped,
        "n_turns_active": len(turns),
        "pos_advantage_tokens": pos_tokens,
        "neg_advantage_tokens": neg_tokens,
        "neg_to_pos_token_ratio": round(neg_tokens / max(1, pos_tokens), 3),
        "format_reward_weight": fmt_w,
        "mean_format_reward": round(sum(fmt_scores_all) / len(fmt_scores_all), 4) if fmt_scores_all else None,
    }
    return turns, stats


def partition_moe_task_minibatches(
    turns: list[PreparedMoERLTurn],
    tasks_per_step: int = 2,
    *,
    seed: int = 42,
) -> list[list[PreparedMoERLTurn]]:
    """Split turns into deterministic task-contiguous minibatches (never splitting a task group)."""
    if not turns:
        return []
    by_task: dict[str, list[PreparedMoERLTurn]] = defaultdict(list)
    for t in turns:
        by_task[t.task_id].append(t)
    task_ids = sorted(by_task.keys())
    if tasks_per_step <= 0 or tasks_per_step >= len(task_ids):
        return [list(turns)]

    rng = random.Random(int(seed))
    rng.shuffle(task_ids)
    batches: list[list[PreparedMoERLTurn]] = []
    for i in range(0, len(task_ids), tasks_per_step):
        chunk_turns: list[PreparedMoERLTurn] = []
        for tid in task_ids[i : i + tasks_per_step]:
            chunk_turns.extend(by_task[tid])
        batches.append(chunk_turns)
    return batches


def compute_moe_minibatch_turn_denoms(
    mb_turns: list[PreparedMoERLTurn],
    *,
    world_size: int,
    loss_norm_mode: str = "trajectory_mean",
) -> tuple[list[PreparedMoERLTurn], dict[str, float], int, int]:
    """Compute FSDP2-balanced minibatch turns and exact per-episode or per-token denominators."""
    if loss_norm_mode not in {"trajectory_mean", "token_mean"}:
        raise ValueError(f"Unsupported loss_norm_mode={loss_norm_mode!r}")

    ordered = sorted(
        mb_turns,
        key=lambda t: (len(t.prompt_token_ids) + len(t.output_token_ids), t.episode_key, t.turn_idx),
        reverse=True,
    )
    if world_size > 1:
        usable = (len(ordered) // world_size) * world_size
        kept = ordered[:usable]
    else:
        kept = ordered

    ep_tokens: dict[str, int] = defaultdict(int)
    for t in kept:
        ep_tokens[t.episode_key] += len(t.output_token_ids)
    global_tokens = sum(ep_tokens.values())
    global_episodes = len(ep_tokens)

    denom_by_ep: dict[str, float] = {}
    if loss_norm_mode == "trajectory_mean":
        scale_ep = float(max(1, global_episodes)) / float(max(1, world_size))
        for ep_key, tok_cnt in ep_tokens.items():
            denom_by_ep[ep_key] = float(max(1, tok_cnt)) * scale_ep
    else:
        tok_denom = float(max(1, global_tokens)) / float(max(1, world_size))
        for ep_key in ep_tokens:
            denom_by_ep[ep_key] = tok_denom
    return kept, denom_by_ep, global_tokens, global_episodes


def shard_moe_turns_balanced(
    turns: list[PreparedMoERLTurn],
    world_size: int,
    rank: int,
) -> list[PreparedMoERLTurn]:
    """Deterministically snake-shard turns by exact total sequence length across FSDP2 ranks."""
    if world_size <= 1:
        return list(turns)
    ordered = sorted(
        turns,
        key=lambda t: (len(t.prompt_token_ids) + len(t.output_token_ids), t.episode_key, t.turn_idx),
        reverse=True,
    )
    usable = (len(ordered) // world_size) * world_size
    if usable == 0:
        return []
    ordered = ordered[:usable]
    mine: list[PreparedMoERLTurn] = []
    for blk_idx in range(0, usable, world_size):
        block = ordered[blk_idx : blk_idx + world_size]
        pick = rank if ((blk_idx // world_size) % 2 == 0) else (world_size - 1 - rank)
        mine.append(block[pick])
    return mine


def _forward_with_logits_to_keep(
    model: nn.Module,
    model_inputs: dict[str, torch.Tensor],
    logits_to_keep: int,
) -> Any:
    try:
        return model(**model_inputs, logits_to_keep=logits_to_keep, use_cache=False)
    except TypeError:
        try:
            return model(**model_inputs, logits_to_keep=logits_to_keep)
        except TypeError:
            return model(**model_inputs)


def _adapter_digest_local(peft_model: Any, adapter_name: str) -> str:
    h = hashlib.sha256()
    marker = f".{adapter_name}."
    lora_params = [(n, p) for n, p in peft_model.named_parameters() if "lora_" in n]
    matched = [(n, p) for n, p in lora_params if marker in n]
    chosen = matched if matched else lora_params
    for k, p in sorted(chosen, key=lambda kv: kv[0]):
        t = p.full_tensor() if hasattr(p, "full_tensor") else p
        t_cpu = t.detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(t_cpu.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _coerce_rl_config(cfg_or_args: Qwen4MoERLConfig | argparse.Namespace) -> Qwen4MoERLConfig:
    if isinstance(cfg_or_args, Qwen4MoERLConfig):
        return cfg_or_args
    return rl_config_from_args(cfg_or_args)


def run_moe_rl_update(
    cfg_or_args: Qwen4MoERLConfig | argparse.Namespace,
    *,
    model: nn.Module | None = None,
    processor: Any = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one FSDP2 + PLE-Offload Qwen4-35B-A3B MoE Online RL wave update.

    Supports both ``SFT -> MoE RL`` (initialized from a Stage 7C SFT adapter) and
    ``Direct Zero-RL`` (empty ``init_adapter``, optional ``format_reward_weight > 0``,
    frozen base model as KL reference).
    """
    cfg = _coerce_rl_config(cfg_or_args)
    cfg.validate()
    moe_cfg = cfg.to_moe_rl_config()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (rank == 0)

    t_start = time.monotonic()

    episodes = [
        json.loads(ln)
        for ln in Path(cfg.joined_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    all_turns, data_stats = prepare_moe_rl_turns(
        episodes,
        Path(cfg.images_dir),
        cfg,
    )
    raw_minibatches = partition_moe_task_minibatches(all_turns, cfg.tasks_per_step, seed=cfg.seed)

    planned_mbs: list[dict[str, Any]] = []
    total_local_turns = 0
    total_global_tokens = 0
    for mb_turns in raw_minibatches:
        kept_turns, denom_by_ep, mb_tokens, mb_eps = compute_moe_minibatch_turn_denoms(
            mb_turns, world_size=world_size, loss_norm_mode=moe_cfg.loss_norm_mode
        )
        local_mb = shard_moe_turns_balanced(kept_turns, world_size, rank)
        if not local_mb or mb_tokens <= 0:
            continue
        planned_mbs.append(
            {
                "local_turns": local_mb,
                "denom_by_ep": denom_by_ep,
                "global_tokens": mb_tokens,
                "global_episodes": mb_eps,
                "tasks": sorted({t.task_id for t in kept_turns}),
            }
        )
        total_local_turns += len(local_mb)
        total_global_tokens += mb_tokens

    if dry_run:
        dry_report: dict[str, Any] = {
            "mode": "dry_run",
            "status": "PASS",
            "config": cfg.to_dict(),
            "moe_objective_config": asdict(moe_cfg),
            "data_stats": data_stats,
            "num_minibatches": len(planned_mbs),
            "total_local_turns": total_local_turns,
            "total_global_tokens": total_global_tokens,
        }
        if model is not None:
            ple_report = verify_ple_cpu_offload(
                model, host_ram_gb=cfg.host_ram_gb, world_size=world_size, strict=True
            )
            target_mods, target_params = split_qwen4_lora_targets(
                model,
                profile=cfg.lora_profile,
                include_deltanet_in_proj=cfg.include_deltanet_in_proj,
            )
            dry_report["ple_offload"] = ple_report.to_dict()
            dry_report["lora_target_count"] = len(target_mods) + len(target_params)
            dry_report["lora_target_parameters"] = target_params
        return dry_report

    if not planned_mbs or total_local_turns == 0:
        raise RuntimeError(f"Zero active MoE RL turns available for update! data_stats={data_stats}")

    init_pg_here = False
    if world_size > 1 and not (dist.is_available() and dist.is_initialized()):
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
        init_pg_here = True

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    try:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from peft.utils.save_and_load import load_peft_weights

        if processor is None:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(
                cfg.model_path,
                local_files_only=cfg.local_files_only,
                trust_remote_code=True,
            )

        need_ref_forward = (moe_cfg.beta_kl > 0.0)
        has_separate_ref_adapter = bool(cfg.ref_adapter)
        same_as_ref = (
            (not cfg.init_adapter and not cfg.ref_adapter and model is None)
            or (
                bool(cfg.init_adapter)
                and bool(cfg.ref_adapter)
                and Path(cfg.init_adapter).resolve() == Path(cfg.ref_adapter).resolve()
            )
        )
        deferred_ref_adapter = ""

        if model is None:
            # Zero-CPU-OOM streaming FSDP2 + read-only PLE-mmap loader for real Qwen4-35B-A3B.
            peft_model = load_qwen4_fsdp2_model(
                cfg.model_path,
                lora_profile=cfg.lora_profile,
                lora_r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                adapter_name=cfg.adapter_name,
                include_deltanet_in_proj=cfg.include_deltanet_in_proj,
                init_adapter=cfg.init_adapter,
                ref_adapter=(cfg.ref_adapter if (need_ref_forward and has_separate_ref_adapter and not same_as_ref) else ""),
                mp_dtype=cfg.torch_mp_dtype(),
                attn_implementation=cfg.attn_implementation,
                experts_implementation=cfg.experts_implementation,
                reshard_after_forward=cfg.reshard_after_forward,
                enable_grad_ckpt=cfg.enable_grad_ckpt,
                ple_cache_path=cfg.ple_cache_path or None,
                host_ram_gb=cfg.host_ram_gb,
                local_files_only=cfg.local_files_only,
                device=device,
            )
            ple_report = peft_model._qwen4_ple_report
            param_summary = peft_model._qwen4_param_summary
            target_mods = list(peft_model._qwen4_lora_target_modules)
            target_params = list(peft_model._qwen4_lora_target_parameters)
            deferred_ref_adapter = str(getattr(peft_model, "_qwen4_deferred_ref_adapter", "") or "")
        else:
            base = model
            if getattr(base, "config", None) is not None and hasattr(base.config, "use_cache"):
                base.config.use_cache = False

            # 1. Verify 41GB PLE CPU offload before sharding.
            ple_report = verify_ple_cpu_offload(
                base, host_ram_gb=cfg.host_ram_gb, world_size=world_size, strict=True
            )

            # 2. Discover fail-closed safe LoRA targets (freezes router gate, vision, PLE).
            already_peft = hasattr(base, "peft_config") and isinstance(getattr(base, "peft_config"), dict)
            if already_peft:
                peft_model = base
                target_mods = []
                target_params = []
                lora_cfg = peft_model.peft_config[cfg.adapter_name]
            else:
                target_mods, target_params = split_qwen4_lora_targets(
                    base,
                    profile=cfg.lora_profile,
                    include_deltanet_in_proj=cfg.include_deltanet_in_proj,
                )
                lora_kwargs: dict[str, Any] = {
                    "r": cfg.lora_r,
                    "lora_alpha": cfg.lora_alpha,
                    "lora_dropout": cfg.lora_dropout,
                    "target_modules": target_mods,
                    "bias": "none",
                    "task_type": "CAUSAL_LM",
                }
                if target_params:
                    lora_kwargs["target_parameters"] = target_params
                lora_cfg = LoraConfig(**lora_kwargs)
                peft_model = get_peft_model(base, lora_cfg, adapter_name=cfg.adapter_name)

            if cfg.init_adapter:
                set_peft_model_state_dict(
                    peft_model,
                    load_peft_weights(cfg.init_adapter, device="cpu"),
                    adapter_name=cfg.adapter_name,
                )

            if need_ref_forward and has_separate_ref_adapter and not same_as_ref:
                try:
                    peft_model.add_adapter("ref_frozen", lora_cfg)
                    set_peft_model_state_dict(
                        peft_model,
                        load_peft_weights(cfg.ref_adapter, device="cpu"),
                        adapter_name="ref_frozen",
                    )
                except ValueError as exc:
                    if "target_parameters" in str(exc):
                        deferred_ref_adapter = str(cfg.ref_adapter)
                    else:
                        raise

            # Freeze everything except policy LoRA weights!
            if hasattr(peft_model, "set_adapter"):
                peft_model.set_adapter(cfg.adapter_name)
            adapter_marker = f".{cfg.adapter_name}."
            has_named = any(adapter_marker in n for n, _ in peft_model.named_parameters() if "lora_" in n)
            for name, param in peft_model.named_parameters():
                is_policy_lora = ("lora_" in name) and (adapter_marker in name if has_named else True)
                param.requires_grad_(is_policy_lora)

            param_summary = summarize_trainable_params(peft_model, strict=True)

            # 3. Apply FSDP2 per decoder layer (skipping CPU-offloaded PLE table) + non-reentrant grad ckpt.
            peft_model = apply_qwen4_fsdp2(
                peft_model,
                mp_dtype=cfg.torch_mp_dtype(),
                reshard_after_forward=cfg.reshard_after_forward,
                enable_grad_ckpt=cfg.enable_grad_ckpt,
            )
            if not (dist.is_available() and dist.is_initialized()):
                for name, param in peft_model.named_parameters():
                    if param.device != device and not is_ple_cpu_offload_param(name):
                        param.data = param.data.to(device)
                for _, buf in peft_model.named_buffers():
                    if buf is not None and buf.device != device and buf.device.type != "meta":
                        buf.data = buf.data.to(device)

        policy_before = _adapter_digest_local(peft_model, cfg.adapter_name)

        # 4. Pre-decode unique PNGs in parallel to avoid sequential Lustre I/O stalls.
        unique_img_paths = sorted(
            {p for mb in planned_mbs for t in mb["local_turns"] for p in t.image_paths}
        )
        image_cache: dict[str, Any] = {}
        if unique_img_paths:
            from PIL import Image

            def _decode_png(p: str) -> tuple[str, Any]:
                with Image.open(p) as im:
                    return p, im.convert("RGB")

            with ThreadPoolExecutor(max_workers=8) as pool:
                for p_str, rgb_im in pool.map(_decode_png, unique_img_paths):
                    image_cache[p_str] = rgb_im

        # 5. Pass 0: Precompute detached old_trainer_logp & ref_logp, verify drift guard,
        #    and estimate exact global token-weighted batch_tim_bias for Score Centering.
        peft_model.eval()
        local_engine_diff_tensors: list[torch.Tensor] = []
        local_abs_diff_sum = 0.0
        local_diff_tokens = 0

        with torch.no_grad():
            for mb in planned_mbs:
                mb_old_lps: list[torch.Tensor] = []
                mb_ref_lps: list[torch.Tensor] = []
                for turn in mb["local_turns"]:
                    inputs, p_len, r_len = build_exact_token_turn_tensors(
                        processor,
                        turn.prompt_token_ids,
                        turn.output_token_ids,
                        turn.image_paths,
                        device,
                        image_cache=image_cache,
                        max_seq_len=cfg.max_seq_len,
                    )
                    if hasattr(peft_model, "set_adapter"):
                        peft_model.set_adapter(cfg.adapter_name)
                    out_old = _forward_with_logits_to_keep(peft_model, inputs, logits_to_keep=r_len + 1)
                    lp_old = gather_response_logprobs(out_old.logits, inputs["input_ids"], p_len, r_len).cpu()

                    if deferred_ref_adapter:
                        lp_ref = lp_old  # Populated cleanly in Pass 0b below.
                    elif not need_ref_forward:
                        lp_ref = lp_old
                    elif same_as_ref:
                        lp_ref = lp_old
                    elif has_separate_ref_adapter:
                        peft_model.set_adapter("ref_frozen")
                        out_ref = _forward_with_logits_to_keep(peft_model, inputs, logits_to_keep=r_len + 1)
                        lp_ref = gather_response_logprobs(out_ref.logits, inputs["input_ids"], p_len, r_len).cpu()
                        peft_model.set_adapter(cfg.adapter_name)
                    else:
                        # Direct Zero-RL: reference policy is the frozen base model (adapter disabled).
                        with peft_model.disable_adapter():
                            out_ref = _forward_with_logits_to_keep(peft_model, inputs, logits_to_keep=r_len + 1)
                            lp_ref = gather_response_logprobs(out_ref.logits, inputs["input_ids"], p_len, r_len).cpu()

                    mb_old_lps.append(lp_old)
                    mb_ref_lps.append(lp_ref)

                    if not turn.is_offpolicy and r_len > 0:
                        vllm_lp = torch.tensor(turn.vllm_logprobs, dtype=torch.float32)
                        diff = lp_old - vllm_lp
                        local_engine_diff_tensors.append(diff)
                        local_abs_diff_sum += float(diff.abs().sum().item())
                        local_diff_tokens += r_len

                mb["cached_old_lps"] = mb_old_lps
                mb["cached_ref_lps"] = mb_ref_lps

            if deferred_ref_adapter:
                # Pass 0b for separate ref_adapter when PEFT limits 3D target_parameters to 1 active adapter.
                saved_local_policy: dict[str, torch.Tensor] = {}
                if not cfg.init_adapter:
                    for n, p in peft_model.named_parameters():
                        if "lora_" in n:
                            lt = getattr(p, "_local_tensor", p)
                            saved_local_policy[n] = lt.detach().cpu().clone()
                load_lora_adapter_into_fsdp2(peft_model, deferred_ref_adapter, adapter_name=cfg.adapter_name)
                try:
                    for mb in planned_mbs:
                        mb_ref_lps = []
                        for turn in mb["local_turns"]:
                            inputs, p_len, r_len = build_exact_token_turn_tensors(
                                processor,
                                turn.prompt_token_ids,
                                turn.output_token_ids,
                                turn.image_paths,
                                device,
                                image_cache=image_cache,
                                max_seq_len=cfg.max_seq_len,
                            )
                            out_ref = _forward_with_logits_to_keep(peft_model, inputs, logits_to_keep=r_len + 1)
                            lp_ref = gather_response_logprobs(out_ref.logits, inputs["input_ids"], p_len, r_len).cpu()
                            mb_ref_lps.append(lp_ref)
                        mb["cached_ref_lps"] = mb_ref_lps
                finally:
                    if cfg.init_adapter:
                        load_lora_adapter_into_fsdp2(peft_model, cfg.init_adapter, adapter_name=cfg.adapter_name)
                    else:
                        for n, p in peft_model.named_parameters():
                            if n in saved_local_policy:
                                lt = getattr(p, "_local_tensor", p)
                                lt.copy_(saved_local_policy[n].to(dtype=lt.dtype, device=lt.device))

        local_tim_bias = estimate_batch_tim_bias(local_engine_diff_tensors)
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            drift_agg = torch.tensor(
                [local_abs_diff_sum, local_tim_bias * float(local_diff_tokens), float(local_diff_tokens)],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(drift_agg, op=dist.ReduceOp.SUM)
            global_diff_tokens = max(1, int(drift_agg[2].item()))
            global_mean_drift = float(drift_agg[0].item()) / float(global_diff_tokens)
            global_tim_bias = float(drift_agg[1].item()) / float(global_diff_tokens)
        else:
            global_diff_tokens = max(1, local_diff_tokens)
            global_mean_drift = (local_abs_diff_sum / float(local_diff_tokens)) if local_diff_tokens > 0 else 0.0
            global_tim_bias = local_tim_bias

        # Live hard drift abort guard BEFORE any gradient step!
        if local_diff_tokens > 0 and global_mean_drift > cfg.max_engine_logp_drift:
            raise RuntimeError(
                f"ABORT: FSDP2-vs-vLLM mean |logp_trainer - logp_vllm|={global_mean_drift:.4f} "
                f"exceeds max_engine_logp_drift={cfg.max_engine_logp_drift:.4f}! "
                "Verify exact prompt_token_ids pass-through and LoRA parity."
            )

        batch_tim_bias = global_tim_bias if moe_cfg.tim_correction_mode == "score_centering" else 0.0
        if is_main:
            print(
                f"[Qwen4-RL] Pass 0 complete ({time.monotonic() - t_start:.1f}s): "
                f"drift={global_mean_drift:.4f} (cap={cfg.max_engine_logp_drift:.2f}), "
                f"tim_bias={batch_tim_bias:.5f}, diff_tokens={global_diff_tokens}, "
                f"mbs={len(planned_mbs)}, local_turns={total_local_turns}, same_as_ref={same_as_ref}",
                flush=True,
            )

        # 6. Optimizer + Persistent AdamW reload across RL waves.
        if hasattr(peft_model, "set_adapter"):
            peft_model.set_adapter(cfg.adapter_name)
        peft_model.train()

        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("No trainable policy LoRA parameters found for MoE RL update.")

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.lr,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            weight_decay=cfg.weight_decay,
        )
        optimizer_loaded = False
        if cfg.init_optimizer:
            optimizer_loaded = load_fsdp2_optimizer_state(
                peft_model,
                optimizer,
                Path(cfg.init_optimizer),
                device=device,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                adam_beta1=cfg.adam_beta1,
                adam_beta2=cfg.adam_beta2,
            )

        # 7. PPO / MoE RL Update Epochs.
        epoch_logs: list[dict[str, Any]] = []
        step_logs: list[dict[str, Any]] = []
        step_counter = 0

        for ppo_ep in range(1, cfg.ppo_epochs + 1):
            ep_pg_sum = 0.0
            ep_kl_sum = 0.0
            ep_tim_w_sum = 0.0
            ep_clipped_toks = 0
            ep_ent_sum = 0.0
            ep_grad_norms: list[float] = []

            for mb_idx, mb in enumerate(planned_mbs, start=1):
                optimizer.zero_grad(set_to_none=True)
                mb_pg_sum = 0.0
                mb_kl_sum = 0.0
                mb_tim_w_sum = 0.0
                mb_clipped_toks = 0
                mb_ent_sum = 0.0
                mb_uncapped_is_max = 1.0

                denom_by_ep = mb["denom_by_ep"]
                mb_global_tokens = mb["global_tokens"]

                n_mb_turns = len(mb["local_turns"])
                try:
                    for turn_i, (turn, old_lp_cpu, ref_lp_cpu) in enumerate(
                        zip(mb["local_turns"], mb["cached_old_lps"], mb["cached_ref_lps"])
                    ):
                        inputs, p_len, r_len = build_exact_token_turn_tensors(
                            processor,
                            turn.prompt_token_ids,
                            turn.output_token_ids,
                            turn.image_paths,
                            device,
                            image_cache=image_cache,
                            max_seq_len=cfg.max_seq_len,
                        )
                        if world_size > 1:
                            set_fsdp2_grad_sync(peft_model, turn_i == n_mb_turns - 1)
                        out = _forward_with_logits_to_keep(peft_model, inputs, logits_to_keep=r_len + 1)
                        cur_lp = gather_response_logprobs(out.logits, inputs["input_ids"], p_len, r_len)
                        vllm_lp = torch.tensor(turn.vllm_logprobs, dtype=torch.float32, device=device)

                        res = compute_moe_turn_loss(
                            cur_logp=cur_lp,
                            old_trainer_logp=old_lp_cpu.to(device),
                            vllm_logp=vllm_lp,
                            ref_logp=ref_lp_cpu.to(device),
                            advantage=turn.advantage,
                            cfg=moe_cfg,
                            turn_weight=turn.turn_weight,
                            batch_tim_bias=batch_tim_bias,
                        )

                        turn_denom = float(denom_by_ep[turn.episode_key])
                        scaled_loss = res.loss_sum / turn_denom
                        if not torch.isfinite(scaled_loss).item():
                            raise RuntimeError(
                                f"Non-finite MoE RL loss on {turn.episode_key} t={turn.turn_idx}"
                            )
                        scaled_loss.backward()

                        # Track policy entropy over response tokens for Stage 7B/7C monitoring.
                        seq_logits = int(out.logits.shape[1])
                        resp_logits = (
                            out.logits[0, :r_len, :]
                            if seq_logits == r_len + 1
                            else out.logits[0, p_len - 1 : p_len - 1 + r_len, :]
                        )
                        h_turn, n_tok = compute_sequence_policy_entropy(resp_logits.detach())
                        mb_ent_sum += h_turn * float(n_tok)

                        mb_pg_sum += res.pg_loss_sum
                        mb_kl_sum += res.kl_sum
                        mb_tim_w_sum += res.mean_tim_correction * float(res.num_tokens)
                        mb_clipped_toks += res.clipped_tokens
                        mb_uncapped_is_max = max(mb_uncapped_is_max, res.uncapped_is_max)
                finally:
                    if world_size > 1:
                        set_fsdp2_grad_sync(peft_model, True)

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg.max_grad_norm).item()
                )
                if not math.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Non-finite grad_norm={grad_norm} at ppo_epoch={ppo_ep} mb={mb_idx}"
                    )
                optimizer.step()
                step_counter += 1
                ep_grad_norms.append(grad_norm)

                mb_agg = torch.tensor(
                    [mb_pg_sum, mb_kl_sum, mb_tim_w_sum, float(mb_clipped_toks), mb_ent_sum],
                    dtype=torch.float64,
                    device=device,
                )
                if world_size > 1 and dist.is_available() and dist.is_initialized():
                    dist.all_reduce(mb_agg, op=dist.ReduceOp.SUM)

                s_rec = {
                    "step": step_counter,
                    "ppo_epoch": ppo_ep,
                    "minibatch": mb_idx,
                    "n_tasks": len(mb["tasks"]),
                    "n_episodes": mb["global_episodes"],
                    "tokens": mb_global_tokens,
                    "mean_pg_loss": round(float(mb_agg[0].item()) / mb_global_tokens, 6),
                    "mean_kl": round(float(mb_agg[1].item()) / mb_global_tokens, 6),
                    "mean_tim_correction": round(float(mb_agg[2].item()) / mb_global_tokens, 5),
                    "clip_frac": round(float(mb_agg[3].item()) / mb_global_tokens, 5),
                    "mean_entropy_nats": round(float(mb_agg[4].item()) / mb_global_tokens, 5),
                    "uncapped_is_max": round(mb_uncapped_is_max, 4),
                    "grad_norm": round(grad_norm, 5),
                }
                step_logs.append(s_rec)
                if is_main:
                    print(
                        f"[Qwen4-RL] ep={ppo_ep}/{cfg.ppo_epochs} mb={mb_idx}/{len(planned_mbs)} "
                        f"pg={s_rec['mean_pg_loss']:.5f} kl={s_rec['mean_kl']:.5f} "
                        f"tim_w={s_rec['mean_tim_correction']:.4f} clip={s_rec['clip_frac']:.4f} "
                        f"ent={s_rec['mean_entropy_nats']:.4f} gnorm={s_rec['grad_norm']:.4f} "
                        f"t={time.monotonic() - t_start:.1f}s",
                        flush=True,
                    )
                ep_pg_sum += float(mb_agg[0].item())
                ep_kl_sum += float(mb_agg[1].item())
                ep_tim_w_sum += float(mb_agg[2].item())
                ep_clipped_toks += int(mb_agg[3].item())
                ep_ent_sum += float(mb_agg[4].item())

            epoch_logs.append(
                {
                    "ppo_epoch": ppo_ep,
                    "num_steps": len(planned_mbs),
                    "mean_pg_loss": round(ep_pg_sum / max(1, total_global_tokens), 6),
                    "mean_kl": round(ep_kl_sum / max(1, total_global_tokens), 6),
                    "mean_tim_correction": round(ep_tim_w_sum / max(1, total_global_tokens), 5),
                    "clip_frac": round(ep_clipped_toks / max(1, total_global_tokens), 5),
                    "mean_entropy_nats": round(ep_ent_sum / max(1, total_global_tokens), 5),
                    "max_grad_norm": round(max(ep_grad_norms) if ep_grad_norms else 0.0, 5),
                    "mean_grad_norm": round(sum(ep_grad_norms) / max(1, len(ep_grad_norms)), 5),
                    "global_tokens": total_global_tokens,
                }
            )

        image_cache.clear()

        # 8. Save flat vLLM-ready LoRA adapter (for 0s hot-swap on M1) + persistent AdamW state.
        out_dir = Path(cfg.output_adapter_dir)
        save_receipt = save_fsdp2_lora_adapter(
            peft_model,
            out_dir,
            adapter_name=cfg.adapter_name,
            rank=rank,
        )
        if cfg.output_optimizer:
            save_fsdp2_optimizer_state(peft_model, optimizer, Path(cfg.output_optimizer), rank=rank)

        policy_after = _adapter_digest_local(peft_model, cfg.adapter_name)
        fsdp2_report = getattr(peft_model, "_qwen4_fsdp2_report", None)

        summary: dict[str, Any] = {
            "schema_version": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS" if (policy_after != policy_before and param_summary["safe"]) else "FAIL",
            "config": cfg.to_dict(),
            "moe_objective_config": asdict(moe_cfg),
            "world_size": world_size,
            "optimizer_loaded": optimizer_loaded,
            "total_optimizer_steps": step_counter,
            "global_tokens_updated": total_global_tokens,
            "data_stats": data_stats,
            "ple_offload": ple_report.to_dict(),
            "fsdp2_report": fsdp2_report.to_dict() if fsdp2_report is not None else {},
            "trainable_params": param_summary,
            "lora_target_count": len(target_mods) + len(target_params),
            "lora_target_parameters": list(target_params),
            "engine_parity": {
                "mean_abs_trainer_vs_vllm_logp_diff": round(global_mean_drift, 6),
                "batch_tim_bias": round(batch_tim_bias, 6),
                "max_engine_logp_drift": cfg.max_engine_logp_drift,
                "tokens_checked": local_diff_tokens if world_size == 1 else global_diff_tokens,
            },
            "adapter_save": save_receipt,
            "epochs": epoch_logs,
            "steps": step_logs,
            "integrity": {
                "changed_adapter_weights": policy_after != policy_before,
                "router_gate_frozen": param_summary["router_gate_frozen"],
                "vision_frozen": param_summary["vision_frozen"],
                "ple_engram_frozen": param_summary["ple_engram_frozen"],
                "policy_digest_before": policy_before,
                "policy_digest_after": policy_after,
            },
            "wall_seconds": round(time.monotonic() - t_start, 2),
        }

        if is_main:
            receipt_path = Path(cfg.out_summary) if cfg.out_summary else (out_dir / "rl-update-summary.json")
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        if summary["status"] != "PASS":
            raise RuntimeError(f"MoE RL learner integrity check FAILED: {summary['integrity']}")
        return summary
    finally:
        if init_pg_here and dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


def build_rl_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 7B/7C Qwen4-35B-A3B FSDP2 + PLE-Offload Online MoE RL Learner"
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--joined-jsonl", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output-adapter-dir", required=True)
    parser.add_argument("--init-adapter", default="", help="Optional starting LoRA adapter (empty for Direct Zero-RL)")
    parser.add_argument("--ref-adapter", default="", help="Optional frozen KL ref adapter (empty = frozen base model)")
    parser.add_argument("--out-summary", default="")
    parser.add_argument("--init-optimizer", default="", help="Optional persisted AdamW optimizer.pt from prior wave")
    parser.add_argument("--output-optimizer", default="", help="Optional output path to persist AdamW optimizer.pt")
    parser.add_argument("--lora-profile", default="all_linear_moe", choices=sorted(VALID_LORA_PROFILES))
    parser.add_argument("--include-deltanet-in-proj", action="store_true")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--adapter-name", default="policy")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.98)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--tasks-per-step", type=int, default=2)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--max-seq-len", type=int, default=32768)
    parser.add_argument("--max-turns-per-episode", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mp-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--no-reshard-after-forward", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--host-ram-gb", type=float, default=256.0)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--experts-implementation", default="auto", choices=["auto", "grouped_mm", "eager"])
    parser.add_argument("--allow-remote-hf", action="store_true")
    parser.add_argument("--ple-cache-path", default="")
    parser.add_argument("--policy-loss-mode", default="gspo", choices=["gspo", "cispo", "grpo_tis"])
    parser.add_argument("--tim-correction-mode", default="score_centering", choices=["score_centering", "tis", "r3", "none"])
    parser.add_argument("--advantage-mode", default="grpo_std", choices=["grpo_std", "rloo", "dr_grpo"])
    parser.add_argument("--loss-norm-mode", default="trajectory_mean", choices=["trajectory_mean", "token_mean"])
    parser.add_argument("--eps-low", type=float, default=0.20)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--cispo-eps-low", type=float, default=0.20)
    parser.add_argument("--cispo-eps-high", type=float, default=0.28)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--dual-clip-c", type=float, default=3.0)
    parser.add_argument("--score-center-clip", type=float, default=2.0)
    parser.add_argument("--beta-kl", type=float, default=0.002)
    parser.add_argument("--min-valid-group", type=int, default=2)
    parser.add_argument("--var-eps", type=float, default=1e-6)
    parser.add_argument("--format-reward-weight", type=float, default=0.0)
    parser.add_argument("--no-require-think-format", action="store_true")
    parser.add_argument("--max-engine-logp-drift", type=float, default=0.25)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def rl_config_from_args(args: argparse.Namespace) -> Qwen4MoERLConfig:
    return Qwen4MoERLConfig(
        model_path=args.model_path,
        joined_jsonl=args.joined_jsonl,
        images_dir=args.images_dir,
        output_adapter_dir=args.output_adapter_dir,
        init_adapter=args.init_adapter,
        ref_adapter=args.ref_adapter,
        out_summary=args.out_summary,
        init_optimizer=args.init_optimizer,
        output_optimizer=args.output_optimizer,
        lora_profile=args.lora_profile,
        include_deltanet_in_proj=bool(args.include_deltanet_in_proj),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        adapter_name=args.adapter_name,
        lr=args.lr,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        weight_decay=args.weight_decay,
        ppo_epochs=args.ppo_epochs,
        tasks_per_step=args.tasks_per_step,
        max_grad_norm=args.max_grad_norm,
        max_seq_len=args.max_seq_len,
        max_turns_per_episode=args.max_turns_per_episode,
        seed=args.seed,
        mp_dtype=args.mp_dtype,
        reshard_after_forward=not bool(args.no_reshard_after_forward),
        enable_grad_ckpt=not bool(args.no_grad_ckpt),
        host_ram_gb=args.host_ram_gb,
        attn_implementation=args.attn_implementation,
        experts_implementation=getattr(args, "experts_implementation", "auto"),
        local_files_only=not bool(args.allow_remote_hf),
        ple_cache_path=getattr(args, "ple_cache_path", ""),
        policy_loss_mode=args.policy_loss_mode,
        tim_correction_mode=args.tim_correction_mode,
        advantage_mode=args.advantage_mode,
        loss_norm_mode=args.loss_norm_mode,
        eps_low=args.eps_low,
        eps_high=args.eps_high,
        cispo_eps_low=args.cispo_eps_low,
        cispo_eps_high=args.cispo_eps_high,
        tis_cap=args.tis_cap,
        dual_clip_c=args.dual_clip_c,
        score_center_clip=args.score_center_clip,
        beta_kl=args.beta_kl,
        min_valid_group=args.min_valid_group,
        var_eps=args.var_eps,
        format_reward_weight=args.format_reward_weight,
        require_think_format=not bool(args.no_require_think_format),
        max_engine_logp_drift=args.max_engine_logp_drift,
    )


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_rl_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_moe_rl_update(args, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()

__all__ = [
    "PreparedMoERLTurn",
    "Qwen4MoERLConfig",
    "build_rl_arg_parser",
    "compute_moe_minibatch_turn_denoms",
    "main",
    "partition_moe_task_minibatches",
    "prepare_moe_rl_turns",
    "rl_config_from_args",
    "run_moe_rl_update",
    "shard_moe_turns_balanced",
]
