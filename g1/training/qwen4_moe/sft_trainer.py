"""Stage 7C 2-Epoch Qwen4-35B-A3B FSDP2 + PLE-Offload LoRA SFT Trainer with Entropy Audit.

Implements the unified Stage 7B/7C SFT recipe on 4x A100-80GB:
  - FSDP2 decoder-layer sharding (`MixedPrecisionPolicy(BF16, reduce=FP32)`) + CPU-offloaded
    41GB PLE table (`verify_ple_cpu_offload`, skipped during sharding).
  - Fail-closed LoRA target discovery (`all_linear_moe` or `shared_backbone`), keeping
    MoE Router Gate (`mlp.gate`) and Vision Encoder strictly frozen.
  - Length-matched super-block sharding (`MBS=1`, reusing `TrajectoryLengthSampler`) to
    eliminate cross-rank stragglers and padding waste.
  - Verbatim token-ID collation (`build_exact_token_turn_tensors`) + `logits_to_keep`.
  - Automatic Entropy Audit & flat vLLM LoRA checkpoint export at `0.25 / 0.5 / 1.0 / 2.0 ep`
    (safeguarding against SFT entropy collapse before launching Stage 7C SFT -> RL).
  - Coordinated `graceful_stop_seconds` for lossless multi-chunk Slurm handoffs.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from g1.training.qwen4_moe.fsdp2_runtime import (
    apply_qwen4_fsdp2,
    build_exact_token_turn_tensors,
    compute_sequence_policy_entropy,
    load_fsdp2_optimizer_state,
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
from g1.training.trajectory import (
    LOSS_OBJECTIVE,
    TOKEN_LOSS_OBJECTIVE,
    VALID_LOSS_OBJECTIVES,
    TrajectoryLengthSampler,
    group_trajectories,
)


SUPPORTED_REASONING_EFFORTS: frozenset[str] = frozenset({"xhigh", "high", "low", "off", "none", ""})


def normalize_qwen4_prompt(prompt_text: str, reasoning_effort: str = "high") -> str:
    """Align CUA-Lite ChatML prompt strings with Qwen4's ``encoding_qwen4.py`` protocol.

    Identical to ``serve_qwen4_vllm.normalize_qwen4_prompt``:
      - Prepends ``<|im_start|>system\\nReasoning effort is set to <level>.<|im_end|>\\n``
        when ``reasoning_effort`` is one of ``xhigh``/``high``/``low`` and not already present.
      - Trims the extra newline after trailing ``<|im_start|>assistant\\n<think>\\n`` ->
        ``<|im_start|>assistant\\n<think>``.
      - Idempotent across repeated calls.
    """
    effort = (reasoning_effort or "").strip().lower()
    if effort not in SUPPORTED_REASONING_EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort={reasoning_effort!r}")
    out = prompt_text
    if effort in {"xhigh", "high", "low"} and "Reasoning effort is set to " not in out:
        header = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        out = header + out
    if out.endswith("<|im_start|>assistant\n<think>\n"):
        out = out[:-1]
    return out


def resolve_sft_image_paths(
    image_paths: Sequence[str] | None,
    base_dir: Path | str | None = None,
) -> list[str]:
    """Resolve relative ``image_paths`` against ``base_dir`` (e.g. ``Path(cfg.train_jsonl).parent``)."""
    if not image_paths:
        return []
    base = Path(base_dir) if base_dir is not None else None
    resolved: list[str] = []
    for raw in image_paths:
        p = Path(str(raw))
        if not p.is_absolute() and base is not None:
            p = (base / p).resolve()
        resolved.append(str(p))
    return resolved


@dataclass(frozen=True)
class Qwen4MoESFTConfig:
    """Validated configuration for Stage 7C Qwen4-35B-A3B 2-Epoch LoRA SFT."""

    model_path: str
    train_jsonl: str
    output_dir: str
    eval_jsonl: str = ""
    init_adapter: str = ""
    init_optimizer: str = ""
    lora_profile: str = "all_linear_moe"
    include_deltanet_in_proj: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    adapter_name: str = "policy"
    num_epochs: int = 2
    microbatch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    max_grad_norm: float = 1.0
    max_seq_len: int = 32768
    loss_objective: str = LOSS_OBJECTIVE
    seed: int = 42
    mp_dtype: str = "bfloat16"
    reshard_after_forward: bool = True
    enable_grad_ckpt: bool = True
    host_ram_gb: float = 256.0
    attn_implementation: str = "sdpa"
    experts_implementation: str = "auto"
    entropy_audit_fractions: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
    entropy_collapse_threshold_nats: float = 0.05
    entropy_audit_max_turns: int = 64
    graceful_stop_seconds: float | None = None
    max_seconds: float = 21600.0
    max_steps: int = 0
    resume_step: int = 0
    save_steps: int = 40
    save_optimizer: bool = True
    local_files_only: bool = True
    ple_cache_path: str = ""
    reasoning_effort: str = "high"

    def validate(self) -> None:
        if not self.model_path or not self.model_path.strip():
            raise ValueError("model_path must be non-empty")
        if not self.train_jsonl or not self.train_jsonl.strip():
            raise ValueError("train_jsonl must be non-empty")
        if not self.output_dir or not self.output_dir.strip():
            raise ValueError("output_dir must be non-empty")
        if self.lora_profile not in VALID_LORA_PROFILES:
            raise ValueError(
                f"Unsupported lora_profile={self.lora_profile!r}; expected one of {sorted(VALID_LORA_PROFILES)}"
            )
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise ValueError(f"lora_r ({self.lora_r}) and lora_alpha ({self.lora_alpha}) must be >= 1")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError(f"lora_dropout must lie in [0, 1), got {self.lora_dropout}")
        if self.num_epochs < 1:
            raise ValueError(f"num_epochs must be >= 1, got {self.num_epochs}")
        if self.microbatch_size < 1:
            raise ValueError(f"microbatch_size must be >= 1, got {self.microbatch_size}")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must lie in [0, 1], got {self.min_lr_ratio}")
        if not (0.0 <= self.warmup_ratio < 1.0):
            raise ValueError(f"warmup_ratio must lie in [0, 1), got {self.warmup_ratio}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if not (0.0 < self.adam_beta1 < 1.0 and 0.0 < self.adam_beta2 < 1.0):
            raise ValueError(f"Adam betas must lie in (0, 1), got ({self.adam_beta1}, {self.adam_beta2})")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}")
        if self.max_seq_len < 16:
            raise ValueError(f"max_seq_len must be >= 16, got {self.max_seq_len}")
        if self.loss_objective not in VALID_LOSS_OBJECTIVES:
            raise ValueError(f"Unsupported loss_objective={self.loss_objective!r}")
        if self.mp_dtype not in {"bfloat16", "float16"}:
            raise ValueError(f"Unsupported mp_dtype={self.mp_dtype!r}")
        if self.host_ram_gb <= 0.0:
            raise ValueError(f"host_ram_gb must be > 0, got {self.host_ram_gb}")
        if self.entropy_audit_max_turns < 1:
            raise ValueError(f"entropy_audit_max_turns must be >= 1, got {self.entropy_audit_max_turns}")
        if self.entropy_collapse_threshold_nats < 0.0:
            raise ValueError(
                f"entropy_collapse_threshold_nats must be >= 0, got {self.entropy_collapse_threshold_nats}"
            )
        for frac in self.entropy_audit_fractions:
            if float(frac) <= 0.0:
                raise ValueError(f"entropy_audit_fractions must all be > 0, got {frac}")
        if self.graceful_stop_seconds is not None and self.graceful_stop_seconds <= 0.0:
            raise ValueError(f"graceful_stop_seconds must be > 0 when set, got {self.graceful_stop_seconds}")
        if self.max_seconds <= 0.0:
            raise ValueError(f"max_seconds must be > 0, got {self.max_seconds}")
        if self.max_steps < 0:
            raise ValueError(f"max_steps must be >= 0, got {self.max_steps}")
        if (self.reasoning_effort or "").strip().lower() not in SUPPORTED_REASONING_EFFORTS:
            raise ValueError(f"Unsupported reasoning_effort={self.reasoning_effort!r}")

    def torch_mp_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.mp_dtype == "bfloat16" else torch.float16

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["entropy_audit_fractions"] = list(self.entropy_audit_fractions)
        return d


def map_entropy_audit_checkpoints(
    total_steps: int,
    fractions: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
    num_epochs: int = 2,
) -> dict[int, float]:
    """Map optimizer step numbers to their Stage 7C Entropy Audit epoch fractions.

    For ``num_epochs=2`` and ``fractions=(0.25, 0.5, 1.0, 2.0)``, each epoch fraction ``f``
    maps to ``clamp(round(total_steps * f / num_epochs), 1, total_steps)``.
    Fractions exceeding ``num_epochs`` are skipped cleanly.
    """
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if num_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1, got {num_epochs}")

    step_to_epoch: dict[int, float] = {}
    for raw_frac in fractions:
        frac = float(raw_frac)
        if frac <= 0.0:
            raise ValueError(f"Entropy audit fraction must be > 0, got {frac}")
        if frac > float(num_epochs) + 1e-9:
            continue
        raw_step = int(round(float(total_steps) * (frac / float(num_epochs))))
        step = max(1, min(int(total_steps), raw_step))
        # On very small total_steps where two fractions round to the same step, retain the higher fraction.
        if step not in step_to_epoch or frac > step_to_epoch[step]:
            step_to_epoch[step] = frac
    return dict(sorted(step_to_epoch.items()))


def compute_entropy_audit_checkpoints(
    total_steps: int,
    fractions: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
    num_epochs: int = 2,
) -> list[int]:
    """Return sorted, deduplicated optimizer step indices for Stage 7C Entropy Audits."""
    return list(map_entropy_audit_checkpoints(total_steps, fractions=fractions, num_epochs=num_epochs).keys())


def compute_cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute linear-warmup + cosine-decay learning rate for 1-indexed ``step``."""
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    s = max(1, min(int(step), int(total_steps)))
    warmup_steps = int(round(total_steps * float(warmup_ratio)))
    if warmup_steps > 0 and s <= warmup_steps:
        return float(base_lr) * (float(s) / float(warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    progress = float(s - warmup_steps) / float(denom)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine)


def normalize_sft_trajectories(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group exported SFT turn rows into validated multi-turn trajectories.

    Accepts both canonical multi-turn CUA-Lite trajectory exports (with ``trajectory_id``,
    ``trajectory_step_index``, ``trajectory_step_count``) and flat single-turn token rows.
    """
    if not rows:
        raise ValueError("SFT dataset is empty.")

    normalized_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        rec = dict(row)
        resp_ids = rec.get("output_token_ids") or rec.get("response_token_ids") or rec.get("response_tokens")
        prompt_ids = rec.get("prompt_token_ids")
        if "trajectory_id" not in rec:
            rec["trajectory_id"] = str(rec.get("sample_id") or f"traj_{idx}")
            rec["trajectory_step_index"] = 0
            rec["trajectory_step_count"] = 1
        if "prompt_tokens" not in rec:
            rec["prompt_tokens"] = len(prompt_ids) if isinstance(prompt_ids, list) else max(1, len(str(rec.get("prompt", ""))))
        if "supervised_tokens" not in rec:
            if isinstance(resp_ids, list) and len(resp_ids) > 0:
                rec["supervised_tokens"] = len(resp_ids)
            else:
                raise ValueError(f"Row {idx} missing supervised_tokens and response token IDs.")
        normalized_rows.append(rec)

    return group_trajectories(normalized_rows)


def plan_superblock_steps(
    trajectories: list[dict[str, Any]],
    *,
    world_size: int = 4,
    microbatch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    num_epochs: int = 2,
    seed: int = 42,
    rank: int = 0,
    audit_fractions: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
    max_steps: int = 0,
) -> dict[str, Any]:
    """Plan deterministic length-grouped super-block optimizer steps for FSDP2 SFT.

    Uses :class:`g1.training.trajectory.TrajectoryLengthSampler` so every rank receives
    length-matched trajectories on every microbatch (eliminating cross-rank stragglers)
    and identical global step counts, trajectory counts, and token counts per step.
    """
    if not trajectories:
        raise ValueError("Cannot plan super-block steps for empty trajectory list.")
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank ({rank}) must lie in [0, {world_size})")
    if microbatch_size < 1 or gradient_accumulation_steps < 1 or num_epochs < 1:
        raise ValueError("microbatch_size, gradient_accumulation_steps, and num_epochs must be >= 1")

    unit = microbatch_size * world_size
    steps: list[dict[str, Any]] = []
    global_step = 0
    steps_per_epoch = 0

    for ep in range(num_epochs):
        sampler = TrajectoryLengthSampler(
            trajectories,
            microbatch_size,
            seed,
            rank=rank,
            world_size=world_size,
        )
        sampler.set_epoch(ep)
        epoch_order = list(sampler)

        # Split epoch order into global microbatch super-blocks of size `unit`.
        superblocks: list[list[int]] = [
            epoch_order[i : i + unit] for i in range(0, len(epoch_order), unit)
        ]

        ep_step_count = 0
        for step_start in range(0, len(superblocks), gradient_accumulation_steps):
            step_blocks = superblocks[step_start : step_start + gradient_accumulation_steps]
            local_microbatches: list[list[int]] = []
            global_traj_indices: list[int] = []
            for blk in step_blocks:
                global_traj_indices.extend(blk)
                if world_size > 1:
                    lo = rank * microbatch_size
                    hi = lo + microbatch_size
                    local_microbatches.append(blk[lo:hi])
                else:
                    local_microbatches.append(blk)

            global_trajs = len(global_traj_indices)
            global_sup_tokens = sum(int(trajectories[i]["supervised_tokens"]) for i in global_traj_indices)
            global_step += 1
            ep_step_count += 1
            steps.append(
                {
                    "global_step": global_step,
                    "epoch": ep,
                    "microbatches_in_step": len(local_microbatches),
                    "local_microbatches": local_microbatches,
                    "global_traj_indices": list(global_traj_indices),
                    "global_trajectories": global_trajs,
                    "global_supervised_tokens": global_sup_tokens,
                }
            )
        if ep == 0:
            steps_per_epoch = ep_step_count

    if max_steps > 0:
        steps = steps[:max_steps]

    total_steps = len(steps)
    for idx, rec in enumerate(steps, start=1):
        rec["epoch_fraction"] = round(float(idx) * float(num_epochs) / float(max(1, total_steps)), 4)

    audit_step_to_epoch = (
        map_entropy_audit_checkpoints(total_steps, fractions=audit_fractions, num_epochs=num_epochs)
        if total_steps > 0
        else {}
    )
    audit_steps = list(audit_step_to_epoch.keys())

    return {
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "world_size": world_size,
        "rank": rank,
        "microbatch_size": microbatch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_epochs": num_epochs,
        "audit_steps": audit_steps,
        "audit_step_to_epoch": audit_step_to_epoch,
        "steps": steps,
    }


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


def _extract_response_logits(
    logits: torch.Tensor,
    prompt_len: int,
    response_len: int,
    total_len: int,
) -> torch.Tensor:
    seq_logits = int(logits.shape[1])
    if seq_logits == response_len + 1:
        return logits[0, :response_len, :]
    if seq_logits == total_len:
        return logits[0, prompt_len - 1 : prompt_len - 1 + response_len, :]
    raise ValueError(
        f"Unexpected logits seq dim {seq_logits} (expected {response_len + 1} sliced or {total_len} full)"
    )


def _prepare_sft_turn_tensors(
    processor: Any,
    row: dict[str, Any],
    device: torch.device,
    *,
    max_seq_len: int,
    image_cache: dict[str, Any] | None = None,
    image_base_dir: Path | str | None = None,
    reasoning_effort: str = "high",
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Build turn inputs preferring verbatim token IDs, and natively handling Stage 1 SFT exports.

    Supports:
      1. Verbatim exact-token rows (``prompt_token_ids`` + ``output_token_ids``/``response_tokens``)
         via :func:`build_exact_token_turn_tensors` (zero re-tokenization).
      2. Real Stage 1 SFT export rows (``export-gpt55-5k-reasoning/train.jsonl``: ``prompt`` +
         ``response_tokens`` + relative/absolute ``image_paths``): resolves relative image paths
         against ``image_base_dir``, applies :func:`normalize_qwen4_prompt`, runs
         ``processor(text=norm_prompt, images=pil_images, ...)``, and concatenates
         ``response_tokens`` directly without Qwen3.5's ``ActionCollator`` strict decode check.
    """
    resolved_images = resolve_sft_image_paths(row.get("image_paths") or [], base_dir=image_base_dir)
    prompt_ids = row.get("prompt_token_ids")
    resp_ids = row.get("output_token_ids") or row.get("response_token_ids") or row.get("response_tokens")
    if isinstance(prompt_ids, list) and isinstance(resp_ids, list) and len(prompt_ids) > 0 and len(resp_ids) > 0:
        return build_exact_token_turn_tensors(
            processor,
            prompt_ids,
            resp_ids,
            resolved_images,
            device,
            image_cache=image_cache,
            max_seq_len=max_seq_len,
        )

    prompt_text = row.get("prompt")
    if isinstance(prompt_text, str) and prompt_text:
        norm_prompt = normalize_qwen4_prompt(prompt_text, reasoning_effort=reasoning_effort)
        pil_images: list[Any] = []
        opened_to_close: list[Any] = []
        try:
            if resolved_images:
                from PIL import Image

                for img_path in resolved_images:
                    if image_cache is not None and img_path in image_cache:
                        pil_images.append(image_cache[img_path])
                    else:
                        with Image.open(img_path) as im:
                            rgb = im.convert("RGB")
                        if image_cache is not None:
                            image_cache[img_path] = rgb
                        else:
                            opened_to_close.append(rgb)
                        pil_images.append(rgb)

            proc_kwargs: dict[str, Any] = {
                "text": norm_prompt,
                "return_tensors": "pt",
                "padding": False,
                "truncation": False,
                "add_special_tokens": False,
            }
            if pil_images:
                proc_kwargs["images"] = pil_images
            prefix = processor(**proc_kwargs)
        finally:
            for im in opened_to_close:
                im.close()

        prefix_ids = prefix["input_ids"]
        if prefix_ids.ndim == 1:
            prefix_ids = prefix_ids.unsqueeze(0)
        prompt_len = int(prefix_ids.shape[1])

        if isinstance(resp_ids, list) and len(resp_ids) > 0:
            r_ids = [int(x) for x in resp_ids]
        elif isinstance(row.get("response"), str) and row["response"]:
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is None:
                raise AttributeError("processor must expose .tokenizer when row lacks response_tokens.")
            r_ids = [int(x) for x in tokenizer.encode(row["response"], add_special_tokens=False)]
        else:
            raise ValueError("SFT row missing both response_tokens and response text.")

        response_len = len(r_ids)
        if prompt_len < 1 or response_len < 1:
            raise ValueError(f"SFT turn must have non-empty prompt ({prompt_len}) and response ({response_len}).")
        if prompt_len + response_len > max_seq_len:
            raise ValueError(
                f"SFT turn exceeds max_seq_len={max_seq_len} "
                f"(prompt={prompt_len}, response={response_len}, total={prompt_len + response_len})."
            )

        resp_t = torch.tensor([r_ids], dtype=prefix_ids.dtype)
        full_ids = torch.cat([prefix_ids, resp_t], dim=1)

        model_inputs: dict[str, torch.Tensor] = {
            "input_ids": full_ids.to(device),
        }
        for k, v in prefix.items():
            if k == "input_ids" or not isinstance(v, torch.Tensor):
                continue
            if k == "attention_mask":
                am = v.unsqueeze(0) if v.ndim == 1 else v
                tail = torch.ones((am.shape[0], response_len), dtype=am.dtype)
                model_inputs[k] = torch.cat([am, tail], dim=-1).to(device)
            elif k in {"token_type_ids", "mm_token_type_ids"}:
                tt = v.unsqueeze(0) if v.ndim == 1 else v
                tail = torch.zeros((tt.shape[0], response_len), dtype=tt.dtype)
                model_inputs[k] = torch.cat([tt, tail], dim=-1).to(device)
            else:
                model_inputs[k] = v.to(device)

        if "attention_mask" not in model_inputs:
            model_inputs["attention_mask"] = torch.ones_like(full_ids).to(device)
        return model_inputs, prompt_len, response_len

    raise ValueError(
        "SFT row must provide either ('prompt_token_ids' + response token IDs) or ('prompt' + response_tokens/response)."
    )


def _estimate_sft_row_len(row: dict[str, Any]) -> int:
    p_ids = row.get("prompt_token_ids")
    r_ids = row.get("output_token_ids") or row.get("response_token_ids") or row.get("response_tokens")
    if isinstance(p_ids, list) and isinstance(r_ids, list):
        return len(p_ids) + len(r_ids)
    total = row.get("total_tokens")
    if isinstance(total, int) and total > 0:
        return total
    prompt = row.get("prompt")
    p_est = (len(prompt) // 4) if isinstance(prompt, str) else 0
    r_est = len(r_ids) if isinstance(r_ids, list) else (len(str(row.get("response") or "")) // 4)
    return p_est + r_est


def shard_sft_step_turns_balanced(
    trajectories: Sequence[dict[str, Any]],
    global_traj_indices: Sequence[int],
    *,
    world_size: int,
    rank: int,
) -> list[tuple[str, int, dict[str, Any], bool]]:
    """Deterministically snake-shard all turns in a global SFT step with equal turn count per rank.

    CRITICAL FSDP2 invariant:
      Every rank MUST invoke the exact same number of ``model.forward()`` + ``loss.backward()``
      calls per optimizer step, or FSDP2 ``all_gather``/``reduce_scatter`` collectives deadlock
      whenever two trajectories have different numbers of turns. This helper flattens all turns
      across ``global_traj_indices``, sorts by estimated length descending for straggler-free
      lockstep execution, pads to a multiple of ``world_size`` using at most ``world_size - 1``
      shortest-turn copies marked ``is_pad=True`` (zero gradient/metric weight), and snake-shards
      across ranks.
    """
    items: list[tuple[int, int, str, int, dict[str, Any]]] = []
    seq_idx = 0
    for traj_idx in global_traj_indices:
        traj = trajectories[traj_idx]
        tid = str(traj.get("trajectory_id", f"traj_{traj_idx}"))
        traj_sup = max(1, int(traj["supervised_tokens"]))
        for row in traj["steps"]:
            items.append((_estimate_sft_row_len(row), seq_idx, tid, traj_sup, row))
            seq_idx += 1

    if not items:
        return []

    if world_size <= 1:
        return [(tid, traj_sup, row, False) for _, _, tid, traj_sup, row in items]

    items.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    padded: list[tuple[str, int, dict[str, Any], bool]] = [
        (tid, traj_sup, row, False) for _, _, tid, traj_sup, row in items
    ]
    rem = len(padded) % world_size
    if rem != 0:
        pad_n = world_size - rem
        shortest_tid, shortest_sup, shortest_row, _ = padded[-1]
        for _ in range(pad_n):
            padded.append((shortest_tid, shortest_sup, shortest_row, True))

    mine: list[tuple[str, int, dict[str, Any], bool]] = []
    for blk_idx in range(0, len(padded), world_size):
        block = padded[blk_idx : blk_idx + world_size]
        pick = rank if ((blk_idx // world_size) % 2 == 0) else (world_size - 1 - rank)
        mine.append(block[pick])
    return mine


def _run_entropy_audit_eval(
    model: nn.Module,
    processor: Any,
    audit_rows: list[tuple[dict[str, Any], bool]] | list[dict[str, Any]],
    device: torch.device,
    *,
    max_seq_len: int,
    image_cache: dict[str, Any] | None,
    world_size: int,
    image_base_dir: Path | str | None = None,
    reasoning_effort: str = "high",
) -> tuple[float, int]:
    """Measure eval-mode policy entropy across fixed audit turns, aggregated across FSDP2 ranks."""
    was_training = model.training
    model.eval()
    ent_weighted_sum = 0.0
    tok_total = 0

    with torch.no_grad():
        for item in audit_rows:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], bool):
                row, is_pad = item
            else:
                row, is_pad = item, False
            inputs, p_len, r_len = _prepare_sft_turn_tensors(
                processor,
                row,
                device,
                max_seq_len=max_seq_len,
                image_cache=image_cache,
                image_base_dir=image_base_dir,
                reasoning_effort=reasoning_effort,
            )
            if r_len <= 0:
                continue
            out = _forward_with_logits_to_keep(model, inputs, logits_to_keep=r_len + 1)
            if not is_pad:
                resp_logits = _extract_response_logits(out.logits, p_len, r_len, int(inputs["input_ids"].shape[1]))
                h_mean, n_tok = compute_sequence_policy_entropy(resp_logits)
                ent_weighted_sum += h_mean * float(n_tok)
                tok_total += n_tok

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        agg = torch.tensor([ent_weighted_sum, float(tok_total)], dtype=torch.float64, device=device)
        dist.all_reduce(agg, op=dist.ReduceOp.SUM)
        ent_weighted_sum = float(agg[0].item())
        tok_total = int(agg[1].item())

    if was_training:
        model.train()

    mean_entropy = (ent_weighted_sum / float(tok_total)) if tok_total > 0 else 0.0
    return mean_entropy, tok_total


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def run_qwen4_sft(
    cfg: Qwen4MoESFTConfig,
    *,
    model: nn.Module | None = None,
    processor: Any = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute Stage 7C Qwen4-35B-A3B 2-Epoch LoRA SFT with FSDP2, PLE Offload, and Entropy Audit.

    Supports dependency injection of ``model`` and ``processor`` plus ``dry_run=True``
    for fast CPU unit verification without requiring GPUs or HF downloads.
    """
    cfg.validate()
    t_start = time.monotonic()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (rank == 0)

    train_rows = _read_jsonl(Path(cfg.train_jsonl))
    trajectories = normalize_sft_trajectories(train_rows)

    plan = plan_superblock_steps(
        trajectories,
        world_size=world_size,
        microbatch_size=cfg.microbatch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_epochs=cfg.num_epochs,
        seed=cfg.seed,
        rank=rank,
        audit_fractions=cfg.entropy_audit_fractions,
        max_steps=cfg.max_steps,
    )

    if dry_run:
        dry_report: dict[str, Any] = {
            "mode": "dry_run",
            "status": "PASS",
            "config": cfg.to_dict(),
            "trajectory_count": len(trajectories),
            "total_steps": plan["total_steps"],
            "steps_per_epoch": plan["steps_per_epoch"],
            "audit_steps": plan["audit_steps"],
            "audit_step_to_epoch": {str(k): v for k, v in plan["audit_step_to_epoch"].items()},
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
            dry_report["lora_targets_preview"] = target_mods[:10]
            dry_report["lora_target_parameters"] = target_params
        return dry_report

    init_pg_here = False
    if world_size > 1 and not (dist.is_available() and dist.is_initialized()):
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
        init_pg_here = True

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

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
        else:
            base = model
            if getattr(base, "config", None) is not None and hasattr(base.config, "use_cache"):
                base.config.use_cache = False

            # 1. Verify 41GB PLE CPU offload BEFORE moving/sharding model.
            ple_report = verify_ple_cpu_offload(
                base, host_ram_gb=cfg.host_ram_gb, world_size=world_size, strict=True
            )

            # 2. Discover & wrap fail-closed safe LoRA targets (freezes router gate + vision + PLE).
            already_peft = hasattr(base, "peft_config") and isinstance(getattr(base, "peft_config"), dict)
            if already_peft:
                peft_model = base
                target_mods = []
                target_params = []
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

            # Enforce strict trainability: ONLY policy LoRA weights require gradients.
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
                # Single-process execution: move non-PLE-table params & buffers onto target device while keeping PLE table on CPU.
                for name, param in peft_model.named_parameters():
                    if param.device != device and not is_ple_cpu_offload_param(name):
                        param.data = param.data.to(device)
                for _, buf in peft_model.named_buffers():
                    if buf is not None and buf.device != device and buf.device.type != "meta":
                        buf.data = buf.data.to(device)

        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("No trainable LoRA parameters found on Qwen4-35B-A3B SFT model.")

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.learning_rate,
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
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
                adam_beta1=cfg.adam_beta1,
                adam_beta2=cfg.adam_beta2,
            )

        train_image_base_dir = Path(cfg.train_jsonl).resolve().parent
        # Prepare fixed Entropy Audit probe slice (disjoint eval_jsonl if given, else deterministic train slice).
        if cfg.eval_jsonl and Path(cfg.eval_jsonl).is_file():
            all_audit_rows = _read_jsonl(Path(cfg.eval_jsonl))
            audit_image_base_dir = Path(cfg.eval_jsonl).resolve().parent
        else:
            all_audit_rows = [traj["steps"][0] for traj in trajectories]
            audit_image_base_dir = train_image_base_dir
        all_audit_rows = all_audit_rows[: cfg.entropy_audit_max_turns]
        if world_size > 1 and all_audit_rows:
            padded_audit: list[tuple[dict[str, Any], bool]] = [(r, False) for r in all_audit_rows]
            audit_rem = len(padded_audit) % world_size
            if audit_rem != 0:
                for _ in range(world_size - audit_rem):
                    padded_audit.append((all_audit_rows[-1], True))
            local_audit_rows: list[tuple[dict[str, Any], bool]] = padded_audit[rank::world_size]
        else:
            local_audit_rows = [(r, False) for r in all_audit_rows]

        image_cache: dict[str, Any] = {}
        audit_image_cache: dict[str, Any] = {}
        audit_step_to_epoch: dict[int, float] = plan["audit_step_to_epoch"]
        total_steps = plan["total_steps"]

        def _clear_pil_cache(cache: dict[str, Any]) -> None:
            for _im in cache.values():
                if hasattr(_im, "close"):
                    try:
                        _im.close()
                    except Exception:
                        pass
            cache.clear()

        def _save_resume_checkpoint(step_num_done: int, epoch_idx: int, ep_frac_val: float) -> None:
            latest_dir = out_dir / "latest_checkpoint"
            save_fsdp2_lora_adapter(
                peft_model,
                latest_dir / "adapter",
                adapter_name=cfg.adapter_name,
                rank=rank,
            )
            if cfg.save_optimizer:
                save_fsdp2_optimizer_state(peft_model, optimizer, latest_dir / "optimizer.pt", rank=rank)
            if is_main:
                latest_dir.mkdir(parents=True, exist_ok=True)
                state_tmp = latest_dir / ".resume_state.json.tmp"
                state_tmp.write_text(
                    json.dumps(
                        {
                            "completed_steps": int(step_num_done),
                            "planned_total_steps": int(total_steps),
                            "epoch": int(epoch_idx),
                            "epoch_fraction": float(ep_frac_val),
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                os.replace(state_tmp, latest_dir / "resume_state.json")

        step_logs: list[dict[str, Any]] = []
        entropy_audits: list[dict[str, Any]] = []
        graceful_stopped = False
        completed_steps = max(0, int(cfg.resume_step))

        peft_model.train()
        for step_spec in plan["steps"]:
            step_num = int(step_spec["global_step"])
            if step_num <= cfg.resume_step:
                continue
            lr_now = compute_cosine_lr(
                step_num,
                total_steps,
                cfg.learning_rate,
                warmup_ratio=cfg.warmup_ratio,
                min_lr_ratio=cfg.min_lr_ratio,
            )
            for grp in optimizer.param_groups:
                grp["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            step_loss_accum = 0.0
            step_sup_tokens_local = 0
            step_ent_weighted = 0.0
            step_t0 = time.monotonic()

            global_trajs = max(1, int(step_spec["global_trajectories"]))
            global_tokens = max(1, int(step_spec["global_supervised_tokens"]))
            step_global_indices = step_spec.get("global_traj_indices")
            if step_global_indices is None:
                step_global_indices = [idx for blk in step_spec["local_microbatches"] for idx in blk]
            local_turn_items = shard_sft_step_turns_balanced(
                trajectories,
                step_global_indices,
                world_size=world_size,
                rank=rank,
            )

            n_local_turns = len(local_turn_items)
            try:
                for turn_idx, (traj_id, traj_sup_tokens, row, is_pad) in enumerate(local_turn_items):
                    if (time.monotonic() - t_start) > cfg.max_seconds:
                        raise TimeoutError("Qwen4 SFT max_seconds wall-time limit reached.")
                    inputs, p_len, r_len = _prepare_sft_turn_tensors(
                        processor,
                        row,
                        device,
                        max_seq_len=cfg.max_seq_len,
                        image_cache=image_cache,
                        image_base_dir=train_image_base_dir,
                        reasoning_effort=cfg.reasoning_effort,
                    )
                    if r_len <= 0:
                        continue
                    is_last_turn = (turn_idx == n_local_turns - 1)
                    if world_size > 1:
                        set_fsdp2_grad_sync(peft_model, is_last_turn)
                    out = _forward_with_logits_to_keep(peft_model, inputs, logits_to_keep=r_len + 1)
                    resp_logits = _extract_response_logits(
                        out.logits, p_len, r_len, int(inputs["input_ids"].shape[1])
                    )
                    target_ids = inputs["input_ids"][0, p_len : p_len + r_len].long()
                    ce_sum = F.cross_entropy(resp_logits.float(), target_ids, reduction="sum")

                    if is_pad:
                        scaled_loss = ce_sum * 0.0
                    elif cfg.loss_objective == TOKEN_LOSS_OBJECTIVE:
                        scaled_loss = ce_sum * (float(world_size) / float(global_tokens))
                    else:
                        scaled_loss = (ce_sum / float(traj_sup_tokens)) * (
                            float(world_size) / float(global_trajs)
                        )

                    if not torch.isfinite(scaled_loss).item():
                        raise RuntimeError(f"Non-finite SFT loss at step={step_num} traj={traj_id}")

                    scaled_loss.backward()
                    if not is_pad:
                        step_loss_accum += float(scaled_loss.detach().item())
                        step_sup_tokens_local += r_len

                        h_turn, n_tok = compute_sequence_policy_entropy(resp_logits.detach())
                        step_ent_weighted += h_turn * float(n_tok)
            finally:
                if world_size > 1:
                    set_fsdp2_grad_sync(peft_model, True)

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg.max_grad_norm).item()
            )
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite SFT grad_norm={grad_norm} at step={step_num}")

            optimizer.step()
            completed_steps = step_num
            # Prevent multi-epoch host RAM leak (~6.2 MB per uncompressed 1920x1080 PIL image).
            _clear_pil_cache(image_cache)

            if world_size > 1 and dist.is_available() and dist.is_initialized():
                agg = torch.tensor(
                    [step_loss_accum, step_ent_weighted, float(step_sup_tokens_local)],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(agg, op=dist.ReduceOp.SUM)
                mean_step_loss = float(agg[0].item()) / float(world_size)
                train_ent_nats = (
                    float(agg[1].item()) / float(agg[2].item()) if agg[2].item() > 0 else 0.0
                )
            else:
                mean_step_loss = step_loss_accum
                train_ent_nats = (
                    step_ent_weighted / float(step_sup_tokens_local) if step_sup_tokens_local > 0 else 0.0
                )

            step_rec = {
                "step": step_num,
                "epoch": step_spec["epoch"],
                "epoch_fraction": step_spec["epoch_fraction"],
                "loss": round(mean_step_loss, 6),
                "train_entropy_nats": round(train_ent_nats, 5),
                "grad_norm": round(grad_norm, 5),
                "lr": lr_now,
                "global_trajectories": global_trajs,
                "global_supervised_tokens": global_tokens,
                "step_seconds": round(time.monotonic() - step_t0, 3),
            }
            step_logs.append(step_rec)
            if is_main:
                _append_jsonl(out_dir / "training.jsonl", step_rec)
                print(
                    f"[Qwen4-SFT] step={step_num}/{total_steps} ep={step_spec['epoch_fraction']:.3f} "
                    f"loss={step_rec['loss']:.4f} ent={step_rec['train_entropy_nats']:.4f} "
                    f"gnorm={step_rec['grad_norm']:.4f} lr={lr_now:.2e} "
                    f"local_turns={len(local_turn_items)} dt={step_rec['step_seconds']:.1f}s",
                    flush=True,
                )

            # Automatic Stage 7C Entropy Audit + flat vLLM checkpoint at 0.25 / 0.5 / 1.0 / 2.0 ep.
            if step_num in audit_step_to_epoch:
                ep_frac = audit_step_to_epoch[step_num]
                audit_ent, audit_toks = _run_entropy_audit_eval(
                    peft_model,
                    processor,
                    local_audit_rows,
                    device,
                    max_seq_len=cfg.max_seq_len,
                    image_cache=audit_image_cache,
                    world_size=world_size,
                    image_base_dir=audit_image_base_dir,
                    reasoning_effort=cfg.reasoning_effort,
                )
                ckpt_dir = out_dir / f"checkpoint-ep{ep_frac:.2f}-step{step_num}"
                save_receipt = save_fsdp2_lora_adapter(
                    peft_model,
                    ckpt_dir,
                    adapter_name=cfg.adapter_name,
                    rank=rank,
                )
                collapse_warning = (audit_toks > 0) and (audit_ent < cfg.entropy_collapse_threshold_nats)
                audit_rec = {
                    "step": step_num,
                    "epoch_fraction": ep_frac,
                    "mean_entropy_nats": round(audit_ent, 6),
                    "tokens_audited": audit_toks,
                    "collapse_threshold_nats": cfg.entropy_collapse_threshold_nats,
                    "collapse_warning": collapse_warning,
                    "checkpoint_dir": str(ckpt_dir),
                    "adapter_sha256": save_receipt["sha256"],
                }
                entropy_audits.append(audit_rec)
                if is_main:
                    _append_jsonl(out_dir / "entropy-audit.jsonl", audit_rec)

            # Periodic lossless resume checkpoint (every `save_steps` optimizer steps).
            if cfg.save_steps > 0 and (step_num % cfg.save_steps == 0) and step_num < total_steps:
                _save_resume_checkpoint(step_num, int(step_spec["epoch"]), float(step_spec["epoch_fraction"]))

            # Coordinated graceful_stop_seconds check across all ranks.
            if cfg.graceful_stop_seconds is not None:
                local_stop = 1 if (time.monotonic() - t_start) >= cfg.graceful_stop_seconds else 0
                if world_size > 1 and dist.is_available() and dist.is_initialized():
                    stop_t = torch.tensor([local_stop], dtype=torch.int32, device=device)
                    dist.broadcast(stop_t, src=0)
                    should_stop = bool(int(stop_t.item()) == 1)
                else:
                    should_stop = bool(local_stop == 1)
                if should_stop:
                    graceful_stopped = True
                    _save_resume_checkpoint(step_num, int(step_spec["epoch"]), float(step_spec["epoch_fraction"]))
                    break

        _clear_pil_cache(image_cache)
        _clear_pil_cache(audit_image_cache)
        final_adapter_dir = out_dir / "adapter"
        final_save = save_fsdp2_lora_adapter(
            peft_model,
            final_adapter_dir,
            adapter_name=cfg.adapter_name,
            rank=rank,
        )
        if cfg.save_optimizer:
            save_fsdp2_optimizer_state(peft_model, optimizer, out_dir / "optimizer.pt", rank=rank)

        fsdp2_report = getattr(peft_model, "_qwen4_fsdp2_report", None)
        summary: dict[str, Any] = {
            "schema_version": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "GRACEFUL_STOP" if graceful_stopped else "PASS",
            "config": cfg.to_dict(),
            "world_size": world_size,
            "optimizer_loaded": optimizer_loaded,
            "completed_steps": completed_steps,
            "planned_total_steps": total_steps,
            "graceful_stopped": graceful_stopped,
            "ple_offload": ple_report.to_dict(),
            "fsdp2_report": fsdp2_report.to_dict() if fsdp2_report is not None else {},
            "trainable_params": param_summary,
            "lora_target_count": len(target_mods) + len(target_params),
            "lora_target_parameters": list(target_params),
            "final_adapter": final_save,
            "entropy_audits": entropy_audits,
            "steps": step_logs,
            "wall_seconds": round(time.monotonic() - t_start, 2),
        }
        if is_main:
            (out_dir / "sft-summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
        return summary
    finally:
        if init_pg_here and dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


def build_sft_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 7C Qwen4-35B-A3B 2-Epoch FSDP2 + PLE-Offload LoRA SFT Trainer"
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-jsonl", default="")
    parser.add_argument("--init-adapter", default="")
    parser.add_argument("--init-optimizer", default="")
    parser.add_argument("--lora-profile", default="all_linear_moe", choices=sorted(VALID_LORA_PROFILES))
    parser.add_argument("--include-deltanet-in-proj", action="store_true")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--adapter-name", default="policy")
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-seq-len", type=int, default=32768)
    parser.add_argument("--loss-objective", default=LOSS_OBJECTIVE, choices=sorted(VALID_LOSS_OBJECTIVES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mp-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--no-reshard-after-forward", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--host-ram-gb", type=float, default=256.0)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--experts-implementation", default="auto", choices=["auto", "grouped_mm", "eager"])
    parser.add_argument("--entropy-audit-fractions", default="0.25,0.5,1.0,2.0")
    parser.add_argument("--entropy-collapse-threshold-nats", type=float, default=0.05)
    parser.add_argument("--entropy-audit-max-turns", type=int, default=64)
    parser.add_argument("--graceful-stop-seconds", type=float, default=None)
    parser.add_argument("--max-seconds", type=float, default=21600.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=40)
    parser.add_argument("--no-save-optimizer", action="store_true")
    parser.add_argument("--allow-remote-hf", action="store_true")
    parser.add_argument("--ple-cache-path", default="")
    parser.add_argument("--reasoning-effort", default="high", choices=sorted(e for e in SUPPORTED_REASONING_EFFORTS if e))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def sft_config_from_args(args: argparse.Namespace) -> Qwen4MoESFTConfig:
    fracs = tuple(float(x.strip()) for x in str(args.entropy_audit_fractions).split(",") if x.strip())
    return Qwen4MoESFTConfig(
        model_path=args.model_path,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        eval_jsonl=args.eval_jsonl,
        init_adapter=args.init_adapter,
        init_optimizer=args.init_optimizer,
        lora_profile=args.lora_profile,
        include_deltanet_in_proj=bool(args.include_deltanet_in_proj),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        adapter_name=args.adapter_name,
        num_epochs=args.num_epochs,
        microbatch_size=args.microbatch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        min_lr_ratio=args.min_lr_ratio,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        max_grad_norm=args.max_grad_norm,
        max_seq_len=args.max_seq_len,
        loss_objective=args.loss_objective,
        seed=args.seed,
        mp_dtype=args.mp_dtype,
        reshard_after_forward=not bool(args.no_reshard_after_forward),
        enable_grad_ckpt=not bool(args.no_grad_ckpt),
        host_ram_gb=args.host_ram_gb,
        attn_implementation=args.attn_implementation,
        experts_implementation=getattr(args, "experts_implementation", "auto"),
        entropy_audit_fractions=fracs,
        entropy_collapse_threshold_nats=args.entropy_collapse_threshold_nats,
        entropy_audit_max_turns=args.entropy_audit_max_turns,
        graceful_stop_seconds=args.graceful_stop_seconds,
        max_seconds=args.max_seconds,
        max_steps=args.max_steps,
        resume_step=int(getattr(args, "resume_step", 0)),
        save_steps=int(getattr(args, "save_steps", 40)),
        save_optimizer=not bool(args.no_save_optimizer),
        local_files_only=not bool(args.allow_remote_hf),
        ple_cache_path=getattr(args, "ple_cache_path", ""),
        reasoning_effort=getattr(args, "reasoning_effort", "high"),
    )


def run_sft_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for Stage 7C Qwen4-35B-A3B 2-Epoch LoRA SFT."""
    parser = build_sft_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = sft_config_from_args(args)
    return run_qwen4_sft(cfg, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    run_sft_cli()

__all__ = [
    "Qwen4MoESFTConfig",
    "SUPPORTED_REASONING_EFFORTS",
    "build_sft_arg_parser",
    "compute_cosine_lr",
    "compute_entropy_audit_checkpoints",
    "map_entropy_audit_checkpoints",
    "normalize_qwen4_prompt",
    "normalize_sft_trajectories",
    "plan_superblock_steps",
    "resolve_sft_image_paths",
    "run_qwen4_sft",
    "run_sft_cli",
    "sft_config_from_args",
    "shard_sft_step_turns_balanced",
]
