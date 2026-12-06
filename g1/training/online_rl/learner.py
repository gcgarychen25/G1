"""Stage 3 Online Multimodal LoRA RL Learner (4x A100 DDP, RLOO-N + TIS + Frozen-ep2 KL).

Key systems & ML invariants:
  1. Single frozen Qwen3.5-4B BF16 base model holding TWO safe8 r=64 LoRA adapters:
       - "policy"  (trainable, initialized from rl_step_k)
       - "ref_ep2" (frozen Stage 1 Champion ep2 reference for exact Schulman k3 KL; 0 extra base VRAM)
  2. Exact token-ID alignment: concatenates processor(prompt_text, 1920x1080 PNG) with exact
     vLLM-captured output_token_ids (zero re-tokenization drift) and enforces a live hard-abort
     guard if |log pi_PEFT_old - log pi_vLLM| exceeds max_engine_logp_drift.
  3. Exact global Token-Mean normalization across DDP ranks (no GRPO 1/T_i length-inflation bias).
  4. Saves a flat vLLM-compatible safe8 LoRA directory (adapter_model.safetensors + adapter_config.json)
     ready for immediate 0-second LoRA hot-swap on the persistent serving replica.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
import torch.nn.functional as F

from g1.training.online_rl.objective import (
    RLObjectiveConfig,
    compute_luffy_offpolicy_turn_loss,
    compute_negative_turn_token_mask,
    compute_offpolicy_one_minus_p_weights,
    compute_rloo_advantages,
    compute_rloo_tis_turn_loss,
)


@dataclass(frozen=True)
class PreparedRLTurn:
    episode_key: str
    task_id: str
    sample_idx: int
    turn_idx: int
    advantage: float
    turn_weight: float
    prompt_text: str
    image_paths: list[str]
    prompt_token_count_vllm: int
    output_token_ids: list[int]
    vllm_logprobs: list[float]
    episode_total_tokens: int = 0
    is_offpolicy: bool = False
    is_done_call: bool = False


def prepare_active_rl_turns(
    episodes: list[dict[str, Any]],
    images_dir: Path,
    cfg: RLObjectiveConfig,
    *,
    max_turns_per_episode: int = 30,
    teacher_bank_by_task: dict[str, dict[str, Any]] | None = None,
    teacher_images_dir: Path | None = None,
    luffy_anneal_solves: int = 1,
) -> tuple[list[PreparedRLTurn], dict[str, Any]]:
    """Group episodes by task_id, compute advantages (with optional LUFFY dead0 injection), and flatten active turns."""
    cfg.validate()
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_task[str(ep["task_id"])].append(ep)

    turns: list[PreparedRLTurn] = []
    n_tasks = len(by_task)
    n_active_tasks = 0
    n_dropped_zero_var = 0
    n_dropped_insufficient = 0
    n_active_episodes = 0
    n_masked_invalid = 0
    n_unmatched_skipped = 0
    n_tasks_luffy_injected = 0
    n_luffy_turns = 0
    luffy_tokens = 0
    pos_tokens = 0
    neg_tokens = 0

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
            rewards.append(ep.get("episode_return") if is_valid else None)

        # LUFFY hybrid dead0 injection with automatic on-policy annealing:
        # Inject 1 verified teacher trajectory ONLY when on-policy solves < luffy_anneal_solves
        # (default 1 => pure dead0 rescue; automatically turns off once student solves on-policy).
        n_onpolicy_valid = sum(1 for v in valid_mask if v)
        n_onpolicy_solves = sum(
            1 for r, v in zip(rewards, valid_mask) if v and r is not None and float(r) >= 1.0
        )
        if (
            teacher_bank_by_task
            and task_id in teacher_bank_by_task
            and n_onpolicy_valid >= max(1, cfg.min_valid_group - 1)
            and n_onpolicy_solves < int(luffy_anneal_solves)
        ):
            t_ep = dict(teacher_bank_by_task[task_id])
            t_ep["valid"] = True
            t_ep["all_turns_matched"] = True
            t_ep["episode_return"] = float(t_ep.get("episode_return", 1.0))
            t_ep["is_offpolicy"] = True
            t_ep["sample_idx"] = 99
            # Replace the last failed on-policy rollout to keep group size G (e.g. 1 teacher + 7 student).
            fail_indices = [
                i for i, (r, v) in enumerate(zip(rewards, valid_mask))
                if v and (r is None or float(r) < 1.0)
            ]
            if fail_indices and len(group) >= 2:
                drop_i = fail_indices[-1]
                group = [ep for i, ep in enumerate(group) if i != drop_i] + [t_ep]
                rewards = [r for i, r in enumerate(rewards) if i != drop_i] + [t_ep["episode_return"]]
                valid_mask = [v for i, v in enumerate(valid_mask) if i != drop_i] + [True]
            else:
                group = group + [t_ep]
                rewards = rewards + [t_ep["episode_return"]]
                valid_mask = valid_mask + [True]
            n_tasks_luffy_injected += 1

        advs, is_active = compute_rloo_advantages(
            rewards,
            valid_mask,
            advantage_mode=cfg.advantage_mode,
            min_valid_group=cfg.min_valid_group,
            var_eps=cfg.var_eps,
        )
        if not is_active:
            if sum(1 for v in valid_mask if v) < cfg.min_valid_group:
                n_dropped_insufficient += 1
            else:
                n_dropped_zero_var += 1
            continue

        n_active_tasks += 1
        for ep, adv, is_valid in zip(group, advs, valid_mask):
            if not is_valid or abs(adv) <= 1e-12:
                continue
            ep_turns = ep.get("turns") or []
            if not ep_turns:
                continue
            ep_is_offpolicy = bool(ep.get("is_offpolicy", False))
            ep_images_dir = (
                teacher_images_dir
                if (ep_is_offpolicy and teacher_images_dir is not None)
                else images_dir
            )
            ep_turns = ep_turns[:max_turns_per_episode]
            valid_turn_tuples: list[tuple[int, dict[str, Any], list[int], list[float]]] = []
            for idx, t in enumerate(ep_turns):
                out_ids = [int(x) for x in (t.get("output_token_ids") or [])]
                if not out_ids:
                    continue
                if ep_is_offpolicy:
                    vllm_lps = [0.0] * len(out_ids)
                else:
                    vllm_lps = [float(x) for x in (t.get("output_logprobs") or [])]
                    if len(out_ids) != len(vllm_lps):
                        continue
                valid_turn_tuples.append((idx, t, out_ids, vllm_lps))
            if not valid_turn_tuples:
                continue

            ep_total_tokens = sum(len(out_ids) for _, _, out_ids, _ in valid_turn_tuples)
            n_active_episodes += 1
            last_idx = len(ep_turns) - 1
            is_premature_done_ep = bool(ep.get("premature_done", False))

            for idx, t, out_ids, vllm_lps in valid_turn_tuples:
                img_paths = [str(ep_images_dir / f"{sha}.png") for sha in (t.get("image_sha256s") or [])]
                tw = 1.0
                if ep_is_offpolicy and t.get("is_done_call", False):
                    tw = float(cfg.offpolicy_done_turn_weight)
                elif (not ep_is_offpolicy) and adv < 0.0 and is_premature_done_ep and idx == last_idx and t.get("is_done_call", False):
                    tw = float(cfg.terminal_done_neg_weight)

                if ep_is_offpolicy:
                    n_luffy_turns += 1
                    luffy_tokens += len(out_ids)
                if adv > 0.0:
                    pos_tokens += len(out_ids)
                else:
                    neg_tokens += len(out_ids)

                ep_tag = "teacher" if ep_is_offpolicy else f"s{int(ep.get('sample_idx', 0)):02d}"
                turns.append(PreparedRLTurn(
                    episode_key=f"{task_id}#{ep_tag}",
                    task_id=task_id,
                    sample_idx=int(ep.get("sample_idx", 0)),
                    turn_idx=int(t.get("turn_idx", idx)),
                    advantage=float(adv),
                    turn_weight=tw,
                    prompt_text=str(t["prompt_text"]),
                    image_paths=img_paths,
                    prompt_token_count_vllm=len(t.get("prompt_token_ids") or []),
                    output_token_ids=out_ids,
                    vllm_logprobs=vllm_lps,
                    episode_total_tokens=ep_total_tokens,
                    is_offpolicy=ep_is_offpolicy,
                    is_done_call=bool(t.get("is_done_call", False)),
                ))

    stats = {
        "n_tasks_total": n_tasks,
        "n_tasks_active": n_active_tasks,
        "n_tasks_dropped_zero_var": n_dropped_zero_var,
        "n_tasks_dropped_insufficient_valid": n_dropped_insufficient,
        "n_tasks_luffy_injected": n_tasks_luffy_injected,
        "n_luffy_offpolicy_turns": n_luffy_turns,
        "luffy_offpolicy_tokens": luffy_tokens,
        "n_episodes_active": n_active_episodes,
        "n_episodes_masked_invalid": n_masked_invalid,
        "n_episodes_unmatched_skipped": n_unmatched_skipped,
        "n_turns_active": len(turns),
        "pos_advantage_tokens": pos_tokens,
        "neg_advantage_tokens": neg_tokens,
        "neg_to_pos_token_ratio": round(neg_tokens / max(1, pos_tokens), 3),
    }
    return turns, stats


def partition_task_minibatches(
    turns: list[PreparedRLTurn],
    tasks_per_step: int = 2,
    *,
    seed: int = 42,
) -> list[list[PreparedRLTurn]]:
    """Split turns into deterministic task-contiguous minibatches (never splitting a task group).

    When ``tasks_per_step <= 0``, returns all turns as a single full-wave minibatch.
    Otherwise groups turns by ``task_id``, shuffles task order deterministically with ``seed``,
    and packs ``tasks_per_step`` tasks per optimizer step so every task's G rollouts stay
    together (zero-sum advantages inside every step, matching CUA-Lite dp_schedule invariant).
    """
    if not turns:
        return []
    by_task: dict[str, list[PreparedRLTurn]] = defaultdict(list)
    for t in turns:
        by_task[t.task_id].append(t)
    task_ids = sorted(by_task.keys())
    if tasks_per_step <= 0 or tasks_per_step >= len(task_ids):
        return [list(turns)]

    rng = random.Random(int(seed))
    rng.shuffle(task_ids)
    batches: list[list[PreparedRLTurn]] = []
    for i in range(0, len(task_ids), tasks_per_step):
        chunk_ids = task_ids[i : i + tasks_per_step]
        chunk_turns: list[PreparedRLTurn] = []
        for tid in chunk_ids:
            chunk_turns.extend(by_task[tid])
        batches.append(chunk_turns)
    return batches


def compute_minibatch_turn_denoms(
    mb_turns: list[PreparedRLTurn],
    *,
    world_size: int,
    loss_norm_mode: str = "trajectory_mean",
) -> tuple[list[PreparedRLTurn], dict[str, float], int, int]:
    """Prepare DDP-balanced minibatch turns and exact per-turn denominators.

    Returns ``(kept_turns_global, ep_or_global_denom_map, global_tokens, global_episodes)``.
    Under ``trajectory_mean`` (CUA-Lite ``sum_of_sample_mean``), dividing each turn's
    ``loss_sum`` by ``(ep_kept_tokens[ep_key] * n_episodes / world_size)`` yields exact
    equal weight ``1 / n_episodes`` per active trajectory across all DDP ranks regardless
    of whether a failed trajectory took 30 turns and a solved trajectory took 4 turns.
    """
    if loss_norm_mode not in {"trajectory_mean", "token_mean"}:
        raise ValueError(f"Unsupported loss_norm_mode={loss_norm_mode!r}")
    ordered = sorted(
        mb_turns,
        key=lambda t: (t.prompt_token_count_vllm + len(t.output_token_ids), t.episode_key, t.turn_idx),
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


def compute_local_offpolicy_grad_masses(
    local_turns: list[PreparedRLTurn],
    old_lps: list[torch.Tensor],
    denom_by_ep: dict[str, float],
    tasks_ordered: list[str],
    cfg: RLObjectiveConfig,
) -> list[list[float]]:
    """Compute per-task [pos_offpolicy_grad_mass, neg_onpolicy_grad_mass] on this DDP rank.

    Measures initial expected softmax-logit L1 gradient magnitude (divided by 2) per task:
      - Off-policy positive (`one_minus_p`): |A_i| * w_turn * sum_t (1 - p_old_t)^2 / denom_ep
      - Off-policy positive (`luffy`):       |A_i| * w_turn * sum_t (gamma*p / (p+gamma)^2) * (1 - p) / denom_ep
      - On-policy negative (`ratio = 1`):    |A_j| * w_turn * sum_t (1 - p_old_t) / denom_ep
    Summing across DDP ranks via `all_reduce` and setting `scale = clip(G_neg / G_pos, min_s, max_s)`
    guarantees exact 1:1 positive-vs-negative logit-gradient balance on every injected dead0 task.
    """
    idx_by_task = {tid: i for i, tid in enumerate(tasks_ordered)}
    masses = [[0.0, 0.0] for _ in tasks_ordered]
    for turn, lp_old in zip(local_turns, old_lps):
        t_idx = idx_by_task.get(turn.task_id)
        if t_idx is None:
            continue
        denom = float(denom_by_ep.get(turn.episode_key, 1.0))
        if denom <= 0.0:
            continue
        p_old = torch.exp(torch.clamp(lp_old.detach().float(), min=-30.0, max=0.0))
        one_m_p = 1.0 - p_old
        eff_mag = abs(float(turn.advantage)) * float(turn.turn_weight) / denom
        if turn.is_offpolicy and turn.advantage > 0.0:
            if cfg.offpolicy_shaping_mode == "one_minus_p":
                w_pos = compute_offpolicy_one_minus_p_weights(
                    p_old, turn.output_token_ids, cfg, is_done_call=turn.is_done_call
                )
                tok_mass = float((w_pos * one_m_p).sum().item())
            else:
                gamma = float(cfg.luffy_gamma)
                tok_mass = float(((gamma * p_old / ((p_old + gamma) ** 2)) * one_m_p).sum().item())
            masses[t_idx][0] += eff_mag * tok_mass
        elif (not turn.is_offpolicy) and turn.advantage < 0.0:
            neg_mask = compute_negative_turn_token_mask(
                int(p_old.shape[0]),
                turn.output_token_ids,
                cfg,
                is_done_call=turn.is_done_call,
                device=p_old.device,
            )
            tok_mass = float((neg_mask * one_m_p).sum().item())
            masses[t_idx][1] += eff_mag * tok_mass
    return masses


def finalize_offpolicy_grad_scales(
    tasks_ordered: list[str],
    global_masses: list[list[float]],
    *,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
) -> dict[str, float]:
    """Convert global `[G_pos, G_neg]` task masses into clipped `alpha_grp` scales."""
    scales: dict[str, float] = {}
    for tid, (g_pos, g_neg) in zip(tasks_ordered, global_masses):
        if g_pos > 1e-8 and g_neg > 1e-8:
            raw = float(g_neg) / float(g_pos)
            scales[tid] = min(max(raw, float(min_scale)), float(max_scale))
    return scales


def load_optimizer_state(
    optimizer: torch.optim.Optimizer,
    path: Path,
    *,
    device: torch.device,
    lr: float,
    weight_decay: float,
    adam_beta2: float,
) -> bool:
    """Reload persistent AdamW state across RL waves while honoring current CLI hyperparameters."""
    if not path or not path.is_file():
        return False
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state)
    for grp in optimizer.param_groups:
        grp["lr"] = float(lr)
        grp["weight_decay"] = float(weight_decay)
        grp["betas"] = (0.9, float(adam_beta2))
    for st in optimizer.state.values():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device)
    return True


def save_optimizer_state(optimizer: torch.optim.Optimizer, path: Path) -> None:
    """Persist AdamW state atomically on CPU so momentum/variance carry seamlessly across waves."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = optimizer.state_dict()
    cpu_state: dict[Any, Any] = {}
    for k, st in sd["state"].items():
        cpu_state[k] = {sk: (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv) for sk, sv in st.items()}
    payload = {"state": cpu_state, "param_groups": sd["param_groups"]}
    tmp = path.parent / f".{path.name}.tmp"
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def shard_turns_balanced(turns: list[PreparedRLTurn], world_size: int, rank: int) -> list[PreparedRLTurn]:
    """Deterministically shard turns across DDP ranks by descending sequence length (snake balancing).

    Guarantees identical step count across all ranks (zero NCCL straggler hang) by trimming
    at most ``world_size - 1`` shortest tail turns if ``len(turns)`` is not divisible by ``world_size``.
    """
    if world_size <= 1:
        return list(turns)
    ordered = sorted(
        turns,
        key=lambda t: (t.prompt_token_count_vllm + len(t.output_token_ids), t.episode_key, t.turn_idx),
        reverse=True,
    )
    usable = (len(ordered) // world_size) * world_size
    if usable == 0:
        return []
    ordered = ordered[:usable]
    # Snake assignment across blocks of size world_size balances total tokens per rank closely.
    mine: list[PreparedRLTurn] = []
    for blk_idx in range(0, usable, world_size):
        block = ordered[blk_idx : blk_idx + world_size]
        pick = rank if ((blk_idx // world_size) % 2 == 0) else (world_size - 1 - rank)
        mine.append(block[pick])
    return mine


def gather_response_logprobs(
    logits: torch.Tensor,
    full_input_ids: torch.Tensor,
    prompt_len: int,
    response_len: int,
) -> torch.Tensor:
    """Extract exact FP32 per-token log-probabilities for ``response_len`` tokens starting at ``prompt_len``.

    Supports BOTH:
      - Full-sequence logits ``[1, P + L, V]`` (slices ``[P - 1 : P - 1 + L]``), AND
      - Sliced logits from ``logits_to_keep = L + 1`` of shape ``[1, L + 1, V]`` (slices ``[:L]``),
        which avoids projecting ~7,500 prompt tokens through the 248K-vocab lm_head (~10 GiB VRAM saved!).
    """
    if response_len <= 0:
        return torch.empty((0,), dtype=torch.float32, device=logits.device)
    if prompt_len < 1:
        raise ValueError(f"prompt_len must be >= 1, got {prompt_len}")

    seq_logits = int(logits.shape[1])
    total_len = int(full_input_ids.shape[1])
    if seq_logits == response_len + 1:
        resp_logits = logits[0, :response_len, :].float()                                # [L, V]
    elif seq_logits == total_len:
        resp_logits = logits[0, prompt_len - 1 : prompt_len - 1 + response_len, :].float()
    else:
        raise ValueError(
            f"Unexpected logits seq dim {seq_logits} (expected {response_len + 1} for sliced or {total_len} for full)"
        )
    target_ids = full_input_ids[0, prompt_len : prompt_len + response_len].long()        # [L]
    log_probs = F.log_softmax(resp_logits, dim=-1)
    return log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)                    # [L]


def build_multimodal_turn_tensors(
    processor: Any,
    turn: PreparedRLTurn,
    device: torch.device,
    *,
    max_seq_len: int = 32768,
    image_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Tokenize prompt + 1920x1080 screenshot via AutoProcessor and append exact vLLM output_token_ids."""
    from PIL import Image

    pil_images = []
    for p in turn.image_paths:
        if image_cache is not None and p in image_cache:
            pil_images.append(image_cache[p])
        else:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if image_cache is not None:
                    image_cache[p] = rgb
                pil_images.append(rgb)

    if pil_images:
        enc = processor(text=[turn.prompt_text], images=pil_images, return_tensors="pt")
    else:
        enc = processor(text=[turn.prompt_text], return_tensors="pt")

    prompt_ids = enc["input_ids"]  # [1, P]
    prompt_len = int(prompt_ids.shape[1])
    resp_ids = torch.tensor([turn.output_token_ids], dtype=prompt_ids.dtype)  # [1, L]
    resp_len = int(resp_ids.shape[1])

    if prompt_len + resp_len > max_seq_len:
        raise ValueError(
            f"Turn {turn.episode_key} t={turn.turn_idx} exceeds max_seq_len={max_seq_len} "
            f"(prompt={prompt_len}, resp={resp_len})"
        )

    full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
    full_mask = torch.ones_like(full_ids)
    model_inputs: dict[str, torch.Tensor] = {
        "input_ids": full_ids.to(device),
        "attention_mask": full_mask.to(device),
    }
    for k, v in enc.items():
        if k in {"input_ids", "attention_mask"}:
            continue
        if isinstance(v, torch.Tensor):
            if k in {"mm_token_type_ids", "token_type_ids"} and v.ndim == 2 and v.shape[1] == prompt_len:
                # Qwen3.5 3D RoPE uses mm_token_type_ids aligned with full input_ids (0 = text response tokens).
                pad_zeros = torch.zeros((v.shape[0], resp_len), dtype=v.dtype)
                v = torch.cat([v, pad_zeros], dim=1)
            model_inputs[k] = v.to(device)
    return model_inputs, prompt_len, resp_len


def _adapter_state_digest(model: Any, adapter_name: str) -> str:
    from peft import get_peft_model_state_dict

    h = hashlib.sha256()
    sd = get_peft_model_state_dict(model, adapter_name=adapter_name)
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _save_flat_policy_adapter(peft_model: Any, out_dir: Path, adapter_name: str = "policy") -> None:
    """Save a flat safe8 adapter directory (adapter_model.safetensors + adapter_config.json) for vLLM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # PEFT creates a subdirectory out_dir/<adapter_name> when multiple adapters exist; flatten cleanly.
    tmp_root = out_dir.parent / f".{out_dir.name}.peft_tmp"
    peft_model.save_pretrained(str(tmp_root), selected_adapters=[adapter_name])
    src = tmp_root / adapter_name if (tmp_root / adapter_name / "adapter_model.safetensors").is_file() else tmp_root
    if not (src / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Expected adapter_model.safetensors under {src}")
    for item in src.iterdir():
        if item.is_file():
            dst = out_dir / item.name
            dst.write_bytes(item.read_bytes())
    import shutil
    shutil.rmtree(tmp_root, ignore_errors=True)


def run_rl_wave_update(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one distributed DDP RLOO-N + TIS + frozen-ep2 KL wave update."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from g1.training.acceptance import SAFE8_TARGETS, frozen_digest, target_modules

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (rank == 0)

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    t_start = time.monotonic()
    cfg = RLObjectiveConfig(
        advantage_mode=args.advantage_mode,
        loss_norm_mode=args.loss_norm_mode,
        eps_low=args.eps_low,
        eps_high=args.eps_high,
        tis_cap=args.tis_cap,
        dual_clip_c=args.dual_clip_c,
        beta_kl=args.beta_kl,
        min_valid_group=args.min_valid_group,
        terminal_done_neg_weight=args.terminal_done_neg_weight,
        luffy_gamma=args.luffy_gamma,
        offpolicy_shaping_mode=args.offpolicy_shaping_mode,
        offpolicy_think_weight=args.offpolicy_think_weight,
        offpolicy_stop_floor=args.offpolicy_stop_floor,
        offpolicy_mask_tool_eos=args.offpolicy_mask_tool_eos,
        offpolicy_done_turn_weight=args.offpolicy_done_turn_weight,
        neg_delimiter_guard=args.neg_delimiter_guard,
        neg_think_weight=args.neg_think_weight,
    )
    cfg.validate()

    episodes = [
        json.loads(ln)
        for ln in Path(args.joined_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    teacher_bank_by_task: dict[str, dict[str, Any]] | None = None
    teacher_images_dir: Path | None = None
    if args.luffy_teacher_bank:
        bank_path = Path(args.luffy_teacher_bank)
        if bank_path.is_file():
            teacher_bank_by_task = {}
            for ln in bank_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    tid = str(rec["task_id"])
                    if tid not in teacher_bank_by_task:
                        teacher_bank_by_task[tid] = rec
            teacher_images_dir = Path(args.luffy_images_dir) if args.luffy_images_dir else (bank_path.parent / "images")
    all_turns, data_stats = prepare_active_rl_turns(
        episodes,
        Path(args.images_dir),
        cfg,
        max_turns_per_episode=args.max_turns_per_episode,
        teacher_bank_by_task=teacher_bank_by_task,
        teacher_images_dir=teacher_images_dir,
        luffy_anneal_solves=args.luffy_anneal_solves,
    )
    raw_minibatches = partition_task_minibatches(all_turns, args.tasks_per_step, seed=args.seed)

    # Pre-plan task-contiguous DDP-balanced minibatches identically on every rank.
    planned_mbs: list[dict[str, Any]] = []
    total_local_turns = 0
    total_global_tokens = 0
    for mb_turns in raw_minibatches:
        kept_turns, denom_by_ep, mb_tokens, mb_eps = compute_minibatch_turn_denoms(
            mb_turns, world_size=world_size, loss_norm_mode=cfg.loss_norm_mode
        )
        local_mb = shard_turns_balanced(kept_turns, world_size, rank)
        if not local_mb or mb_tokens <= 0:
            continue
        planned_mbs.append({
            "local_turns": local_mb,
            "denom_by_ep": denom_by_ep,
            "global_tokens": mb_tokens,
            "global_episodes": mb_eps,
            "tasks": sorted({t.task_id for t in kept_turns}),
        })
        total_local_turns += len(local_mb)
        total_global_tokens += mb_tokens

    if is_main:
        print(
            f"[RL-Learner] Loaded {len(episodes)} episodes -> {data_stats} | "
            f"minibatches={len(planned_mbs)} (tasks_per_step={args.tasks_per_step}, loss_norm={cfg.loss_norm_mode})",
            flush=True,
        )
    if not planned_mbs or total_local_turns == 0:
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        raise RuntimeError(f"Zero active RL turns available for update! data_stats={data_stats}")

    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    base = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    )
    base.config.use_cache = False

    safe8_cfg = {"mode": "real_cua_sft", "lora_target_modules": sorted(SAFE8_TARGETS)}
    mod_names = target_modules(base, safe8_cfg)
    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.0,
        target_modules=mod_names,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg, adapter_name="policy")
    set_peft_model_state_dict(peft_model, load_peft_weights(args.init_adapter, device="cpu"), adapter_name="policy")

    same_as_ref = Path(args.init_adapter).resolve() == Path(args.ref_adapter).resolve()
    need_ref_forward = (cfg.beta_kl > 0.0)
    if need_ref_forward:
        peft_model.add_adapter("ref_ep2", lora_cfg)
        set_peft_model_state_dict(peft_model, load_peft_weights(args.ref_adapter, device="cpu"), adapter_name="ref_ep2")

    # Freeze everything except "policy" LoRA weights!
    peft_model.set_adapter("policy")
    for name, p in peft_model.named_parameters():
        p.requires_grad_(".policy." in name)

    peft_model.to(device)
    frozen_before = frozen_digest(peft_model) if is_main else ""
    policy_before = _adapter_state_digest(peft_model, "policy") if is_main else ""

    # Pass 0: Precompute detached old_trainer_logp (and ref_logp when beta_kl > 0) for each minibatch.
    # Cache CPU preprocessed multimodal tensors (pixel_values + input_ids) to avoid repeated PNG decode.
    # Pre-decode unique PNGs in parallel across 8 threads to eliminate Lustre sequential I/O stalls.
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    unique_img_paths = sorted({p for mb in planned_mbs for t in mb["local_turns"] for p in t.image_paths})

    def _decode_png(p: str) -> tuple[str, Any]:
        with Image.open(p) as im:
            return p, im.convert("RGB")

    image_cache: dict[str, Any] = {}
    if unique_img_paths:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for p_str, rgb_im in pool.map(_decode_png, unique_img_paths):
                image_cache[p_str] = rgb_im

    peft_model.eval()
    prompt_len_mismatches = 0
    engine_diffs: list[float] = []
    all_offpolicy_scales: dict[str, float] = {}

    with torch.no_grad():
        for mb in planned_mbs:
            mb_ref_lps: list[torch.Tensor] = []
            mb_old_lps: list[torch.Tensor] = []
            for turn in mb["local_turns"]:
                inputs, p_len, r_len = build_multimodal_turn_tensors(
                    processor, turn, device, image_cache=image_cache
                )
                if (not turn.is_offpolicy) and turn.prompt_token_count_vllm and p_len != turn.prompt_token_count_vllm:
                    prompt_len_mismatches += 1

                if need_ref_forward:
                    peft_model.set_adapter("ref_ep2")
                    out_ref = peft_model(**inputs, logits_to_keep=r_len + 1)
                    lp_ref = gather_response_logprobs(out_ref.logits, inputs["input_ids"], p_len, r_len).cpu()
                else:
                    lp_ref = None

                if turn.is_offpolicy and not args.offpolicy_grad_balance:
                    # Off-policy traces without runtime grad-balance skip policy Pass-0 forward.
                    lp_old = lp_ref if lp_ref is not None else torch.zeros((r_len,), dtype=torch.float32)
                elif need_ref_forward and same_as_ref:
                    lp_old = lp_ref
                else:
                    peft_model.set_adapter("policy")
                    out_old = peft_model(**inputs, logits_to_keep=r_len + 1)
                    lp_old = gather_response_logprobs(out_old.logits, inputs["input_ids"], p_len, r_len).cpu()

                if lp_ref is None:
                    lp_ref = lp_old
                mb_ref_lps.append(lp_ref)
                mb_old_lps.append(lp_old)

                if not turn.is_offpolicy:
                    vllm_lp = torch.tensor(turn.vllm_logprobs, dtype=torch.float32)
                    engine_diffs.append(float((lp_old - vllm_lp).abs().mean().item()))

            mb["cached_ref_lps"] = mb_ref_lps
            mb["cached_old_lps"] = mb_old_lps

            if args.offpolicy_grad_balance and data_stats.get("n_tasks_luffy_injected", 0) > 0:
                local_masses = compute_local_offpolicy_grad_masses(
                    mb["local_turns"],
                    mb_old_lps,
                    mb["denom_by_ep"],
                    mb["tasks"],
                    cfg,
                )
                mass_t = torch.tensor(local_masses, dtype=torch.float64, device=device)
                if world_size > 1:
                    dist.all_reduce(mass_t, op=dist.ReduceOp.SUM)
                mb_scales = finalize_offpolicy_grad_scales(
                    mb["tasks"],
                    mass_t.cpu().tolist(),
                    min_scale=0.25,
                    max_scale=args.max_offpolicy_grad_scale,
                )
                mb["offpolicy_task_scales"] = mb_scales
                all_offpolicy_scales.update(mb_scales)
            else:
                mb["offpolicy_task_scales"] = {}

    local_mean_drift = sum(engine_diffs) / max(1, len(engine_diffs))
    drift_tensor = torch.tensor([local_mean_drift, float(prompt_len_mismatches)], device=device)
    if world_size > 1:
        dist.all_reduce(drift_tensor, op=dist.ReduceOp.SUM)
    global_mean_drift = float(drift_tensor[0].item()) / world_size
    global_prompt_mismatches = int(drift_tensor[1].item())

    if is_main:
        mean_off_s = (
            sum(all_offpolicy_scales.values()) / len(all_offpolicy_scales)
            if all_offpolicy_scales
            else 1.0
        )
        print(
            f"[RL-Learner] Precompute done: mean|logp_PEFT - logp_vLLM|={global_mean_drift:.4f}, "
            f"prompt_len_mismatches={global_prompt_mismatches}, ref_pass={'ON' if need_ref_forward else 'OFF(kl=0)'}, "
            f"shaping={cfg.offpolicy_shaping_mode}, grad_balance_tasks={len(all_offpolicy_scales)} (mean_scale={mean_off_s:.3f})",
            flush=True,
        )
    if global_mean_drift > args.max_engine_logp_drift:
        if world_size > 1:
            dist.destroy_process_group()
        raise RuntimeError(
            f"ABORT: PEFT-vs-vLLM mean logprob drift {global_mean_drift:.4f} exceeds "
            f"max_engine_logp_drift={args.max_engine_logp_drift:.4f}! Check tokenizer/image parity."
        )

    # Switch to trainable policy + gradient checkpointing (26 GiB / 80 GiB, 100% OOM-proof) + DDP wrapper.
    peft_model.set_adapter("policy")
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.train()

    train_module: Any = peft_model
    if world_size > 1:
        train_module = torch.nn.parallel.DistributedDataParallel(
            peft_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, args.adam_beta2),
        weight_decay=args.weight_decay,
    )
    optimizer_loaded = False
    if args.init_optimizer:
        optimizer_loaded = load_optimizer_state(
            optimizer,
            Path(args.init_optimizer),
            device=device,
            lr=args.lr,
            weight_decay=args.weight_decay,
            adam_beta2=args.adam_beta2,
        )
        if is_main:
            print(f"[RL-Learner] Persistent AdamW state loaded={optimizer_loaded} from {args.init_optimizer}", flush=True)

    global_tokens = total_global_tokens
    epoch_logs: list[dict[str, Any]] = []
    step_logs: list[dict[str, Any]] = []
    step_counter = 0

    for ppo_ep in range(1, args.ppo_epochs + 1):
        ep_pg_sum = 0.0
        ep_kl_sum = 0.0
        ep_tis_w_sum = 0.0
        ep_tis_clip = 0
        ep_ppo_clip = 0
        ep_grad_norms: list[float] = []

        for mb_idx, mb in enumerate(planned_mbs, start=1):
            optimizer.zero_grad(set_to_none=True)
            mb_pg_sum = 0.0
            mb_kl_sum = 0.0
            mb_tis_w_sum = 0.0
            mb_tis_clip = 0
            mb_ppo_clip = 0

            local_turns_mb = mb["local_turns"]
            denom_by_ep = mb["denom_by_ep"]
            mb_global_tokens = mb["global_tokens"]
            n_local = len(local_turns_mb)

            for idx, (turn, ref_lp_cpu, old_lp_cpu) in enumerate(
                zip(local_turns_mb, mb["cached_ref_lps"], mb["cached_old_lps"])
            ):
                inputs, p_len, r_len = build_multimodal_turn_tensors(
                    processor, turn, device, image_cache=image_cache
                )
                is_last = (idx == n_local - 1)
                sync_ctx = (
                    train_module.no_sync()
                    if (world_size > 1 and not is_last)
                    else torch.enable_grad()
                )
                with sync_ctx:
                    out = train_module(**inputs, logits_to_keep=r_len + 1)
                    cur_lp = gather_response_logprobs(out.logits, inputs["input_ids"], p_len, r_len)
                    if turn.is_offpolicy:
                        off_scale = float(mb.get("offpolicy_task_scales", {}).get(turn.task_id, 1.0))
                        res = compute_luffy_offpolicy_turn_loss(
                            cur_logp=cur_lp,
                            ref_logp=ref_lp_cpu.to(device),
                            advantage=turn.advantage,
                            cfg=cfg,
                            turn_weight=turn.turn_weight * off_scale,
                            target_ids=turn.output_token_ids,
                            is_done_call=turn.is_done_call,
                        )
                    else:
                        res = compute_rloo_tis_turn_loss(
                            cur_logp=cur_lp,
                            old_trainer_logp=old_lp_cpu.to(device),
                            vllm_logp=torch.tensor(turn.vllm_logprobs, dtype=torch.float32, device=device),
                            ref_logp=ref_lp_cpu.to(device),
                            advantage=turn.advantage,
                            cfg=cfg,
                            turn_weight=turn.turn_weight,
                            target_ids=turn.output_token_ids,
                            is_done_call=turn.is_done_call,
                        )
                    turn_denom = float(denom_by_ep[turn.episode_key])
                    scaled_loss = res.loss_sum / turn_denom
                    if not torch.isfinite(scaled_loss):
                        raise RuntimeError(f"Non-finite RL loss on {turn.episode_key} t={turn.turn_idx}")
                    scaled_loss.backward()

                mb_pg_sum += res.pg_loss_sum
                mb_kl_sum += res.kl_sum
                mb_tis_w_sum += res.mean_tis_weight * res.num_tokens
                mb_tis_clip += res.tis_clipped_tokens
                mb_ppo_clip += res.ppo_clipped_tokens

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.max_grad_norm).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm={grad_norm} at ppo_epoch={ppo_ep} mb={mb_idx}")
            optimizer.step()
            step_counter += 1
            ep_grad_norms.append(grad_norm)

            mb_agg = torch.tensor([mb_pg_sum, mb_kl_sum, mb_tis_w_sum, float(mb_tis_clip), float(mb_ppo_clip)], device=device)
            if world_size > 1:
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
                "mean_tis_weight": round(float(mb_agg[2].item()) / mb_global_tokens, 5),
                "tis_clip_frac": round(float(mb_agg[3].item()) / mb_global_tokens, 5),
                "ppo_clip_frac": round(float(mb_agg[4].item()) / mb_global_tokens, 5),
                "grad_norm": round(grad_norm, 5),
            }
            step_logs.append(s_rec)
            ep_pg_sum += float(mb_agg[0].item())
            ep_kl_sum += float(mb_agg[1].item())
            ep_tis_w_sum += float(mb_agg[2].item())
            ep_tis_clip += int(mb_agg[3].item())
            ep_ppo_clip += int(mb_agg[4].item())

        rec = {
            "ppo_epoch": ppo_ep,
            "num_steps": len(planned_mbs),
            "mean_pg_loss": round(ep_pg_sum / max(1, global_tokens), 6),
            "mean_kl": round(ep_kl_sum / max(1, global_tokens), 6),
            "mean_tis_weight": round(ep_tis_w_sum / max(1, global_tokens), 5),
            "tis_clip_frac": round(ep_tis_clip / max(1, global_tokens), 5),
            "ppo_clip_frac": round(ep_ppo_clip / max(1, global_tokens), 5),
            "grad_norm": round(max(ep_grad_norms) if ep_grad_norms else 0.0, 5),
            "mean_grad_norm": round(sum(ep_grad_norms) / max(1, len(ep_grad_norms)), 5),
            "global_tokens": global_tokens,
        }
        epoch_logs.append(rec)
        if is_main:
            print(f"[RL-Learner] ppo_epoch={ppo_ep} ({len(planned_mbs)} steps): {json.dumps(rec)}", flush=True)

    image_cache.clear()
    summary: dict[str, Any] = {}
    if is_main:
        out_dir = Path(args.output_adapter_dir)
        _save_flat_policy_adapter(peft_model, out_dir, adapter_name="policy")
        if args.output_optimizer:
            save_optimizer_state(optimizer, Path(args.output_optimizer))
        policy_after = _adapter_state_digest(peft_model, "policy")
        frozen_after = frozen_digest(peft_model)

        # Reload check: load saved flat adapter back and verify exact tensor match!
        reloaded = load_peft_weights(str(out_dir), device="cpu")
        h_reload = hashlib.sha256()
        for k in sorted(reloaded):
            t = reloaded[k].detach().cpu().contiguous()
            h_reload.update(k.encode("utf-8"))
            h_reload.update(t.view(torch.uint8).numpy().tobytes())
        reload_equal = (h_reload.hexdigest() == policy_after)

        summary = {
            "schema_version": 2,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS" if (policy_after != policy_before and frozen_after == frozen_before and reload_equal) else "FAIL",
            "init_adapter": str(args.init_adapter),
            "ref_adapter": str(args.ref_adapter),
            "output_adapter_dir": str(out_dir),
            "optimizer_loaded": optimizer_loaded,
            "output_optimizer": str(args.output_optimizer or ""),
            "world_size": world_size,
            "lr": args.lr,
            "adam_beta2": args.adam_beta2,
            "weight_decay": args.weight_decay,
            "ppo_epochs": args.ppo_epochs,
            "tasks_per_step": args.tasks_per_step,
            "total_optimizer_steps": step_counter,
            "max_grad_norm": args.max_grad_norm,
            "objective_config": asdict(cfg),
            "offpolicy_grad_balance": {
                "enabled": bool(args.offpolicy_grad_balance),
                "max_scale": float(args.max_offpolicy_grad_scale),
                "num_scaled_tasks": len(all_offpolicy_scales),
                "mean_scale": round(
                    sum(all_offpolicy_scales.values()) / max(1, len(all_offpolicy_scales)), 4
                ) if all_offpolicy_scales else 1.0,
                "task_scales": {k: round(v, 4) for k, v in sorted(all_offpolicy_scales.items())},
            },
            "data_stats": data_stats,
            "global_tokens_updated": global_tokens,
            "engine_parity": {
                "mean_abs_peft_vs_vllm_logp_diff": round(global_mean_drift, 5),
                "prompt_len_mismatches": global_prompt_mismatches,
            },
            "epochs": epoch_logs,
            "steps": step_logs,
            "integrity": {
                "changed_adapter_weights": policy_after != policy_before,
                "frozen_base_unchanged": frozen_after == frozen_before,
                "adapter_reload_equal": reload_equal,
                "policy_digest_before": policy_before,
                "policy_digest_after": policy_after,
            },
            "wall_seconds": round(time.monotonic() - t_start, 2),
        }
        receipt_path = Path(args.out_summary) if args.out_summary else (out_dir / "rl-update-summary.json")
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[RL-Learner] DONE status={summary['status']} steps={step_counter} wall={summary['wall_seconds']}s -> {out_dir}", flush=True)
        if summary["status"] != "PASS":
            raise RuntimeError(f"RL learner integrity check FAILED: {summary['integrity']}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 DDP GRPO/RLOO + TIS LoRA RL learner (CUA-Lite aligned)")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--init-adapter", required=True)
    parser.add_argument("--ref-adapter", required=True)
    parser.add_argument("--joined-jsonl", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output-adapter-dir", required=True)
    parser.add_argument("--out-summary", default="")
    parser.add_argument("--init-optimizer", default="", help="Optional persisted AdamW optimizer.pt from prior wave")
    parser.add_argument("--output-optimizer", default="", help="Optional output path to persist AdamW optimizer.pt")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--adam-beta2", type=float, default=0.98)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--tasks-per-step", type=int, default=2, help="Task-contiguous active tasks per optimizer step (0=full wave)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--advantage-mode", default="grpo_std", choices=["rloo", "dr_grpo", "grpo_std"])
    parser.add_argument("--loss-norm-mode", default="trajectory_mean", choices=["trajectory_mean", "token_mean"])
    parser.add_argument("--eps-low", type=float, default=0.20)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--dual-clip-c", type=float, default=3.0)
    parser.add_argument("--beta-kl", type=float, default=0.002)
    parser.add_argument("--min-valid-group", type=int, default=2)
    parser.add_argument("--terminal-done-neg-weight", type=float, default=1.0)
    parser.add_argument("--max-engine-logp-drift", type=float, default=0.25)
    parser.add_argument("--max-turns-per-episode", type=int, default=42, help="Max turns retained per trajectory")
    parser.add_argument("--luffy-teacher-bank", default="", help="Optional verified off-policy teacher episodes JSONL for LUFFY dead0 rescue")
    parser.add_argument("--luffy-images-dir", default="", help="Directory of content-addressed PNGs for LUFFY teacher episodes")
    parser.add_argument("--luffy-gamma", type=float, default=0.1, help="LUFFY policy-shaping gamma in f(p)=p/(p+gamma)")
    parser.add_argument("--luffy-anneal-solves", type=int, default=1, help="Inject LUFFY teacher only when on-policy solves < N (1=dead0 only)")
    parser.add_argument(
        "--offpolicy-shaping-mode",
        default="luffy",
        choices=["luffy", "one_minus_p"],
        help="Off-policy shaping surrogate: legacy 'luffy' or non-vanishing 'one_minus_p'",
    )
    parser.add_argument(
        "--offpolicy-grad-balance",
        action="store_true",
        help="Enable Pass-0 per-task 1:1 positive-vs-negative logit-gradient norm balancing on injected dead0 tasks",
    )
    parser.add_argument("--max-offpolicy-grad-scale", type=float, default=4.0)
    parser.add_argument("--offpolicy-think-weight", type=float, default=1.0)
    parser.add_argument("--offpolicy-stop-floor", type=float, default=0.0)
    parser.add_argument("--offpolicy-mask-tool-eos", action="store_true")
    parser.add_argument("--offpolicy-done-turn-weight", type=float, default=1.0)
    parser.add_argument("--neg-delimiter-guard", action="store_true")
    parser.add_argument("--neg-think-weight", type=float, default=1.0)
    args = parser.parse_args()
    run_rl_wave_update(args)


if __name__ == "__main__":
    main()
