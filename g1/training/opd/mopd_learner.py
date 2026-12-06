"""Stage 5 Task 2 Same-Base Multi-Teacher On-Policy Distillation (MOPD) DDP Learner.

Consolidates multiple same-lineage `safe8 r=64` LoRA specialists back into ONE unified
Qwen3.5-4B LoRA adapter (2.05% params, zero router at inference) on 4x A100 DDP:
  - Single frozen Qwen3.5-4B BF16 base holding 4 co-resident LoRA adapters (364 MiB each):
      * "student"        (trainable, init from 3-way SVD merge or Stage 1 ep2)
      * "teacher_iw"     (frozen Stage 3B lo_rl_step_12 -> Impress + Writer ONLY)
      * "teacher_calc"   (frozen Stage 5 specialist_calc_rl -> Calc ONLY)
      * "teacher_anchor" (frozen Stage 1 ep2 -> 6 general domains + multi_apps)
  - Pass 0 (pre-DDP, torch.no_grad): caches CPU multimodal inputs and precomputes exact
    Top-64 + Tail-Bucket `TeacherTopKTargets` per turn via `peft_model.set_adapter(teacher)`,
    avoiding any DDP hook interference and bounding VRAM via `logits_to_keep = r_len + 1`.
  - Pass 1 (DDP): updates ONLY `"student"` via `TopKTailJSDLoss(beta=0.5)` with exact
    episode-then-turn weighting, persistent AdamW across waves, per-domain JSD logging,
    and pairwise cross-domain gradient cosine similarity `cos(g_i, g_j)` diagnostics.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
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

from g1.training.online_rl.learner import (
    PreparedRLTurn,
    _adapter_state_digest,
    _save_flat_policy_adapter,
    build_multimodal_turn_tensors,
    load_optimizer_state,
    save_optimizer_state,
)
from g1.training.opd.objective import (
    TeacherTopKTargets,
    build_distill_loss,
    pack_teacher_topk,
)


TEACHER_IW = "teacher_iw"
TEACHER_CALC = "teacher_calc"
TEACHER_ANCHOR = "teacher_anchor"


def route_domain_to_teacher(task_id: str, domain: str = "") -> str:
    """Strictly route each task/domain to its designated same-base specialist teacher.

    Hard anti-negative-transfer invariant:
      - Impress / Writer -> `teacher_iw` (lo_rl_step_12; NEVER scores Calc!)
      - Calc             -> `teacher_calc` (specialist_calc_rl)
      - All other domains (chrome, gimp, os, thunderbird, vlc, vs_code, multi_apps) -> `teacher_anchor` (ep2)
    """
    d = (domain or "").strip().lower()
    t = (task_id or "").strip().lower()
    if d == "multi_apps" or "multi_apps" in t or t.startswith("synth_apps"):
        return TEACHER_ANCHOR
    if d == "libreoffice_calc" or (
        not d and ("libreoffice_calc" in t or t.startswith("synth_calc") or t.startswith("g1_calc_bridge"))
    ):
        return TEACHER_CALC
    if d in {"libreoffice_impress", "libreoffice_writer"} or (
        not d and (
            "libreoffice_impress" in t
            or "libreoffice_writer" in t
            or t.startswith("synth_impress")
            or t.startswith("synth_writer")
        )
    ):
        return TEACHER_IW
    return TEACHER_ANCHOR


@dataclass(frozen=True)
class PreparedMOPDTurn:
    episode_key: str
    task_id: str
    domain: str
    teacher_adapter: str
    turn_idx: int
    prompt_text: str
    image_paths: list[str]
    prompt_token_count_vllm: int
    output_token_ids: list[int]
    episode_num_turns: int
    episode_return: float = 0.0
    is_done_call: bool = False


def prepare_mopd_turns(
    episodes: list[dict[str, Any]],
    images_dir: Path,
    *,
    max_turns_per_episode: int = 30,
) -> tuple[list[PreparedMOPDTurn], dict[str, Any]]:
    """Flatten valid student rollout episodes into domain-routed MOPD turns (ALL turns, including r=0)."""
    turns: list[PreparedMOPDTurn] = []
    by_teacher: dict[str, int] = defaultdict(int)
    eps_by_teacher: dict[str, int] = defaultdict(int)
    n_skipped_invalid = 0

    for ep in episodes:
        if not bool(ep.get("valid", False)) or not bool(ep.get("all_turns_matched", True)):
            n_skipped_invalid += 1
            continue
        ep_turns = (ep.get("turns") or [])[:max_turns_per_episode]
        valid_ts = [
            (idx, t, [int(x) for x in (t.get("output_token_ids") or [])])
            for idx, t in enumerate(ep_turns)
            if (t.get("output_token_ids") or [])
        ]
        if not valid_ts:
            n_skipped_invalid += 1
            continue
        tid = str(ep["task_id"])
        dom = str(ep.get("domain") or "")
        teacher = route_domain_to_teacher(tid, dom)
        if dom == "libreoffice_calc" and teacher != TEACHER_CALC:
            raise AssertionError(f"Calc task {tid} routed to {teacher} instead of {TEACHER_CALC}!")

        ep_key = f"{tid}#s{int(ep.get('sample_idx', 0)):02d}"
        ep_ret = float(ep.get("episode_return") or 0.0)
        n_ep_turns = len(valid_ts)
        eps_by_teacher[teacher] += 1
        for idx, t, out_ids in valid_ts:
            img_paths = [str(images_dir / f"{sha}.png") for sha in (t.get("image_sha256s") or [])]
            is_done = bool(t.get("is_done_call", False))
            turns.append(
                PreparedMOPDTurn(
                    episode_key=ep_key,
                    task_id=tid,
                    domain=dom or teacher,
                    teacher_adapter=teacher,
                    turn_idx=int(t.get("turn_idx", idx)),
                    prompt_text=str(t["prompt_text"]),
                    image_paths=img_paths,
                    prompt_token_count_vllm=len(t.get("prompt_token_ids") or []),
                    output_token_ids=out_ids,
                    episode_num_turns=n_ep_turns,
                    episode_return=ep_ret,
                    is_done_call=is_done,
                )
            )
            by_teacher[teacher] += 1

    stats = {
        "n_episodes_total": len(episodes),
        "n_episodes_valid": sum(eps_by_teacher.values()),
        "n_episodes_skipped": n_skipped_invalid,
        "n_turns_total": len(turns),
        "episodes_by_teacher": dict(sorted(eps_by_teacher.items())),
        "turns_by_teacher": dict(sorted(by_teacher.items())),
    }
    return turns, stats


def partition_mopd_minibatches(
    turns: list[PreparedMOPDTurn],
    episodes_per_step: int = 8,
    *,
    seed: int = 42,
) -> list[list[PreparedMOPDTurn]]:
    """Pack balanced episode-contiguous minibatches interleaving all 3 teacher domains."""
    if not turns:
        return []
    by_ep: dict[str, list[PreparedMOPDTurn]] = defaultdict(list)
    ep_teacher: dict[str, str] = {}
    for t in turns:
        by_ep[t.episode_key].append(t)
        ep_teacher[t.episode_key] = t.teacher_adapter

    # Round-robin across teacher buckets so every minibatch mixes IW + Calc + Anchor.
    buckets: dict[str, list[str]] = defaultdict(list)
    for ek, tch in sorted(ep_teacher.items()):
        buckets[tch].append(ek)
    rng = random.Random(int(seed))
    for tch in buckets:
        rng.shuffle(buckets[tch])

    interleaved_eps: list[str] = []
    keys = sorted(buckets.keys())
    while any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k]:
                interleaved_eps.append(buckets[k].pop())

    if episodes_per_step <= 0 or episodes_per_step >= len(interleaved_eps):
        return [list(turns)]

    batches: list[list[PreparedMOPDTurn]] = []
    for i in range(0, len(interleaved_eps), episodes_per_step):
        chunk: list[PreparedMOPDTurn] = []
        for ek in interleaved_eps[i : i + episodes_per_step]:
            chunk.extend(by_ep[ek])
        batches.append(chunk)
    return batches


def compute_mopd_turn_weights(
    mb_turns: list[PreparedMOPDTurn],
    *,
    world_size: int,
) -> tuple[list[PreparedMOPDTurn], dict[str, float], int]:
    """DDP-pad/trim turns to a multiple of world_size and compute exact episode-then-turn scale.

    Each kept turn gets weight ``world_size / (n_episodes * ep_kept_turns[ep_key])`` so DDP
    gradient averaging yields exact equal weight ``1 / n_episodes`` per episode and equal
    weight per turn within an episode.
    """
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

    ep_turns: dict[str, int] = defaultdict(int)
    for t in kept:
        ep_turns[t.episode_key] += 1
    n_eps = len(ep_turns)
    scale_by_ep: dict[str, float] = {}
    for ek, m_e in ep_turns.items():
        scale_by_ep[ek] = float(max(1, world_size)) / float(max(1, n_eps) * max(1, m_e))
    return kept, scale_by_ep, n_eps


def shard_mopd_turns_snake(turns: list[PreparedMOPDTurn], world_size: int, rank: int) -> list[PreparedMOPDTurn]:
    """Length-balanced snake sharding across DDP ranks."""
    if world_size <= 1:
        return list(turns)
    usable = (len(turns) // world_size) * world_size
    kept = turns[:usable]
    out: list[PreparedMOPDTurn] = []
    for idx, t in enumerate(kept):
        block = idx // world_size
        pos = idx % world_size
        target_rank = pos if (block % 2 == 0) else (world_size - 1 - pos)
        if target_rank == rank:
            out.append(t)
    return out


def compute_pairwise_grad_cosines(grad_vecs: dict[str, torch.Tensor]) -> dict[str, float]:
    """Compute exact pairwise cosine similarity cos(g_i, g_j) across domain gradient vectors."""
    names = sorted(grad_vecs.keys())
    out: dict[str, float] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            va = grad_vecs[a].float()
            vb = grad_vecs[b].float()
            na = float(torch.linalg.norm(va).item())
            nb = float(torch.linalg.norm(vb).item())
            if na > 1e-12 and nb > 1e-12:
                cos = float(torch.dot(va, vb).item() / (na * nb))
            else:
                cos = 0.0
            out[f"{a}__vs__{b}"] = round(cos, 5)
    return out


def _as_rl_turn_for_inputs(t: PreparedMOPDTurn) -> PreparedRLTurn:
    return PreparedRLTurn(
        episode_key=t.episode_key,
        task_id=t.task_id,
        sample_idx=0,
        turn_idx=t.turn_idx,
        advantage=0.0,
        turn_weight=1.0,
        prompt_text=t.prompt_text,
        image_paths=t.image_paths,
        prompt_token_count_vllm=t.prompt_token_count_vllm,
        output_token_ids=t.output_token_ids,
        vllm_logprobs=[],
    )


def _extract_response_logits(logits: torch.Tensor, prompt_len: int, response_len: int) -> torch.Tensor:
    """Slice exact next-token logits [L, V] predicting response_ids[0..L-1]."""
    seq_len = logits.shape[1]
    if seq_len == response_len + 1:
        return logits[0, :response_len, :]
    start = prompt_len - 1
    return logits[0, start : start + response_len, :]


def effective_calc_poe_alpha(
    base_alpha: float,
    *,
    verifier_gate: bool = False,
    episode_return: float = 0.0,
    is_done_call: bool = False,
) -> float:
    """Compute per-turn Calc specialist PoE weight in [0, 1].

    When ``verifier_gate=True``, solved Calc rollouts (``episode_return >= 0.99``) and
    terminal ``Done.`` turns (``is_done_call=True``) anchor 100% to ``ep2`` (``alpha=0.0``),
    applying ``rl_step_3`` PoE strictly on non-Done action steps of failed Calc episodes.
    """
    alpha = float(base_alpha)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"calc_poe_alpha must lie in [0, 1], got {base_alpha}")
    if verifier_gate and (float(episode_return) >= 0.99 or bool(is_done_call)):
        return 0.0
    return alpha


def blend_calc_poe_logits(
    calc_logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    calc_poe_alpha: float = 0.55,
) -> torch.Tensor:
    """Logit-space Product-of-Experts blend ``(1 - alpha) * z_anchor + alpha * z_calc``.

    Equivalent to geometric probability pooling ``p_PoE(y|s) propto p_ep2(y|s)^(1-a) * p_calc(y|s)^a``
    without intermediate hidden-state weight-averaging interference across layers.
    """
    alpha = float(calc_poe_alpha)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"calc_poe_alpha must lie in [0, 1], got {calc_poe_alpha}")
    return (1.0 - alpha) * anchor_logits.float() + alpha * calc_logits.float()


def run_mopd_wave_update(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one 4x A100 DDP same-base Multi-Teacher On-Policy Distillation wave."""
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
    distill_loss = build_distill_loss(args.loss_name)
    episodes = [
        json.loads(ln)
        for ln in Path(args.joined_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    all_turns, data_stats = prepare_mopd_turns(episodes, Path(args.images_dir))
    raw_mbs = partition_mopd_minibatches(all_turns, episodes_per_step=args.episodes_per_step, seed=args.seed)

    planned_mbs: list[dict[str, Any]] = []
    for mb_turns in raw_mbs:
        kept, scale_by_ep, n_eps = compute_mopd_turn_weights(mb_turns, world_size=world_size)
        local_mb = shard_mopd_turns_snake(kept, world_size, rank)
        if not local_mb or n_eps <= 0:
            continue
        planned_mbs.append({
            "local_turns": local_mb,
            "scale_by_ep": scale_by_ep,
            "n_episodes": n_eps,
        })

    if is_main:
        print(f"[MOPD-Learner] Loaded {len(episodes)} eps -> {data_stats} | minibatches={len(planned_mbs)}", flush=True)
    if not planned_mbs:
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        raise RuntimeError(f"Zero valid MOPD turns! data_stats={data_stats}")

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

    peft_model = get_peft_model(base, lora_cfg, adapter_name="student")
    set_peft_model_state_dict(peft_model, load_peft_weights(args.init_student, device="cpu"), adapter_name="student")

    teacher_paths = {
        TEACHER_IW: args.teacher_iw_adapter,
        TEACHER_CALC: args.teacher_calc_adapter,
        TEACHER_ANCHOR: args.teacher_anchor_adapter,
    }
    for t_name, t_path in teacher_paths.items():
        peft_model.add_adapter(t_name, lora_cfg)
        set_peft_model_state_dict(peft_model, load_peft_weights(t_path, device="cpu"), adapter_name=t_name)

    peft_model.set_adapter("student")
    for name, p in peft_model.named_parameters():
        p.requires_grad_(".student." in name)

    peft_model.to(device)
    frozen_before = frozen_digest(peft_model) if is_main else ""
    student_before = _adapter_state_digest(peft_model, "student") if is_main else ""

    # Pass 0 (pre-DDP): pre-decode unique PNGs in parallel across 8 threads + precompute compact Top-64 + Tail targets!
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

    calc_poe_alpha = float(getattr(args, "calc_poe_alpha", 1.0))
    calc_verifier_gate = bool(getattr(args, "calc_verifier_gate", False))
    if not (0.0 <= calc_poe_alpha <= 1.0):
        raise ValueError(f"calc_poe_alpha must lie in [0, 1], got {calc_poe_alpha}")

    peft_model.eval()
    with torch.no_grad():
        for mb in planned_mbs:
            mb_targets_cpu: list[TeacherTopKTargets] = []
            for turn in mb["local_turns"]:
                inputs, p_len, r_len = build_multimodal_turn_tensors(
                    processor, _as_rl_turn_for_inputs(turn), device, image_cache=image_cache
                )
                if turn.teacher_adapter == TEACHER_CALC:
                    turn_alpha = effective_calc_poe_alpha(
                        calc_poe_alpha,
                        verifier_gate=calc_verifier_gate,
                        episode_return=turn.episode_return,
                        is_done_call=turn.is_done_call,
                    )
                    if turn_alpha <= 0.0:
                        peft_model.set_adapter(TEACHER_ANCHOR)
                        out_a = peft_model(**inputs, logits_to_keep=r_len + 1)
                        t_logits = _extract_response_logits(out_a.logits, p_len, r_len)
                    elif turn_alpha >= 1.0:
                        peft_model.set_adapter(TEACHER_CALC)
                        out_c = peft_model(**inputs, logits_to_keep=r_len + 1)
                        t_logits = _extract_response_logits(out_c.logits, p_len, r_len)
                    else:
                        peft_model.set_adapter(TEACHER_CALC)
                        out_c = peft_model(**inputs, logits_to_keep=r_len + 1)
                        z_calc = _extract_response_logits(out_c.logits, p_len, r_len)
                        peft_model.set_adapter(TEACHER_ANCHOR)
                        out_a = peft_model(**inputs, logits_to_keep=r_len + 1)
                        z_anc = _extract_response_logits(out_a.logits, p_len, r_len)
                        t_logits = blend_calc_poe_logits(z_calc, z_anc, turn_alpha)
                else:
                    peft_model.set_adapter(turn.teacher_adapter)
                    out_t = peft_model(**inputs, logits_to_keep=r_len + 1)
                    t_logits = _extract_response_logits(out_t.logits, p_len, r_len)
                target_ids = torch.tensor(turn.output_token_ids, dtype=torch.long, device=device)
                tgt = pack_teacher_topk(t_logits, target_ids, k=args.topk, tau=args.tau).cpu()
                mb_targets_cpu.append(tgt)
            mb["cached_targets_cpu"] = mb_targets_cpu

    # Lock active adapter to "student" before DDP wrapping (zero teacher switching inside DDP!).
    peft_model.set_adapter("student")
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

    # Optional cross-domain gradient cosine probe on first minibatch (exact subspace interference telemetry).
    grad_cosines: dict[str, float] = {}
    if args.log_grad_cosine and planned_mbs:
        probe_mb = planned_mbs[0]
        domain_grad_vecs: dict[str, torch.Tensor] = {}
        for t_name in (TEACHER_IW, TEACHER_CALC, TEACHER_ANCHOR):
            optimizer.zero_grad(set_to_none=True)
            cnt = 0
            for turn, tgt_cpu in zip(
                probe_mb["local_turns"], probe_mb["cached_targets_cpu"]
            ):
                if turn.teacher_adapter != t_name:
                    continue
                inputs, p_len, r_len = build_multimodal_turn_tensors(
                    processor, _as_rl_turn_for_inputs(turn), device, image_cache=image_cache
                )
                with (train_module.no_sync() if world_size > 1 else torch.enable_grad()):
                    out = train_module(**inputs, logits_to_keep=r_len + 1)
                    s_logits = _extract_response_logits(out.logits, p_len, r_len)
                    loss_out = distill_loss.compute_turn_loss(s_logits, tgt_cpu)
                    loss_out.loss.backward()
                cnt += 1
            flat = torch.cat([
                (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1))
                for p in trainable_params
            ])
            cnt_t = torch.tensor([float(cnt)], device=device)
            if world_size > 1:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
            if cnt_t.item() > 0:
                domain_grad_vecs[t_name] = (flat / cnt_t.item()).cpu()
        optimizer.zero_grad(set_to_none=True)
        grad_cosines = compute_pairwise_grad_cosines(domain_grad_vecs)
        if is_main:
            print(f"[MOPD-Learner] Cross-domain grad cosine: {grad_cosines}", flush=True)

    step_logs: list[dict[str, Any]] = []
    step_counter = 0
    jsd_by_teacher_sum: dict[str, float] = defaultdict(float)
    jsd_by_teacher_cnt: dict[str, int] = defaultdict(int)

    for ep_idx in range(1, args.epochs + 1):
        for mb_idx, mb in enumerate(planned_mbs, start=1):
            optimizer.zero_grad(set_to_none=True)
            local_turns_mb = mb["local_turns"]
            scale_by_ep = mb["scale_by_ep"]
            n_local = len(local_turns_mb)
            mb_jsd_sum = 0.0
            mb_tok_sum = 0

            for idx, (turn, tgt_cpu) in enumerate(
                zip(local_turns_mb, mb["cached_targets_cpu"])
            ):
                inputs, p_len, r_len = build_multimodal_turn_tensors(
                    processor, _as_rl_turn_for_inputs(turn), device, image_cache=image_cache
                )
                is_last = (idx == n_local - 1)
                sync_ctx = (
                    train_module.no_sync()
                    if (world_size > 1 and not is_last)
                    else torch.enable_grad()
                )
                with sync_ctx:
                    out = train_module(**inputs, logits_to_keep=r_len + 1)
                    s_logits = _extract_response_logits(out.logits, p_len, r_len)
                    loss_out = distill_loss.compute_turn_loss(s_logits, tgt_cpu)
                    scaled = loss_out.loss * float(scale_by_ep[turn.episode_key])
                    if not torch.isfinite(scaled):
                        raise RuntimeError(f"Non-finite MOPD loss on {turn.episode_key} t={turn.turn_idx}")
                    scaled.backward()

                mb_jsd_sum += loss_out.mean_jsd
                mb_tok_sum += loss_out.num_tokens
                jsd_by_teacher_sum[turn.teacher_adapter] += loss_out.mean_jsd
                jsd_by_teacher_cnt[turn.teacher_adapter] += 1

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.max_grad_norm).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm={grad_norm} at step={step_counter + 1}")
            optimizer.step()
            step_counter += 1

            agg = torch.tensor([mb_jsd_sum, float(n_local), float(mb_tok_sum)], device=device)
            if world_size > 1:
                dist.all_reduce(agg, op=dist.ReduceOp.SUM)
            step_logs.append({
                "step": step_counter,
                "epoch": ep_idx,
                "minibatch": mb_idx,
                "mean_jsd": round(float(agg[0].item()) / max(1.0, float(agg[1].item())), 6),
                "tokens": int(agg[2].item()),
                "grad_norm": round(grad_norm, 5),
            })

    image_cache.clear()

    # Reduce per-teacher JSD telemetry across ranks
    per_teacher_jsd: dict[str, float] = {}
    for t_name in (TEACHER_IW, TEACHER_CALC, TEACHER_ANCHOR):
        tv = torch.tensor([jsd_by_teacher_sum[t_name], float(jsd_by_teacher_cnt[t_name])], device=device)
        if world_size > 1:
            dist.all_reduce(tv, op=dist.ReduceOp.SUM)
        if tv[1].item() > 0:
            per_teacher_jsd[t_name] = round(float(tv[0].item() / tv[1].item()), 6)

    summary: dict[str, Any] = {}
    if is_main:
        out_dir = Path(args.output_adapter_dir)
        _save_flat_policy_adapter(peft_model, out_dir, adapter_name="student")
        if args.output_optimizer:
            save_optimizer_state(optimizer, Path(args.output_optimizer))
        student_after = _adapter_state_digest(peft_model, "student")
        frozen_after = frozen_digest(peft_model)

        reloaded = load_peft_weights(str(out_dir), device="cpu")
        h_reload = hashlib.sha256()
        for k in sorted(reloaded):
            t = reloaded[k].detach().cpu().contiguous()
            h_reload.update(k.encode("utf-8"))
            h_reload.update(t.view(torch.uint8).numpy().tobytes())
        reload_equal = (h_reload.hexdigest() == student_after)

        summary = {
            "schema_version": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS" if (student_after != student_before and frozen_after == frozen_before and reload_equal) else "FAIL",
            "init_student": str(args.init_student),
            "teachers": teacher_paths,
            "output_adapter_dir": str(out_dir),
            "optimizer_loaded": optimizer_loaded,
            "loss_name": args.loss_name,
            "calc_poe_alpha": calc_poe_alpha,
            "calc_verifier_gate": calc_verifier_gate,
            "topk": args.topk,
            "tau": args.tau,
            "lr": args.lr,
            "total_steps": step_counter,
            "data_stats": data_stats,
            "per_teacher_mean_jsd": per_teacher_jsd,
            "cross_domain_grad_cosine": grad_cosines,
            "steps": step_logs,
            "integrity": {
                "changed_adapter_weights": student_after != student_before,
                "frozen_base_unchanged": frozen_after == frozen_before,
                "adapter_reload_equal": reload_equal,
                "student_digest_before": student_before,
                "student_digest_after": student_after,
            },
            "wall_seconds": round(time.monotonic() - t_start, 2),
        }
        receipt_path = Path(args.out_summary) if args.out_summary else (out_dir / "mopd-update-summary.json")
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[MOPD-Learner] DONE status={summary['status']} steps={step_counter} per_teacher_jsd={per_teacher_jsd} wall={summary['wall_seconds']}s", flush=True)
        if summary["status"] != "PASS":
            raise RuntimeError(f"MOPD learner integrity check FAILED: {summary['integrity']}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 5 Same-Base Multi-Teacher On-Policy Distillation (MOPD) DDP Learner")
    p.add_argument("--model-path", required=True)
    p.add_argument("--init-student", required=True)
    p.add_argument("--teacher-iw-adapter", required=True, help="Frozen lo_rl_step_12 (Impress + Writer ONLY)")
    p.add_argument("--teacher-calc-adapter", required=True, help="Frozen specialist_calc_rl (Calc ONLY)")
    p.add_argument("--teacher-anchor-adapter", required=True, help="Frozen Stage 1 ep2 (General + Multi-App anchor)")
    p.add_argument("--joined-jsonl", required=True)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--output-adapter-dir", required=True)
    p.add_argument("--out-summary", default="")
    p.add_argument("--init-optimizer", default="")
    p.add_argument("--output-optimizer", default="")
    p.add_argument("--loss-name", default="jsd_0.5", choices=["jsd_0.5", "reverse_kl"])
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--adam-beta2", type=float, default=0.98)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--episodes-per-step", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--calc-poe-alpha", type=float, default=1.0, help="Logit PoE weight on teacher_calc vs teacher_anchor for Calc turns")
    p.add_argument("--calc-verifier-gate", action="store_true", help="Anchor solved Calc episodes and Done turns 100% to ep2")
    p.add_argument("--log-grad-cosine", action="store_true")
    args = p.parse_args()
    run_mopd_wave_update(args)


if __name__ == "__main__":
    main()
