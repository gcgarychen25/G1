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
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from g1.training.online_rl.objective import (
    RLObjectiveConfig,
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


def prepare_active_rl_turns(
    episodes: list[dict[str, Any]],
    images_dir: Path,
    cfg: RLObjectiveConfig,
    *,
    max_turns_per_episode: int = 30,
) -> tuple[list[PreparedRLTurn], dict[str, Any]]:
    """Group episodes by task_id, compute RLOO-N advantages, and flatten active turns."""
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
            ep_turns = ep_turns[:max_turns_per_episode]
            n_active_episodes += 1
            last_idx = len(ep_turns) - 1
            is_premature_done_ep = bool(ep.get("premature_done", False))

            for idx, t in enumerate(ep_turns):
                out_ids = [int(x) for x in (t.get("output_token_ids") or [])]
                vllm_lps = [float(x) for x in (t.get("output_logprobs") or [])]
                if not out_ids or len(out_ids) != len(vllm_lps):
                    continue
                img_paths = [str(images_dir / f"{sha}.png") for sha in (t.get("image_sha256s") or [])]
                tw = 1.0
                if adv < 0.0 and is_premature_done_ep and idx == last_idx and t.get("is_done_call", False):
                    tw = float(cfg.terminal_done_neg_weight)

                if adv > 0.0:
                    pos_tokens += len(out_ids)
                else:
                    neg_tokens += len(out_ids)

                turns.append(PreparedRLTurn(
                    episode_key=f"{task_id}#s{int(ep.get('sample_idx', 0)):02d}",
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
                ))

    stats = {
        "n_tasks_total": n_tasks,
        "n_tasks_active": n_active_tasks,
        "n_tasks_dropped_zero_var": n_dropped_zero_var,
        "n_tasks_dropped_insufficient_valid": n_dropped_insufficient,
        "n_episodes_active": n_active_episodes,
        "n_episodes_masked_invalid": n_masked_invalid,
        "n_episodes_unmatched_skipped": n_unmatched_skipped,
        "n_turns_active": len(turns),
        "pos_advantage_tokens": pos_tokens,
        "neg_advantage_tokens": neg_tokens,
        "neg_to_pos_token_ratio": round(neg_tokens / max(1, pos_tokens), 3),
    }
    return turns, stats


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
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Tokenize prompt + 1920x1080 screenshot via AutoProcessor and append exact vLLM output_token_ids."""
    from PIL import Image

    pil_images = []
    for p in turn.image_paths:
        with Image.open(p) as im:
            pil_images.append(im.convert("RGB"))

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
        eps_low=args.eps_low,
        eps_high=args.eps_high,
        tis_cap=args.tis_cap,
        dual_clip_c=args.dual_clip_c,
        beta_kl=args.beta_kl,
        min_valid_group=args.min_valid_group,
        terminal_done_neg_weight=args.terminal_done_neg_weight,
    )
    cfg.validate()

    episodes = [
        json.loads(ln)
        for ln in Path(args.joined_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    all_turns, data_stats = prepare_active_rl_turns(episodes, Path(args.images_dir), cfg)
    local_turns = shard_turns_balanced(all_turns, world_size, rank)

    if is_main:
        print(f"[RL-Learner] Loaded {len(episodes)} episodes -> {data_stats}", flush=True)
    if not local_turns:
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
    peft_model.add_adapter("ref_ep2", lora_cfg)
    set_peft_model_state_dict(peft_model, load_peft_weights(args.ref_adapter, device="cpu"), adapter_name="ref_ep2")

    # Freeze everything except "policy" LoRA weights!
    peft_model.set_adapter("policy")
    for name, p in peft_model.named_parameters():
        p.requires_grad_(".policy." in name)

    peft_model.to(device)
    frozen_before = frozen_digest(peft_model) if is_main else ""
    policy_before = _adapter_state_digest(peft_model, "policy") if is_main else ""

    # Pass 0: Precompute detached ref_logp and old_trainer_logp on this rank's turns.
    # Cache CPU preprocessed multimodal tensors (pixel_values + input_ids) across PPO epochs
    # to avoid repeating PIL PNG decode + AutoProcessor smart_resize on every epoch (~35% faster!).
    peft_model.eval()
    cached_inputs_cpu: list[tuple[dict[str, torch.Tensor], int, int]] = []
    cached_ref_lps: list[torch.Tensor] = []
    cached_old_lps: list[torch.Tensor] = []
    prompt_len_mismatches = 0
    engine_diffs: list[float] = []

    with torch.no_grad():
        for turn in local_turns:
            inputs_cpu, p_len, r_len = build_multimodal_turn_tensors(processor, turn, torch.device("cpu"))
            cached_inputs_cpu.append((inputs_cpu, p_len, r_len))
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs_cpu.items()}
            if turn.prompt_token_count_vllm and p_len != turn.prompt_token_count_vllm:
                prompt_len_mismatches += 1

            peft_model.set_adapter("ref_ep2")
            out_ref = peft_model(**inputs, logits_to_keep=r_len + 1)
            lp_ref = gather_response_logprobs(out_ref.logits, inputs["input_ids"], p_len, r_len).cpu()
            cached_ref_lps.append(lp_ref)

            if same_as_ref:
                lp_old = lp_ref
            else:
                peft_model.set_adapter("policy")
                out_old = peft_model(**inputs, logits_to_keep=r_len + 1)
                lp_old = gather_response_logprobs(out_old.logits, inputs["input_ids"], p_len, r_len).cpu()
            cached_old_lps.append(lp_old)

            vllm_lp = torch.tensor(turn.vllm_logprobs, dtype=torch.float32)
            engine_diffs.append(float((lp_old - vllm_lp).abs().mean().item()))

    local_mean_drift = sum(engine_diffs) / max(1, len(engine_diffs))
    drift_tensor = torch.tensor([local_mean_drift, float(prompt_len_mismatches)], device=device)
    if world_size > 1:
        dist.all_reduce(drift_tensor, op=dist.ReduceOp.SUM)
    global_mean_drift = float(drift_tensor[0].item()) / world_size
    global_prompt_mismatches = int(drift_tensor[1].item())

    if is_main:
        print(
            f"[RL-Learner] Precompute done: mean|logp_PEFT - logp_vLLM|={global_mean_drift:.4f}, "
            f"prompt_len_mismatches={global_prompt_mismatches}",
            flush=True,
        )
    if global_mean_drift > args.max_engine_logp_drift:
        if world_size > 1:
            dist.destroy_process_group()
        raise RuntimeError(
            f"ABORT: PEFT-vs-vLLM mean logprob drift {global_mean_drift:.4f} exceeds "
            f"max_engine_logp_drift={args.max_engine_logp_drift:.4f}! Check tokenizer/image parity."
        )

    # Switch to trainable policy + gradient checkpointing + DDP wrapper.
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
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    local_tokens = sum(len(t.output_token_ids) for t in local_turns)
    tok_tensor = torch.tensor([local_tokens], dtype=torch.long, device=device)
    if world_size > 1:
        dist.all_reduce(tok_tensor, op=dist.ReduceOp.SUM)
    global_tokens = int(tok_tensor.item())
    # DDP averages gradients by 1/W, so dividing local loss_sum by (global_tokens / W) yields exact global Token-Mean!
    loss_denom = float(global_tokens) / float(world_size)

    epoch_logs: list[dict[str, Any]] = []
    for ppo_ep in range(1, args.ppo_epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        ep_pg_sum = 0.0
        ep_kl_sum = 0.0
        ep_tis_w_sum = 0.0
        ep_tis_clip = 0
        ep_ppo_clip = 0
        ep_max_diff = 0.0

        n_local = len(local_turns)
        for idx, (turn, (inputs_cpu, p_len, r_len), ref_lp_cpu, old_lp_cpu) in enumerate(
            zip(local_turns, cached_inputs_cpu, cached_ref_lps, cached_old_lps)
        ):
            is_last = (idx == n_local - 1)
            sync_ctx = (
                train_module.no_sync()
                if (world_size > 1 and not is_last)
                else torch.enable_grad()
            )
            with sync_ctx:
                inputs = {k: v.to(device, non_blocking=True) for k, v in inputs_cpu.items()}
                out = train_module(**inputs, logits_to_keep=r_len + 1)
                cur_lp = gather_response_logprobs(out.logits, inputs["input_ids"], p_len, r_len)
                res = compute_rloo_tis_turn_loss(
                    cur_logp=cur_lp,
                    old_trainer_logp=old_lp_cpu.to(device),
                    vllm_logp=torch.tensor(turn.vllm_logprobs, dtype=torch.float32, device=device),
                    ref_logp=ref_lp_cpu.to(device),
                    advantage=turn.advantage,
                    cfg=cfg,
                    turn_weight=turn.turn_weight,
                )
                scaled_loss = res.loss_sum / loss_denom
                if not torch.isfinite(scaled_loss):
                    raise RuntimeError(f"Non-finite RL loss on {turn.episode_key} t={turn.turn_idx}")
                scaled_loss.backward()

            ep_pg_sum += res.pg_loss_sum
            ep_kl_sum += res.kl_sum
            ep_tis_w_sum += res.mean_tis_weight * res.num_tokens
            ep_tis_clip += res.tis_clipped_tokens
            ep_ppo_clip += res.ppo_clipped_tokens
            ep_max_diff = max(ep_max_diff, res.max_abs_engine_logp_diff)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.max_grad_norm).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm={grad_norm} at ppo_epoch={ppo_ep}")
        optimizer.step()

        agg = torch.tensor([ep_pg_sum, ep_kl_sum, ep_tis_w_sum, float(ep_tis_clip), float(ep_ppo_clip)], device=device)
        if world_size > 1:
            dist.all_reduce(agg, op=dist.ReduceOp.SUM)
        rec = {
            "ppo_epoch": ppo_ep,
            "mean_pg_loss": round(float(agg[0].item()) / global_tokens, 6),
            "mean_kl": round(float(agg[1].item()) / global_tokens, 6),
            "mean_tis_weight": round(float(agg[2].item()) / global_tokens, 5),
            "tis_clip_frac": round(float(agg[3].item()) / global_tokens, 5),
            "ppo_clip_frac": round(float(agg[4].item()) / global_tokens, 5),
            "grad_norm": round(grad_norm, 5),
            "global_tokens": global_tokens,
        }
        epoch_logs.append(rec)
        if is_main:
            print(f"[RL-Learner] ppo_epoch={ppo_ep}: {json.dumps(rec)}", flush=True)

    summary: dict[str, Any] = {}
    if is_main:
        out_dir = Path(args.output_adapter_dir)
        _save_flat_policy_adapter(peft_model, out_dir, adapter_name="policy")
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
            "schema_version": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS" if (policy_after != policy_before and frozen_after == frozen_before and reload_equal) else "FAIL",
            "init_adapter": str(args.init_adapter),
            "ref_adapter": str(args.ref_adapter),
            "output_adapter_dir": str(out_dir),
            "world_size": world_size,
            "lr": args.lr,
            "ppo_epochs": args.ppo_epochs,
            "max_grad_norm": args.max_grad_norm,
            "objective_config": asdict(cfg),
            "data_stats": data_stats,
            "global_tokens_updated": global_tokens,
            "engine_parity": {
                "mean_abs_peft_vs_vllm_logp_diff": round(global_mean_drift, 5),
                "prompt_len_mismatches": global_prompt_mismatches,
            },
            "epochs": epoch_logs,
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
        print(f"[RL-Learner] DONE status={summary['status']} wall={summary['wall_seconds']}s -> {out_dir}", flush=True)
        if summary["status"] != "PASS":
            raise RuntimeError(f"RL learner integrity check FAILED: {summary['integrity']}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 DDP RLOO-N + TIS + frozen-ep2 KL LoRA RL learner")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--init-adapter", required=True)
    parser.add_argument("--ref-adapter", required=True)
    parser.add_argument("--joined-jsonl", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output-adapter-dir", required=True)
    parser.add_argument("--out-summary", default="")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--advantage-mode", default="rloo", choices=["rloo", "dr_grpo", "grpo_std"])
    parser.add_argument("--eps-low", type=float, default=0.20)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--dual-clip-c", type=float, default=3.0)
    parser.add_argument("--beta-kl", type=float, default=0.015)
    parser.add_argument("--min-valid-group", type=int, default=2)
    parser.add_argument("--terminal-done-neg-weight", type=float, default=1.0)
    parser.add_argument("--max-engine-logp-drift", type=float, default=0.25)
    args = parser.parse_args()
    run_rl_wave_update(args)


if __name__ == "__main__":
    main()
