"""Serial 1-GPU Gate B MVP runner (v0 live rollout -> 9B Top-64 -> 1 JSD_0.5 step -> v1 hot reload + confirm)."""
from __future__ import annotations

import asyncio
import inspect
import os
from pathlib import Path
import shutil
import time
from typing import Any

import torch

from g1.contracts import append_jsonl, write_json
from g1.runtime.rollouts.harbor_client import HarborPoolClient
from g1.runtime.rollouts.runner import HarborRolloutRunner
from g1.runtime.serving import SGLangClient
from .learner import OPDLoRALearner
from .teacher import LocalHFTopKTeacher, build_turn_model_inputs, forward_response_logits


async def _call_maybe_async(fn, *args, **kwargs):
    res = fn(*args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


async def run_serial_mvp(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Execute Gate B end-to-end on 1x A100 80GB against one live Harbor OSWorld task."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    from transformers import AutoProcessor

    student_path = config["student_model_path"]
    teacher_path = config["teacher_model_path"]
    weight_sync_mode = config.get("weight_sync_mode", "update_weights_from_disk")
    processor = AutoProcessor.from_pretrained(student_path, local_files_only=True, trust_remote_code=False)

    pool_client = HarborPoolClient(
        pool_urls=config["pool_urls"],
        auth_token_env=config.get("pool_auth_token_env", "G1_POOL_AUTH_TOKEN"),
        ca_cert_path=config.get("pool_ca_cert"),
    )
    pool_health = await pool_client.health()

    train_server_cfg = dict(config["server"])
    train_server_cfg.update(config.get("train_sampling", {}))

    rollout_runner = HarborRolloutRunner(
        pool_client=pool_client,
        processor=processor,
        cua_lite_path=config["cua_lite_path"],
        server_base_config=train_server_cfg,
        agent_config=config["agent"],
        env_config=config["environment"],
    )

    device = config.get("learner_device", "cuda:0")
    learner = OPDLoRALearner(
        model_path=student_path,
        processor=processor,
        target_modules=config["lora"]["target_modules"],
        output_dir=out_dir,
        device=device,
        lora_r=config["lora"].get("r", 16),
        lora_alpha=config["lora"].get("alpha", 32),
        lora_dropout=config["lora"].get("dropout", 0.0),
        lr=config["optimizer"].get("lr", 1.5e-5),
        betas=tuple(config["optimizer"].get("betas", [0.9, 0.95])),
        weight_decay=config["optimizer"].get("weight_decay", 0.01),
        grad_clip=config["optimizer"].get("grad_clip", 1.0),
        total_updates=config["optimizer"].get("total_updates", 20),
        loss_name=config.get("distill_loss", "jsd_0.5"),
        attn_implementation=config.get("attn_implementation", "sdpa"),
        seed=int(config.get("seed", 42)),
    )
    v0_dir = learner.publish_adapter(version=0)

    sglang_admin = SGLangClient(train_server_cfg, out_dir / "sglang-admin", seed=int(config.get("seed", 42)))
    v0_lora_path: str | None = None
    v0_load: dict[str, Any] = {"mode": weight_sync_mode, "skipped_base_v0": True}
    if weight_sync_mode == "lora_adapter":
        v0_lora_path = "opd_v0"
        v0_load = await _call_maybe_async(sglang_admin.load_lora_adapter, v0_lora_path, str(v0_dir))

    task = config["task"]
    print(f"[Gate B] Starting v0 live rollout on {task['application']}/{task['task_id']}...", flush=True)
    ep_v0 = await rollout_runner.run_episode(
        run_id=config["run_id"],
        application=task["application"],
        task_id=task["task_id"],
        split="dev",
        seed=int(config.get("seed", 101)),
        policy_version=0,
        lora_path=v0_lora_path,
        output_dir=out_dir / "episodes" / "v0",
        return_logprob=True,
    )
    append_jsonl(
        out_dir / "events.jsonl",
        {"event": "rollout_v0", "status": ep_v0.status, "reward": ep_v0.reward, "turns": len(ep_v0.turns), "tokens": ep_v0.total_output_tokens},
    )
    print(
        f"[Gate B] v0 finished: status={ep_v0.status} turns={len(ep_v0.turns)} "
        f"tokens={ep_v0.total_output_tokens} reward={ep_v0.reward} reset={ep_v0.reset_seconds}s",
        flush=True,
    )
    if not ep_v0.trainable_turns:
        raise RuntimeError(f"Gate B v0 rollout produced zero trainable turns: {ep_v0.status} {ep_v0.error_detail}")

    # Score v0 episode with frozen 9B teacher, then offload 9B before 4B backward on 1-GPU MVP.
    print("[Gate B] Loading frozen Qwen3.5-9B teacher & scoring v0 trajectory...", flush=True)
    teacher = LocalHFTopKTeacher(
        model_path=teacher_path,
        processor=processor,
        device=device,
        k=int(config.get("topk", 64)),
        tau=float(config.get("tau", 1.0)),
        attn_implementation=config.get("attn_implementation", "sdpa"),
    )
    teacher_targets, score_stats = teacher.score_episode(ep_v0)
    teacher.offload_to_cpu()
    append_jsonl(out_dir / "events.jsonl", {"event": "teacher_score_v0", **score_stats})
    print(
        f"[Gate B] 9B scored {score_stats['scored_tokens']} tok in {score_stats['wall_seconds']}s "
        f"({score_stats['tokens_per_sec']} tok/s)",
        flush=True,
    )

    # Execute 1 JSD_0.5 LoRA optimizer step & atomically publish v1.
    print("[Gate B] Running 1 JSD_0.5 LoRA update step on 4B learner...", flush=True)
    update_stats = learner.update_on_batch([ep_v0], [teacher_targets])
    v1_dir = learner.publish_adapter(version=1)
    ckpt_path = learner.save_checkpoint({"stage": "gate_b_v1"})
    append_jsonl(out_dir / "events.jsonl", {"event": "update_v1", **update_stats})
    print(
        f"[Gate B] Update v1: jsd={update_stats['batch_jsd']} grad_norm={update_stats['grad_norm']} "
        f"v0_logp_drift_mean={update_stats['mean_logprob_drift']} max={update_stats['max_logprob_drift']} "
        f"lora_changed={update_stats['lora_changed']} base_unchanged={update_stats['base_unchanged']} "
        f"peak_vram={update_stats['peak_vram_gb']}GB",
        flush=True,
    )

    # Hot-reload v1 onto the SAME live SGLang server.
    v1_lora_path: str | None = None
    shm_sync_dir: Path | None = None
    t_reload0 = time.monotonic()
    if weight_sync_mode == "lora_adapter":
        v1_lora_path = "opd_v1"
        v1_load = await _call_maybe_async(sglang_admin.load_lora_adapter, v1_lora_path, str(v1_dir))
    else:
        shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else out_dir
        shm_sync_dir = shm_base / f"g1-opd-sync-{os.getpid()}" / "v1"
        export_info = await asyncio.to_thread(learner.export_merged_delta_shard, shm_sync_dir)
        upd_resp = await _call_maybe_async(
            sglang_admin.update_weights_from_disk,
            str(shm_sync_dir),
            flush_cache=True,
            weight_version="v1",
        )
        v1_load = {"mode": weight_sync_mode, "export": export_info, "update_response": upd_resp}
        if not upd_resp.get("success", False):
            raise RuntimeError(f"SGLang update_weights_from_disk failed: {upd_resp}")
    reload_seconds = round(time.monotonic() - t_reload0, 3)
    print(f"[Gate B] SGLang hot-reloaded v1 ({weight_sync_mode}) in {reload_seconds}s", flush=True)

    # Live confirmation rollout with v1!
    try:
        print(f"[Gate B] Starting v1 confirmation rollout on {task['application']}/{task['task_id']}...", flush=True)
        ep_v1 = await rollout_runner.run_episode(
            run_id=config["run_id"],
            application=task["application"],
            task_id=task["task_id"],
            split="dev",
            seed=int(config.get("seed", 101)) + 1,
            policy_version=1,
            lora_path=v1_lora_path,
            output_dir=out_dir / "episodes" / "v1",
            return_logprob=True,
        )
    finally:
        if shm_sync_dir is not None and shm_sync_dir.parent.exists():
            shutil.rmtree(shm_sync_dir.parent, ignore_errors=True)

    append_jsonl(
        out_dir / "events.jsonl",
        {"event": "rollout_v1", "status": ep_v1.status, "reward": ep_v1.reward, "turns": len(ep_v1.turns), "tokens": ep_v1.total_output_tokens},
    )

    # Verify v1 SGLang behavior_logprobs match updated v1 PEFT learner logprobs!
    v1_max_drift = None
    v1_mean_drift = None
    if ep_v1.trainable_turns:
        learner.model.eval()
        drifts_v1 = []
        max_v1 = 0.0
        with torch.inference_mode():
            for turn in ep_v1.trainable_turns:
                if not turn.behavior_logprobs or len(turn.behavior_logprobs) != len(turn.output_ids):
                    continue
                inputs, target_ids = build_turn_model_inputs(processor, turn, ep_v1.episode_dir)
                logits = forward_response_logits(learner.model, inputs, len(turn.output_ids), learner.device)
                lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target_ids.to(learner.device).unsqueeze(-1)).squeeze(-1).cpu()
                beh = torch.tensor(turn.behavior_logprobs, dtype=torch.float32)
                diff = (beh - lp).abs()
                drifts_v1.append(float(diff.mean().item()))
                max_v1 = max(max_v1, float(diff.max().item()))
        if drifts_v1:
            v1_mean_drift = round(sum(drifts_v1) / len(drifts_v1), 6)
            v1_max_drift = round(max_v1, 6)

    probe_kl = learner.compute_probe_kl_to_base([(ep_v0.trainable_turns[0], ep_v0.episode_dir)])

    mean_drift_tol = float(config.get("v1_mean_drift_tolerance", 0.08))
    passed = (
        len(ep_v0.trainable_turns) >= 1
        and len(ep_v1.trainable_turns) >= 1
        and all(len(t.output_ids) == len(t.behavior_logprobs) and len(t.output_ids) > 0 for t in ep_v0.trainable_turns)
        and all(len(t.output_ids) == len(t.behavior_logprobs) and len(t.output_ids) > 0 for t in ep_v1.trainable_turns)
        and update_stats["lora_changed"] is True
        and update_stats["base_unchanged"] is True
        and (v1_mean_drift is not None and v1_mean_drift < mean_drift_tol)
    )

    summary = {
        "gate": "B",
        "passed": passed,
        "weight_sync_mode": weight_sync_mode,
        "wall_seconds": round(time.monotonic() - t_all, 3),
        "pool_health": pool_health,
        "v0_adapter_dir": str(v0_dir),
        "v1_adapter_dir": str(v1_dir),
        "checkpoint": str(ckpt_path),
        "v0_load": v0_load,
        "v1_load": v1_load,
        "v1_reload_seconds": reload_seconds,
        "v0_episode": {
            "status": ep_v0.status,
            "reward": ep_v0.reward,
            "turns": len(ep_v0.turns),
            "tokens": ep_v0.total_output_tokens,
            "reset_seconds": ep_v0.reset_seconds,
            "wait_standby_seconds": ep_v0.wait_standby_seconds,
            "mean_think_chars": round(ep_v0.mean_think_chars, 1),
        },
        "teacher_score": score_stats,
        "update_v1": update_stats,
        "v1_episode": {
            "status": ep_v1.status,
            "reward": ep_v1.reward,
            "turns": len(ep_v1.turns),
            "tokens": ep_v1.total_output_tokens,
            "reset_seconds": ep_v1.reset_seconds,
            "wait_standby_seconds": ep_v1.wait_standby_seconds,
            "mean_think_chars": round(ep_v1.mean_think_chars, 1),
        },
        "v1_sglang_vs_peft_drift": {"mean_abs": v1_mean_drift, "max_abs": v1_max_drift},
        "probe_kl_to_base_v1": probe_kl,
    }
    write_json(out_dir / "summary.json", summary, overwrite=True)
    return summary
