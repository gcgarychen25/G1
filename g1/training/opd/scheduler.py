"""2-GPU Wave-Sync (lag=0) streaming-teacher OPD scheduler and parallel multi-route evaluator."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

from g1.contracts import append_jsonl, write_json
from g1.runtime.rollouts.harbor_client import HarborPoolClient
from g1.runtime.rollouts.records import EpisodeRecord, TurnRecord
from g1.runtime.rollouts.runner import HarborRolloutRunner
from g1.runtime.serving import SGLangClient
from .learner import OPDLoRALearner
from .objective import TeacherTopKTargets
from .teacher import LocalHFTopKTeacher, TeacherScorer


def load_domain_tasks(splits_path: str | Path, domains: list[str], split: str) -> list[dict[str, str]]:
    """Load deterministic task list [{application, task_id}] from frozen osworld-opd-splits.json."""
    data = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    by_app = data["splits_by_application"]
    tasks: list[dict[str, str]] = []
    for app in domains:
        if app not in by_app:
            raise ValueError(f"Unknown domain {app!r} in splits manifest")
        for tid in by_app[app][split]:
            tasks.append({"application": app, "task_id": tid})
    return tasks


def build_epoch_schedule(tasks: list[dict[str, str]], epochs: int, seed: int) -> list[dict[str, Any]]:
    """Deterministically shuffle tasks per epoch with explicit epoch/seed provenance."""
    rng = random.Random(seed)
    schedule: list[dict[str, Any]] = []
    for ep_idx in range(1, epochs + 1):
        order = list(tasks)
        rng.shuffle(order)
        for pos, task in enumerate(order):
            schedule.append({
                "epoch": ep_idx,
                "position": pos,
                "application": task["application"],
                "task_id": task["task_id"],
                "seed": seed + ep_idx * 1000 + pos,
            })
    return schedule


def summarize_eval_episodes(episodes: list[EpisodeRecord]) -> dict[str, Any]:
    """Compute overall and per-domain avg@k, pass@k, infra coverage, and mean think chars."""
    by_route: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for ep in episodes:
        route_key = ep.lora_path or "base"
        by_route[route_key].append(ep)

    summary: dict[str, Any] = {}
    for route, eps in by_route.items():
        by_task: dict[tuple[str, str], list[EpisodeRecord]] = defaultdict(list)
        for ep in eps:
            by_task[(ep.application, ep.task_id)].append(ep)

        valid_eps = [ep for ep in eps if ep.status in {"completed", "loop_stopped", "model_failure"} and ep.reward is not None]
        infra_eps = [ep for ep in eps if ep.status in {"environment_error", "infrastructure_error"}]

        by_app: dict[str, dict[str, Any]] = {}
        apps = sorted({ep.application for ep in eps})
        for app in apps:
            app_tasks = {k: v for k, v in by_task.items() if k[0] == app}
            task_avgs = []
            task_passes = []
            for t_eps in app_tasks.values():
                scored = [float(e.reward) for e in t_eps if e.reward is not None and e.status in {"completed", "loop_stopped", "model_failure"}]
                if scored:
                    task_avgs.append(sum(scored) / len(scored))
                    task_passes.append(1.0 if any(r >= 1.0 for r in scored) else 0.0)
            by_app[app] = {
                "tasks": len(app_tasks),
                "scored_tasks": len(task_avgs),
                "avg_at_k": round(sum(task_avgs) / len(task_avgs), 4) if task_avgs else None,
                "pass_at_k": round(sum(task_passes) / len(task_passes), 4) if task_passes else None,
            }

        all_avgs = []
        all_passes = []
        for t_eps in by_task.values():
            scored = [float(e.reward) for e in t_eps if e.reward is not None and e.status in {"completed", "loop_stopped", "model_failure"}]
            if scored:
                all_avgs.append(sum(scored) / len(scored))
                all_passes.append(1.0 if any(r >= 1.0 for r in scored) else 0.0)

        summary[route] = {
            "total_episodes": len(eps),
            "valid_episodes": len(valid_eps),
            "infra_errors": len(infra_eps),
            "infra_coverage": round(len(valid_eps) / max(len(eps), 1), 4),
            "avg_at_k": round(sum(all_avgs) / len(all_avgs), 4) if all_avgs else None,
            "pass_at_k": round(sum(all_passes) / len(all_passes), 4) if all_passes else None,
            "mean_think_chars": round(sum(e.mean_think_chars for e in valid_eps) / max(len(valid_eps), 1), 1),
            "by_application": by_app,
        }
    return summary


async def run_eval_matrix(
    config: dict[str, Any],
    output_dir: str | Path,
    *,
    rollout_runner: HarborRolloutRunner | None = None,
) -> dict[str, Any]:
    """Run parallel multi-route / multi-seed OSWorld evaluation against GCP Harbor pool."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if rollout_runner is None:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(config["processor_path"], local_files_only=True, trust_remote_code=False)
        pool_client = HarborPoolClient(
            pool_urls=config["pool_urls"],
            auth_token_env=config.get("pool_auth_token_env", "G1_POOL_AUTH_TOKEN"),
            ca_cert_path=config.get("pool_ca_cert"),
        )
        eval_server = dict(config["server"])
        eval_server.update(config.get("eval_sampling", {}))
        rollout_runner = HarborRolloutRunner(
            pool_client=pool_client,
            processor=processor,
            cua_lite_path=config["cua_lite_path"],
            server_base_config=eval_server,
            agent_config=config["agent"],
            env_config=config["environment"],
        )

    tasks = load_domain_tasks(config["splits_path"], config["domains"], config.get("split", "dev"))
    seeds: list[int] = list(config.get("eval_seeds", [101, 202]))
    routes: list[dict[str, Any]] = config.get("routes", [{"name": "base", "lora_path": None}])
    max_concurrency = int(config.get("max_concurrency", 8))
    sem = asyncio.Semaphore(max_concurrency)

    all_episodes: list[EpisodeRecord] = []

    async def _run_one(route_name: str, lora_path: str | None, task: dict[str, str], seed: int) -> EpisodeRecord:
        ep_dir = out_dir / "episodes" / route_name / f"{task['application']}__{task['task_id']}__s{seed}"
        async with sem:
            ep = await rollout_runner.run_episode(
                run_id=config["run_id"],
                application=task["application"],
                task_id=task["task_id"],
                split=config.get("split", "dev"),
                seed=seed,
                policy_version=0,
                lora_path=lora_path,
                output_dir=ep_dir,
                sampling_overrides=config.get("eval_sampling"),
                return_logprob=False,
            )
            # Tag route label cleanly for summary aggregation.
            if lora_path is None:
                ep.lora_path = route_name
            append_jsonl(
                out_dir / "eval-events.jsonl",
                {
                    "route": route_name,
                    "application": ep.application,
                    "task_id": ep.task_id,
                    "seed": seed,
                    "status": ep.status,
                    "reward": ep.reward,
                    "turns": len(ep.turns),
                    "wall_seconds": ep.wall_seconds,
                    "reset_seconds": ep.reset_seconds,
                },
            )
            print(
                f"[Eval {route_name}] {ep.application}/{ep.task_id[:8]} s={seed} "
                f"status={ep.status} reward={ep.reward} turns={len(ep.turns)} wall={ep.wall_seconds}s",
                flush=True,
            )
            return ep

    coros = []
    for route in routes:
        r_name = route["name"]
        r_lora = route.get("lora_path")
        for task in tasks:
            for seed in seeds:
                coros.append(_run_one(r_name, r_lora, task, seed))

    for fut in asyncio.as_completed(coros):
        all_episodes.append(await fut)

    metrics = summarize_eval_episodes(all_episodes)
    result = {
        "run_id": config["run_id"],
        "split": config.get("split", "dev"),
        "domains": config["domains"],
        "num_tasks": len(tasks),
        "seeds": seeds,
        "wall_seconds": round(time.monotonic() - t0, 3),
        "metrics": metrics,
    }
    write_json(out_dir / "eval-summary.json", result, overwrite=True)
    return result


async def _call_maybe_async(fn, *args, **kwargs):
    res = fn(*args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


async def run_wave_sync(
    config: dict[str, Any],
    output_dir: str | Path,
    *,
    rollout_runner: HarborRolloutRunner | None = None,
    teacher: TeacherScorer | None = None,
    learner: OPDLoRALearner | None = None,
    sglang_admin: Any | None = None,
    before_rollouts: Callable[[], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Execute 2-GPU Wave-Sync (lag=0) OPD with streaming 9B scoring, resume, dev checks, and guardrails."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    train_tasks = load_domain_tasks(config["splits_path"], config["domains"], "train")
    record_timing = config.get("record_phase_timing", False)
    clock_offset = time.time() - time.monotonic()
    sealed_at: dict[str, float] = {}

    def record_phase(phase: str, started: float, *, ended: float | None = None, **details: Any) -> None:
        if record_timing:
            end = time.monotonic() if ended is None else ended
            append_jsonl(out_dir / "phase-timings.jsonl", {
                "phase": phase,
                "started_monotonic": started,
                "ended_monotonic": end,
                "started_utc": started + clock_offset,
                "ended_utc": end + clock_offset,
                **details,
            })

    epochs = int(config.get("epochs", 1))
    batch_size = int(config.get("batch_size", 8))
    max_concurrency = int(config.get("max_concurrency", 8))
    max_updates = config.get("max_updates")
    max_resample_attempts = int(config.get("max_resample_attempts", 1))
    drift_halt_threshold = float(config.get("drift_halt_threshold", 0.15))
    weight_sync_mode = config.get("weight_sync_mode", "update_weights_from_disk")
    seed = int(config.get("seed", 42))

    schedule = build_epoch_schedule(train_tasks, epochs=epochs, seed=seed)
    total_waves_planned = max(1, len(schedule) // batch_size)

    processor = None
    if rollout_runner is None or teacher is None or learner is None:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(config["student_model_path"], local_files_only=True, trust_remote_code=False)

    if rollout_runner is None:
        pool_client = HarborPoolClient(
            pool_urls=config["pool_urls"],
            auth_token_env=config.get("pool_auth_token_env", "G1_POOL_AUTH_TOKEN"),
            ca_cert_path=config.get("pool_ca_cert"),
        )
        srv = dict(config["server"])
        srv.update(config.get("train_sampling", {}))
        rollout_runner = HarborRolloutRunner(
            pool_client=pool_client,
            processor=processor,
            cua_lite_path=config["cua_lite_path"],
            server_base_config=srv,
            agent_config=config["agent"],
            env_config=config["environment"],
        )

    if learner is None:
        learner = OPDLoRALearner(
            model_path=config["student_model_path"],
            processor=processor,
            target_modules=config["lora"]["target_modules"],
            output_dir=out_dir,
            device=config.get("learner_device", "cuda:0"),
            lora_r=config["lora"].get("r", 16),
            lora_alpha=config["lora"].get("alpha", 32),
            lora_dropout=config["lora"].get("dropout", 0.0),
            lr=config["optimizer"].get("lr", 1.5e-5),
            betas=tuple(config["optimizer"].get("betas", [0.9, 0.95])),
            weight_decay=config["optimizer"].get("weight_decay", 0.01),
            grad_clip=config["optimizer"].get("grad_clip", 1.0),
            total_updates=total_waves_planned,
            loss_name=config.get("distill_loss", "jsd_0.5"),
            attn_implementation=config.get("attn_implementation", "sdpa"),
            seed=seed,
        )

    if teacher is None:
        teacher = LocalHFTopKTeacher(
            model_path=config["teacher_model_path"],
            processor=processor,
            device=config.get("teacher_device", config.get("learner_device", "cuda:0")),
            k=int(config.get("topk", 64)),
            tau=float(config.get("tau", 1.0)),
            attn_implementation=config.get("attn_implementation", "sdpa"),
        )

    if sglang_admin is None:
        sglang_admin = SGLangClient(config["server"], out_dir / "sglang-admin", seed=seed)

    # Restore checkpoint if resuming!
    cursor = 0
    base_think_chars: float | None = None
    best_dev_score = -1.0
    best_dev_version = 0
    consecutive_dev_drops = 0
    prev_dev_score: float | None = None
    probe_turns: list[tuple[TurnRecord, str]] = []
    history_updates: list[dict[str, Any]] = []
    dev_history: list[dict[str, Any]] = []
    resumed_from = config.get("resume_checkpoint")
    if resumed_from:
        extra = learner.load_checkpoint(resumed_from)
        cursor = int(extra.get("cursor", 0))
        base_think_chars = extra.get("base_think_chars")
        best_dev_score = float(extra.get("best_dev_score", -1.0))
        best_dev_version = int(extra.get("best_dev_version", 0))
        prev_dev_score = extra.get("prev_dev_score")
        consecutive_dev_drops = int(extra.get("consecutive_dev_drops", 0))
        print(f"[WaveSync] Resumed from {resumed_from}: policy_version={learner.policy_version}, cursor={cursor}", flush=True)

    # Ensure current policy version weights are published & active on SGLang.
    cur_adapter_dir = learner.publish_adapter(learner.policy_version)
    shm_root = (Path("/dev/shm") if Path("/dev/shm").is_dir() else out_dir) / f"g1-opd-sync-{os.getpid()}"
    prev_shm_dir: Path | None = None

    async def _sync_policy_to_sglang(version: int, adapter_dir: Path) -> tuple[str | None, float]:
        nonlocal prev_shm_dir
        t_sync0 = time.monotonic()
        if weight_sync_mode == "lora_adapter":
            lname = f"opd_v{version}"
            await _call_maybe_async(sglang_admin.load_lora_adapter, lname, str(adapter_dir))
            if version >= 2:
                try:
                    await _call_maybe_async(sglang_admin.unload_lora_adapter, f"opd_v{version - 2}")
                except Exception:
                    pass
            return lname, round(time.monotonic() - t_sync0, 3)

        # update_weights_from_disk mode: sync merged-delta shard for v>0 (v0 is already loaded as base).
        if version > 0:
            shard_dir = shm_root / f"v{version}"
            export_started = time.monotonic()
            await asyncio.to_thread(learner.export_merged_delta_shard, shard_dir)
            record_phase("weight_export", export_started, wave=version)
            reload_started = time.monotonic()
            upd = await _call_maybe_async(
                sglang_admin.update_weights_from_disk,
                str(shard_dir),
                flush_cache=True,
                weight_version=f"v{version}",
            )
            record_phase("weight_reload", reload_started, wave=version,
                         requested_version=version,
                         acknowledged=isinstance(upd, dict) and upd.get("success") is True)
            if isinstance(upd, dict) and upd.get("success") is False:
                raise RuntimeError(f"SGLang update_weights_from_disk failed: {upd}")
            if prev_shm_dir is not None and prev_shm_dir.exists() and prev_shm_dir != shard_dir:
                shutil.rmtree(prev_shm_dir, ignore_errors=True)
            prev_shm_dir = shard_dir
        return None, round(time.monotonic() - t_sync0, 3)

    active_lora_path, init_sync_s = await _sync_policy_to_sglang(learner.policy_version, cur_adapter_dir)
    record_phase("trainer_startup", t_all)
    if learner.policy_version > 0:
        print(f"[WaveSync] Synced resumed policy v{learner.policy_version} to SGLang in {init_sync_s}s", flush=True)

    sem = asyncio.Semaphore(max_concurrency)
    teacher_lock = asyncio.Lock()
    halted_reason: str | None = None
    updates_this_invocation = 0

    async def _rollout_with_resample(item: dict[str, Any], wave_idx: int, slot_idx: int, version: int, lora_name: str | None) -> EpisodeRecord:
        last_ep: EpisodeRecord | None = None
        for attempt in range(max_resample_attempts + 1):
            ep_dir = out_dir / "episodes" / f"wave-{wave_idx:03d}" / f"slot-{slot_idx:02d}-try{attempt}"
            attempt_ready = time.monotonic()
            details = {
                "wave": wave_idx, "slot": slot_idx, "attempt": attempt,
                "task_id": item["task_id"], "seed": item["seed"] + attempt * 100000,
                "policy_version": version,
            }
            async with sem:
                admitted = time.monotonic()
                ep = await rollout_runner.run_episode(
                    run_id=config["run_id"],
                    application=item["application"],
                    task_id=item["task_id"],
                    split="train",
                    seed=details["seed"],
                    policy_version=version,
                    lora_path=lora_name,
                    output_dir=ep_dir,
                    return_logprob=True,
                )
                sealed = time.monotonic()
                if record_timing:
                    sealed_at[ep.episode_id] = sealed
                record_phase("desktop_slot_wait", attempt_ready, ended=admitted, **details)
                record_phase("rollout", admitted, ended=sealed, episode_id=ep.episode_id,
                             status=ep.status, reward=ep.reward, tokens=ep.total_output_tokens,
                             reset_seconds=ep.reset_seconds, standby_seconds=ep.wait_standby_seconds,
                             verify_seconds=ep.verify_seconds, **details)
            last_ep = ep
            if ep.status not in {"environment_error", "infrastructure_error"} and ep.trainable_turns:
                return ep
            append_jsonl(
                out_dir / "events.jsonl",
                {"event": "resample_retry", "wave": wave_idx, "task_id": item["task_id"], "attempt": attempt, "status": ep.status, "error": ep.error_detail},
            )
        assert last_ep is not None
        return last_ep

    try:
        if before_rollouts is not None:
            ready_started = time.monotonic()
            await before_rollouts()
            record_phase("pool_ready_wait", ready_started)
        while cursor + batch_size <= len(schedule):
            if max_updates is not None and updates_this_invocation >= int(max_updates):
                break
            wave_items = schedule[cursor : cursor + batch_size]
            wave_idx = learner.policy_version + 1
            version = learner.policy_version
            wave_label = f"opd_v{version}"
            t_wave0 = time.monotonic()
            sealed_at.clear()

            print(f"[Wave {wave_idx}] Launching {batch_size} concurrent rollouts with {wave_label} ({weight_sync_mode})...", flush=True)
            rollout_tasks = [
                asyncio.create_task(_rollout_with_resample(item, wave_idx, idx, version, active_lora_path))
                for idx, item in enumerate(wave_items)
            ]

            # Streaming 9B teacher scoring as each episode finishes on GCP!
            batch_eps: list[EpisodeRecord] = []
            batch_targets: list[list[TeacherTopKTargets]] = []
            score_times: list[float] = []
            infra_failures = 0
            invalid_actions = 0

            for fut in asyncio.as_completed(rollout_tasks):
                ep = await fut
                if ep.status in {"environment_error", "infrastructure_error"} or not ep.trainable_turns:
                    infra_failures += 1
                    append_jsonl(out_dir / "events.jsonl", {"event": "episode_dropped", "wave": wave_idx, "episode_id": ep.episode_id, "status": ep.status})
                    continue
                if ep.status == "model_failure":
                    invalid_actions += 1

                async with teacher_lock:
                    score_started = time.monotonic()
                    if record_timing:
                        record_phase("teacher_wait", sealed_at[ep.episode_id], ended=score_started,
                                     wave=wave_idx, episode_id=ep.episode_id, tokens=ep.total_output_tokens)
                    tgts, sc_stats = await asyncio.to_thread(teacher.score_episode, ep)
                    record_phase("teacher_score", score_started, wave=wave_idx, episode_id=ep.episode_id,
                                 tokens=sc_stats.get("scored_tokens"), input_tokens=sc_stats.get("input_tokens"),
                                 score_seconds=sc_stats["wall_seconds"], reload_seconds=sc_stats.get("reload_seconds"))
                score_times.append(sc_stats["wall_seconds"])
                batch_eps.append(ep)
                batch_targets.append(tgts)

                if len(probe_turns) < 5:
                    probe_turns.append((ep.trainable_turns[0], ep.episode_dir))

                append_jsonl(
                    out_dir / "events.jsonl",
                    {
                        "event": "episode_scored",
                        "wave": wave_idx,
                        "episode_id": ep.episode_id,
                        "task_id": ep.task_id,
                        "status": ep.status,
                        "reward": ep.reward,
                        "turns": len(ep.turns),
                        "tokens": ep.total_output_tokens,
                        "think_chars": round(ep.mean_think_chars, 1),
                        "reset_s": ep.reset_seconds,
                        "score_s": sc_stats["wall_seconds"],
                    },
                )
                print(
                    f"  [Wave {wave_idx} ep {len(batch_eps)}/{batch_size}] {ep.application}/{ep.task_id[:8]} "
                    f"status={ep.status} reward={ep.reward} turns={len(ep.turns)} tok={ep.total_output_tokens} "
                    f"score={sc_stats['wall_seconds']}s",
                    flush=True,
                )

            if not batch_eps:
                halted_reason = f"Wave {wave_idx} produced zero usable episodes (infra_failures={infra_failures})"
                break

            # Offload teacher if sharing one GPU with learner (2-GPU mode keeps both resident on GPU 1 if headroom permits).
            if config.get("offload_teacher_during_backward", False) and hasattr(teacher, "offload_to_cpu"):
                offload_started = time.monotonic()
                teacher.offload_to_cpu()
                record_phase("teacher_offload", offload_started, wave=wave_idx)

            learner_started = time.monotonic()
            update_stats = await asyncio.to_thread(learner.update_on_batch, batch_eps, batch_targets)
            record_phase("learner_update", learner_started, wave=wave_idx,
                         forward_backward_seconds=update_stats.get("forward_backward_seconds"),
                         optimizer_and_digest_seconds=update_stats.get("optimizer_and_digest_seconds"))
            cursor += batch_size
            updates_this_invocation += 1

            # Compute collapse & drift guardrails.
            wave_think = sum(e.mean_think_chars for e in batch_eps) / len(batch_eps)
            if base_think_chars is None:
                base_think_chars = wave_think
            think_ratio = (wave_think / base_think_chars) if (base_think_chars and base_think_chars > 0) else 1.0
            total_turns_in_wave = sum(len(e.turns) for e in batch_eps)
            invalid_turn_rate = invalid_actions / max(total_turns_in_wave, 1)
            invalid_episode_rate = invalid_actions / max(len(batch_eps), 1)
            probe_started = time.monotonic()
            probe_kl = await asyncio.to_thread(learner.compute_probe_kl_to_base, probe_turns) if probe_turns else 0.0
            record_phase("learner_probe", probe_started, wave=wave_idx)

            # Atomic publish + resumable checkpoint save + live SGLang sync.
            new_version = learner.policy_version
            checkpoint_started = time.monotonic()
            ckpt_path = learner.save_checkpoint({
                "cursor": cursor,
                "base_think_chars": base_think_chars,
                "best_dev_score": best_dev_score,
                "best_dev_version": best_dev_version,
                "prev_dev_score": prev_dev_score,
                "consecutive_dev_drops": consecutive_dev_drops,
            })
            record_phase("checkpoint_save", checkpoint_started, wave=wave_idx)
            new_adapter_dir = learner.adapters_dir / f"v{new_version}"
            new_lora_name = f"opd_v{new_version}"
            active_lora_path, sync_seconds = await _sync_policy_to_sglang(new_version, new_adapter_dir)
            record_phase("wave", t_wave0, wave=wave_idx, policy_version=version, published_version=new_version,
                         episode_ids=[ep.episode_id for ep in batch_eps],
                         episodes_in_batch=update_stats["episodes_in_batch"],
                         tokens_in_batch=update_stats.get("tokens_in_batch"))

            wave_wall = round(time.monotonic() - t_wave0, 3)
            rec = {
                **update_stats,
                "wave": wave_idx,
                "cursor": cursor,
                "infra_failures": infra_failures,
                "invalid_action_rate": round(invalid_turn_rate, 4),
                "model_failure_episode_rate": round(invalid_episode_rate, 4),
                "mean_think_chars": round(wave_think, 1),
                "think_ratio_vs_wave1": round(think_ratio, 3),
                "probe_kl_to_base": probe_kl,
                "sglang_sync_seconds": sync_seconds,
                "wave_wall_seconds": wave_wall,
                "checkpoint": str(ckpt_path),
            }
            history_updates.append(rec)
            append_jsonl(out_dir / "events.jsonl", {"event": "optimizer_update", **rec})
            print(
                f"[Wave {wave_idx} DONE] v{new_version} jsd={rec['batch_jsd']} grad={rec['grad_norm']} "
                f"drift_mean={rec['mean_logprob_drift']} drift_max={rec['max_logprob_drift']} "
                f"think_ratio={rec['think_ratio_vs_wave1']} kl_base={probe_kl} "
                f"sync={sync_seconds}s wall={wave_wall}s",
                flush=True,
            )

            # Drift hard halt guardrail (checks mean_logprob_drift against threshold above bf16 floor).
            if rec["mean_logprob_drift"] is not None and rec["mean_logprob_drift"] > drift_halt_threshold:
                halted_reason = f"Live mean logprob drift {rec['mean_logprob_drift']} exceeded threshold {drift_halt_threshold}"
                break

            # Collapse early-stop warning / trigger.
            if config.get("enable_collapse_early_stop", True):
                if think_ratio < 0.60:
                    halted_reason = f"CoT collapse detected: think_ratio={think_ratio:.3f} < 0.60"
                    break
                if invalid_turn_rate > 0.10 and total_turns_in_wave >= 8:
                    halted_reason = f"Invalid-action spike detected: turn_rate={invalid_turn_rate:.3f} > 0.10"
                    break

            # Per-epoch dev evaluation if enabled and epoch boundary reached.
            epoch_end = (cursor % len(train_tasks) == 0) if train_tasks else False
            if config.get("eval_every_epoch", False) and epoch_end:
                dev_cfg = {
                    **config,
                    "split": "dev",
                    "routes": [{"name": new_lora_name, "lora_path": active_lora_path}],
                }
                dev_res = await run_eval_matrix(dev_cfg, out_dir / "dev-evals" / f"v{new_version}", rollout_runner=rollout_runner)
                dev_score = dev_res["metrics"][new_lora_name]["avg_at_k"]
                dev_entry = {"policy_version": new_version, "avg_at_k": dev_score, "metrics": dev_res["metrics"][new_lora_name]}
                dev_history.append(dev_entry)
                if dev_score is not None:
                    if dev_score > best_dev_score:
                        best_dev_score = dev_score
                        best_dev_version = new_version
                        write_json(out_dir / "best_dev_checkpoint.json", {"policy_version": new_version, "avg_at_k": dev_score, "adapter_dir": str(new_adapter_dir)}, overwrite=True)
                    if prev_dev_score is not None and dev_score < prev_dev_score:
                        consecutive_dev_drops += 1
                    else:
                        consecutive_dev_drops = 0
                    prev_dev_score = dev_score
                    if consecutive_dev_drops >= 2:
                        halted_reason = f"Dev avg@k dropped across 2 consecutive epochs (latest={dev_score})"
                        break
    finally:
        if shm_root.exists():
            shutil.rmtree(shm_root, ignore_errors=True)

    total_wall = round(time.monotonic() - t_all, 3)
    incorporated = sum(u["episodes_in_batch"] for u in history_updates)
    summary = {
        "run_id": config["run_id"],
        "passed": halted_reason is None and len(history_updates) > 0,
        "halted_reason": halted_reason,
        "resumed_from": resumed_from,
        "final_policy_version": learner.policy_version,
        "final_cursor": cursor,
        "updates_completed": len(history_updates),
        "episodes_incorporated": incorporated,
        "episodes_per_wall_hour": round(incorporated / max(total_wall / 3600.0, 1e-6), 2),
        "wall_seconds": total_wall,
        "best_dev_version": best_dev_version,
        "best_dev_score": best_dev_score if best_dev_score >= 0 else None,
        "updates": history_updates,
        "dev_history": dev_history,
    }
    write_json(out_dir / "summary.json", summary, overwrite=True)
    return summary
