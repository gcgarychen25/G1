"""Preregistration and measured-cost gates for held-out evaluation."""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from g1.contracts import ContractError, hash_config, hash_file, load_config, read_jsonl
from .splits import eligible_tasks, select_stratified_tasks


def inference_hash(runtime: dict[str, Any]) -> str:
    """Hold runtime/agent/serving settings fixed while changing checkpoint."""
    return hash_config({key: value for key, value in runtime.items() if key != "model"})


def estimate_evaluation_cost(profile: dict[str, Any], task_count: int,
                             repeat_count: int = 1, models: int = 2,
                             max_retries: int = 1, budget_usd: float = 100) -> dict[str, Any]:
    """Conservative serialized job estimate, including the entire retry allowance.

    The timing profile must come from real non-final tasks. GPU and VM rates
    are supplied, not looked up or guessed here. No spot-discount assumption.
    """
    required = ("seconds_per_task", "gpu_usd_per_hour", "vm_usd_per_hour",
                "storage_total_usd", "setup_seconds")
    if (not profile.get("measured") or not profile.get("run_ids")
            or type(profile.get("sample_count")) is not int or profile["sample_count"] < 1
            or any(profile.get(k) is None for k in required)):
        return {"status": "BLOCKED", "reason": "measured timing and complete price inputs required",
                "task_count": task_count, "estimated_usd": None, "fits_budget": None}
    for name in required:
        value = profile[name]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ContractError(f"invalid profile value: {name}")
    if profile["seconds_per_task"] <= 0:
        raise ContractError("seconds_per_task must be positive")
    for name, value in (("task_count", task_count), ("repeat_count", repeat_count), ("models", models)):
        if type(value) is not int or value < 1:
            raise ContractError(f"{name} must be a positive integer")
    if type(max_retries) is not int or max_retries != 1:
        raise ContractError("schema-v1 protocol fixes max_retries at one")
    if type(budget_usd) not in (int, float) or not math.isfinite(budget_usd) or budget_usd <= 0:
        raise ContractError("budget_usd must be positive and finite")
    attempts = task_count * repeat_count * models * (1 + max_retries)
    seconds = attempts * profile["seconds_per_task"] + models * profile["setup_seconds"]
    total = seconds / 3600 * (profile["gpu_usd_per_hour"] + profile["vm_usd_per_hour"]) + profile["storage_total_usd"]
    return {"status": "ESTIMATED", "task_count": task_count, "repeat_count": repeat_count,
            "models": models, "maximum_attempts": attempts, "estimated_seconds": seconds,
            "estimated_usd": total, "budget_usd": budget_usd, "fits_budget": total <= budget_usd,
            "profile_hash": hash_config(profile), "profile_run_ids": profile["run_ids"],
            "limitations": "Extrapolation from measured development timing; not a provider spending limit."}


def choose_scope(profile: dict[str, Any], full_count: int, repeat_count: int = 1,
                 budget_usd: float = 100) -> dict[str, Any]:
    full = estimate_evaluation_cost(profile, full_count, repeat_count, budget_usd=budget_usd)
    subset = estimate_evaluation_cost(profile, 50, repeat_count, budget_usd=budget_usd)
    scope = "full" if full["fits_budget"] else "subset50" if subset["fits_budget"] else None
    return {"status": "READY" if scope else "BLOCKED", "selected_scope": scope,
            "full": full, "subset50": subset}


def freeze_protocol(draft: dict[str, Any], tasks_path: str | Path,
                    runtime: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    if draft.get("status") != "DRAFT":
        raise ContractError("only a DRAFT protocol can be frozen")
    if draft.get("max_retries") != 1 or draft.get("repeat_count") != 1:
        raise ContractError("initial protocol requires one repeat and one operational retry")
    if draft.get("benchmark_revision") != runtime.get("upstream", {}).get("osworld_revision"):
        raise ContractError("protocol and runtime official benchmark revisions differ")
    rows = read_jsonl(tasks_path, "task")
    final = eligible_tasks(rows, "final")
    full_count = draft.get("full_task_count")
    if type(full_count) is not int or full_count < 50:
        raise ContractError("full_task_count must match pinned official inventory (>=50)")
    # Missing/unknown-lineage tasks cannot silently become a smaller benchmark.
    final_inventory = [r for r in rows if r["split"] == "final"]
    if len(final_inventory) != full_count:
        raise ContractError("final inventory count differs from official full_task_count")
    if any(r.get("family_id") is None or r.get("parent_ids") is None for r in final_inventory):
        raise ContractError("resolve final task lineage before protocol freeze")
    if any(r.get("task_hash") is None or r.get("source_revision") != draft["benchmark_revision"] for r in final_inventory):
        raise ContractError("all final tasks require pinned source and exact task hash")
    for row in final_inventory:
        if row.get("exclusion_reason") and (row.get("exclusion_category") != "setup_failure"
                                             or not row.get("exclusion_evidence_uri")):
            raise ContractError("operational exclusions require documented setup_failure evidence")
    feasibility = choose_scope(profile, len(final), draft["repeat_count"], draft["evaluation_budget_usd"])
    if feasibility["status"] != "READY":
        raise ContractError("neither full nor 50-task evaluation has a funded measured cost case")
    scope = feasibility["selected_scope"]
    selected = final if scope == "full" else select_stratified_tasks(rows, 50, draft["selection_seed"])
    if len(selected) < 50:
        raise ContractError("cannot freeze fewer than 50 final tasks")
    return {**draft, "status": "FROZEN", "scope": scope,
            "frozen_at": datetime.now(timezone.utc).isoformat(),
            "task_manifest_hash": hash_file(tasks_path), "inference_config_hash": inference_hash(runtime),
            "final_task_ids": [r["task_id"] for r in selected],
            "operational_exclusions": [{"task_id": r["task_id"], "reason": r["exclusion_reason"]}
                                       for r in final_inventory if r.get("exclusion_reason")],
            "cost_case": feasibility}


def validate_execution(protocol: dict[str, Any], tasks_path: str | Path,
                       runtime: dict[str, Any], split: str, role: str,
                       candidate_hash: str | None = None) -> list[dict[str, Any]]:
    rows = read_jsonl(tasks_path, "task")
    eligible = eligible_tasks(rows, split)
    if split == "final":
        if protocol.get("status") != "FROZEN":
            raise ContractError("final evaluation requires a frozen protocol")
        if protocol.get("task_manifest_hash") != hash_file(tasks_path):
            raise ContractError("task manifest changed after protocol freeze")
        if protocol.get("inference_config_hash") != inference_hash(runtime):
            raise ContractError("inference settings changed after protocol freeze")
        if role not in {"baseline", "candidate"}:
            raise ContractError("final role must be baseline or candidate")
        if not isinstance(candidate_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", candidate_hash):
            raise ContractError("freeze release candidate before either final model runs")
        if role == "baseline" and (runtime.get("model", {}).get("id") != protocol.get("baseline_model_id")
                                   or runtime.get("model", {}).get("revision") != protocol.get("baseline_model_revision")):
            raise ContractError("baseline must use the preregistered unmodified base model revision")
        if role == "candidate" and runtime.get("model", {}).get("checkpoint_hash") != candidate_hash:
            raise ContractError("candidate checkpoint hash differs from frozen release candidate")
        if role == "candidate":
            checkpoint = runtime.get("model", {}).get("checkpoint_path")
            if checkpoint:
                origin = Path(checkpoint) / "g1-training-origin.json"
                if origin.is_file() and load_config(origin).get("eligible_for_candidate") is not True:
                    raise ContractError("G0 compatibility adapters are ineligible for final evaluation")
        ids = protocol.get("final_task_ids", [])
        if len(ids) != len(set(ids)) or not ids:
            raise ContractError("invalid frozen task schedule")
        by_id = {row["task_id"]: row for row in eligible}
        if any(tid not in by_id for tid in ids):
            raise ContractError("frozen task schedule contains unavailable/excluded tasks")
        return [by_id[tid] for tid in ids]
    if split != "dev":
        raise ContractError("evaluation runs require dev or final split")
    if not eligible:
        raise ContractError("no eligible development tasks")
    return eligible
