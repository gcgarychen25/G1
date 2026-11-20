"""Task-macro paired evaluation with explicit missing outcomes and retries."""
from __future__ import annotations

import math
import random
from collections import Counter
from statistics import mean
from typing import Any, Iterable

from g1.contracts import ContractError, validate_record

EXECUTION_ERRORS = {"environment_error", "infrastructure_error"}


def index_attempts(records: Iterable[dict[str, Any]], task_ids: list[str],
                   repeat_count: int = 1) -> dict[tuple[str, int], dict[str, Any]]:
    """Resolve at most one retry per preregistered primary attempt.

    repeat_index/retry_index default to zero for schema-v1 single attempts.
    Retries must be explicit and preserve their failed primary record.
    """
    if isinstance(repeat_count, bool) or not isinstance(repeat_count, int) or repeat_count < 1:
        raise ContractError("repeat_count must be a positive integer")
    scheduled = set(task_ids)
    if len(scheduled) != len(task_ids) or not scheduled:
        raise ContractError("scheduled task IDs must be nonempty and unique")
    keys: dict[tuple[str, int, int], dict[str, Any]] = {}
    attempt_ids = set()
    run_ids = set()
    for row in records:
        validate_record("attempt", row)
        tid = row["task_id"]
        if tid not in scheduled:
            raise ContractError(f"unscheduled task: {tid}")
        repeat = row.get("repeat_index", 0)
        retry = row.get("retry_index", 0)
        if (type(repeat) is not int or not 0 <= repeat < repeat_count
                or type(retry) is not int or retry not in (0, 1)):
            raise ContractError("invalid repeat_index or retry_index")
        key = (tid, repeat, retry)
        attempt_id = (row["run_id"], row["attempt_id"])
        if key in keys or attempt_id in attempt_ids:
            raise ContractError("duplicate primary/retry key or attempt_id")
        keys[key] = row
        attempt_ids.add(attempt_id)
        run_ids.add(row["run_id"])
        if row["status"] == "completed" and type(row["success"]) is not bool:
            raise ContractError("completed attempts require a boolean success")
        if row["status"] == "model_failure" and row["success"] is not False:
            raise ContractError("model_failure must have success=false")
        if row["status"] in EXECUTION_ERRORS and row["success"] is not None:
            raise ContractError("execution errors must have success=null")
    if len(run_ids) > 1:
        raise ContractError("one comparison side cannot mix run_ids")
    resolved = {}
    for (tid, repeat, retry), row in keys.items():
        if retry == 1:
            primary = keys.get((tid, repeat, 0))
            if primary is None or primary["status"] not in EXECUTION_ERRORS:
                raise ContractError("retry requires an environment/infrastructure failure primary")
            if row["seed"] != primary["seed"]:
                raise ContractError("retry seed must match its primary")
        resolved[(tid, repeat)] = keys.get((tid, repeat, 1), keys.get((tid, repeat, 0)))
    return resolved


def summarize_run(task_ids: list[str], attempts: Iterable[dict[str, Any]],
                  repeat_count: int = 1) -> dict[str, Any]:
    rows = list(attempts)
    resolved = index_attempts(rows, task_ids, repeat_count)
    values = {}
    statuses: Counter[str] = Counter()
    for tid in task_ids:
        scores = []
        valid = True
        observed = 0
        for repeat in range(repeat_count):
            row = resolved.get((tid, repeat))
            status = row["status"] if row else "missing"
            statuses[status] += 1
            observed += row is not None
            if row is None or status in EXECUTION_ERRORS:
                valid = False
            scores.append(float(bool(row and row["success"])))
        values[tid] = {"rate": mean(scores), "valid": valid, "observed_repeats": observed}
    count = len(task_ids) * repeat_count
    return {"rate": mean(v["rate"] for v in values.values()),
            "scheduled_tasks": len(task_ids), "scheduled_primary_attempts": count,
            "recorded_attempts_including_retries": len(rows),
            "resolved_attempts": len(resolved), "observed_coverage": len(resolved) / count,
            "valid_task_coverage": sum(v["valid"] for v in values.values()) / len(task_ids),
            "all_attempts_recorded": len(resolved) == count,
            "complete": len(resolved) == count and all(v["valid"] for v in values.values()),
            "status_counts": dict(sorted(statuses.items())), "tasks": values}


def _percentile(values: list[float], probability: float) -> float:
    index = (len(values) - 1) * probability
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def compare_runs(task_ids: list[str], baseline_attempts: Iterable[dict[str, Any]],
                 candidate_attempts: Iterable[dict[str, Any]], repeat_count: int = 1,
                 bootstrap_seed: int = 20261025, resamples: int = 10000,
                 confidence: float = 0.95) -> dict[str, Any]:
    if type(resamples) is not int or resamples < 1 or not 0 < confidence < 1:
        raise ContractError("positive resamples and confidence in (0,1) are required")
    baseline = summarize_run(task_ids, baseline_attempts, repeat_count)
    candidate = summarize_run(task_ids, candidate_attempts, repeat_count)
    ordered = sorted(task_ids)
    differences = [candidate["tasks"][t]["rate"] - baseline["tasks"][t]["rate"] for t in ordered]
    rng = random.Random(bootstrap_seed)
    boot = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(resamples))
    tail = (1 - confidence) / 2
    valid = [t for t in ordered if baseline["tasks"][t]["valid"] and candidate["tasks"][t]["valid"]]
    sensitivity = None
    if valid:
        b = mean(baseline["tasks"][t]["rate"] for t in valid)
        c = mean(candidate["tasks"][t]["rate"] for t in valid)
        sensitivity = {"task_count": len(valid), "baseline_rate": b, "candidate_rate": c,
                       "difference_pp": 100 * (c - b)}
    return {"schema_version": 1, "metric": "all_scheduled_task_macro_completion",
            "baseline": baseline, "candidate": candidate,
            "difference_pp": 100 * mean(differences),
            "ratio": candidate["rate"] / baseline["rate"] if baseline["rate"] > 0 else None,
            "wins": sum(d > 0 for d in differences), "losses": sum(d < 0 for d in differences),
            "ties": sum(d == 0 for d in differences),
            "paired_bootstrap": {"confidence": confidence, "seed": bootstrap_seed,
                                 "resamples": resamples, "unit": "task",
                                 "interval_pp": [100 * _percentile(boot, tail),
                                                 100 * _percentile(boot, 1 - tail)]},
            "paired_valid_coverage": len(valid) / len(ordered),
            "paired_valid_sensitivity": sensitivity,
            "status": "COMPLETE" if baseline["complete"] and candidate["complete"] else "PARTIAL"}
