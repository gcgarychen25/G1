"""Sequential official-runtime evaluation with durable attempt records."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from g1.contracts import ContractError, append_jsonl, hash_config, hash_file, validate_record, write_json
from .metrics import EXECUTION_ERRORS, summarize_run
from .protocol import validate_execution


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_evaluation(*, tasks_path: str | Path, runtime: dict[str, Any], protocol: dict[str, Any],
                   output_root: str | Path, run_id: str, split: str = "dev", role: str = "development",
                   candidate_hash: str | None = None, code_revision: str | None = None,
                   task_runner: Callable | None = None) -> dict[str, Any]:
    """Run each registered attempt once, retrying only operational failures.

    Never overwrite a run directory; interrupted batches remain explicit partial
    evidence. Resume by scheduling a new run rather than silently repeating a
    scored attempt. Production task_runner is the W1 official environment bridge.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
        raise ContractError("run_id must be a safe single path component")
    tasks = validate_execution(protocol, tasks_path, runtime, split, role, candidate_hash)
    if split == "final" and not code_revision:
        raise ContractError("final evaluation requires a recorded code revision")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,255}", t["task_id"]) for t in tasks):
        raise ContractError("task IDs must be safe path components")
    repeats = protocol.get("repeat_count", 1)
    if type(repeats) is not int or repeats < 1 or protocol.get("max_retries", 1) != 1:
        raise ContractError("invalid repeat or retry limit")
    if task_runner is None:
        from g1.runtime import run_task
        task_runner = run_task
    destination = Path(output_root) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "runtime.json", runtime)
    write_json(destination / "protocol.json", protocol)
    write_json(destination / "schedule.json", {"split": split, "role": role,
               "task_ids": [t["task_id"] for t in tasks], "repeat_count": repeats,
               "candidate_hash": candidate_hash})
    run = {"schema_version": 1, "run_id": run_id, "kind": "evaluation", "status": "RUNNING",
           "code_revision": code_revision, "model_revision": runtime.get("model", {}).get("revision"),
           "checkpoint_uri": runtime.get("model", {}).get("checkpoint_path"),
           "checkpoint_hash": runtime.get("model", {}).get("checkpoint_hash"),
           "data_manifest_hash": hash_file(tasks_path), "protocol_hash": hash_config(protocol),
           "config_hash": hash_config(runtime), "seed": protocol.get("evaluation_seed", 20261025),
           "started_at": _now(), "ended_at": None, "artifact_uris": [],
           "evaluation_split": split, "model_role": role, "candidate_hash": candidate_hash}
    validate_record("run", run)
    write_json(destination / "run.started.json", run)
    attempts = []
    error = None
    try:
        for task in tasks:
            for repeat in range(repeats):
                seed = run["seed"] + repeat
                for retry in range(2):
                    attempt_id = f"{task['task_id']}.r{repeat}.try{retry}"
                    attempt = task_runner(task, runtime, destination / "traces" / attempt_id,
                                          run_id, attempt_id, seed)
                    if (attempt.get("run_id") != run_id or attempt.get("task_id") != task["task_id"]
                            or attempt.get("attempt_id") != attempt_id or attempt.get("seed") != seed):
                        raise ContractError("runtime attempt identity differs from requested schedule")
                    attempt = {**attempt, "repeat_index": repeat, "retry_index": retry}
                    append_jsonl(destination / "attempts.jsonl", attempt, kind="attempt")
                    attempts.append(attempt)
                    if attempt["status"] not in EXECUTION_ERRORS:
                        break
    except BaseException as exc:
        error = exc
        # Do not serialize arbitrary exception text: upstream messages can contain secrets.
        write_json(destination / "runner_error.json", {"error_type": type(exc).__name__})
    finally:
        summary = summarize_run([t["task_id"] for t in tasks], attempts, repeats)
        write_json(destination / "summary.json", summary)
        run["ended_at"] = _now()
        run["status"] = "PASS" if summary["complete"] and summary["valid_task_coverage"] == 1 else "PARTIAL"
        if error is not None:
            run["status"] = "PARTIAL"
        run["artifact_uris"] = [str(p.relative_to(destination)) for p in sorted(destination.iterdir()) if p.is_file()]
        validate_record("run", run)
        write_json(destination / "run.json", run)
    if error is not None:
        raise error
    return {"run": run, "summary": summary, "output_dir": str(destination)}
