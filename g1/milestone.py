"""Evidence checks for G0; missing, mock or inconsistent artifacts fail closed.

This validates the recorded evidence and its integrity. It is not an attestation
service: a person who forges all artifacts can forge their contents. Unit test
fixtures must never be submitted as actual project evidence.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from g1.contracts import (BudgetLedger, ContractError, hash_config, hash_file,
                         load_config, parse_json, read_jsonl, validate_record)
from g1.evaluation import choose_scope, eligible_tasks, select_stratified_tasks
from g1.evaluation.protocol import inference_hash


def _require(condition, reason):
    if not condition:
        raise ContractError(reason)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


class _Evidence:
    def __init__(self):
        self.hashes: dict[str, str] = {}

    def record(self, path: Path) -> None:
        self.hashes[str(path)] = hash_file(path)

    def json(self, path: Path) -> dict:
        value = parse_json(path.read_text(encoding="utf-8"))
        _require(isinstance(value, dict), "evidence must be a JSON object")
        self.record(path)
        return value

    def lines(self, path: Path, kind=None) -> list[dict]:
        rows = read_jsonl(path, kind)
        self.record(path)
        return rows


def _real_run(evidence: _Evidence, path: Path, kind: str) -> dict:
    run = evidence.json(path / "run.json")
    validate_record("run", run)
    _require(run["kind"] == kind and run["status"] == "PASS", f"{kind} run must have PASS execution status")
    _require(run.get("execution_mode") == "real", f"{kind} run is not recorded real execution")
    _require(run["started_at"] and run["ended_at"], "run needs start and end timestamps")
    _require(datetime.fromisoformat(run["ended_at"].replace("Z", "+00:00")) >=
             datetime.fromisoformat(run["started_at"].replace("Z", "+00:00")), "run timestamps are reversed")
    _require(isinstance(run["code_revision"], str) and re.fullmatch(r"[0-9a-f]{40}", run["code_revision"]),
             "real run needs an immutable project code revision")
    return run


def _local_reference(reference: str, run_dir: Path) -> Path:
    """Resolve retained run paths while allowing an artifact directory to move."""
    _require(isinstance(reference, str) and bool(reference) and "://" not in reference,
             "G0 checker needs locally materialized evidence files")
    path = Path(reference)
    if path.exists():
        return path
    candidate = run_dir / path
    if candidate.exists():
        return candidate
    parts = path.parts
    if run_dir.name in parts:
        candidate = run_dir.joinpath(*parts[parts.index(run_dir.name) + 1:])
        if candidate.exists():
            return candidate
    raise ContractError("referenced local evidence is missing")


def _smoke(evidence: _Evidence, path: Path) -> dict:
    run = _real_run(evidence, path, "smoke")
    config = evidence.json(path / "config.json")
    _require(run["config_hash"] == hash_config(config), "smoke config hash mismatch")
    attempts = evidence.lines(path / "attempts.jsonl", "attempt")
    _require(bool(attempts), "smoke has no attempt records")
    measured = []
    for attempt in attempts:
        _require(attempt["run_id"] == run["run_id"], "smoke attempt belongs to another run")
        if attempt["status"] != "completed":
            continue
        _require(attempt.get("execution_mode") == "real", "smoke attempt is not recorded real execution")
        _require(_positive(attempt["wall_seconds"]) and type(attempt["steps"]) is int and attempt["steps"] >= 1,
                 "smoke needs measured duration and at least one action step")
        trace = _local_reference(attempt["trace_uri"], path)
        directory = trace if trace.is_dir() else trace.parent
        local_attempt = evidence.json(directory / "attempt.json")
        _require(local_attempt == attempt, "attempt record differs from native trace attempt")
        task = evidence.json(directory / "task.json")
        validate_record("task", task)
        _require(task["task_id"] == attempt["task_id"] and task["split"] != "final"
                 and task["exclusion_reason"] is None, "G0 smoke must use an eligible non-final task")
        if task["source"] == "g1://development":
            _require(task["source_revision"] == task["task_hash"] and task["family_id"] is not None
                     and task["parent_ids"] is not None and task.get("lineage_review_evidence"),
                     "independent smoke task lacks content version or reviewed lineage")
        else:
            _require(task["source_revision"] == config["upstream"]["osworld_revision"],
                     "smoke task revision differs from official evaluator")
        preflight = evidence.json(directory / "preflight.json")
        _require(preflight["status"] == "PASS" and preflight["config_hash"] == run["config_hash"],
                 "smoke preflight/config identity failed")
        _require(preflight["checkpoint"]["weights_verified"] is True
                 and preflight["checkpoint"]["checkpoint_hash"] == run["checkpoint_hash"],
                 "smoke checkpoint bytes were not verified")
        reset = evidence.json(directory / "reset.json")
        _require(reset["status"] == "completed", "smoke environment reset did not complete")
        screenshot = directory / reset["screenshot"]
        _require(screenshot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "smoke screenshot is not retained PNG data")
        evidence.record(screenshot)
        requests = sorted((directory / "requests").glob("*/request.json"))
        _require(bool(requests), "smoke model request missing")
        for request_path in requests:
            request = evidence.json(request_path)
            response = evidence.json(request_path.parent / "response.json")
            _require(isinstance(request.get("text"), str) and bool(request.get("image_files")),
                     "smoke request needs image-plus-text input")
            _require(isinstance(response.get("text"), str) and isinstance(response.get("meta_info"), dict),
                     "smoke model response envelope missing")
            for image in request["image_files"]:
                image_path = request_path.parent / image
                _require(image_path.is_file(), "request image missing")
                evidence.record(image_path)
        _require(bool(evidence.lines(directory / "actions.jsonl")), "smoke parsed action record missing")
        evaluation = evidence.json(directory / "evaluation.json")
        _require(evaluation.get("evaluator") == "official DesktopEnv.evaluate"
                 and type(evaluation.get("reward")) in (int, float)
                 and math.isfinite(evaluation["reward"]) and 0 <= evaluation["reward"] <= 1,
                 "official evaluator did not return a measured reward")
        _require(attempt["reward"] == evaluation["reward"], "attempt/evaluator reward mismatch")
        _require(evidence.json(directory / "teardown.json").get("status") == "completed",
                 "smoke VM teardown did not complete")
        _require(evidence.json(directory / "trajectory-status.json").get("status") == "completed",
                 "native CUA-Lite trajectory did not complete")
        _require((directory / "lite-sample.json").is_file(), "native LiteSample trace missing")
        evidence.record(directory / "lite-sample.json")
        measured.append(attempt)
    _require(bool(measured), "smoke lacks a completed real environment/model/evaluator loop")
    return {"run": run, "config": config, "attempts": measured}


def _training(evidence: _Evidence, path: Path, protocol: dict) -> dict:
    run = _real_run(evidence, path, "sft_compatibility")
    config = evidence.json(path / "config.json")
    _require(run["config_hash"] == hash_config(config), "training config hash mismatch")
    synthetic = run.get("synthetic_input") is True
    if synthetic:
        _require(run.get("input_kind") == "synthetic_compatibility"
                 and run.get("training_eligible") is False and run.get("eligible_for_candidate") is False
                 and config.get("mode") == "compatibility", "synthetic diagnostics cannot be S0 or release candidates")
        _require(run["protocol_hash"] in (None, hash_config(protocol)), "training used a different protocol")
        metadata = evidence.json(_local_reference(config["export_metadata_path"], path))
        _require(metadata.get("input_kind") == "synthetic_compatibility" and metadata.get("synthetic_input") is True
                 and metadata.get("accepted") is False and metadata.get("training_eligible") is False
                 and metadata.get("native_renderer") is True, "synthetic input lacks explicit native diagnostic provenance")
        export_path = _local_reference(config["export_path"], path)
        _require(metadata.get("export_hash") == hash_file(export_path), "synthetic export content hash mismatch")
        evidence.record(export_path)
    else:
        _require(run["protocol_hash"] == hash_config(protocol), "training used a different protocol")
    _require(run["model_revision"] == protocol["baseline_model_revision"], "training used a different base model revision")
    compatibility = evidence.json(path / "compatibility.json")
    _require(compatibility.get("execution_mode") == "real", "training compatibility is not recorded real execution")
    if synthetic:
        _require(compatibility.get("synthetic_input") is True
                 and compatibility.get("input_kind") == "synthetic_compatibility"
                 and compatibility.get("training_eligible") is False
                 and compatibility.get("eligible_for_candidate") is False,
                 "synthetic diagnostic labels missing from compatibility evidence")
    for name in ("finite_loss_observed", "nonzero_gradient_observed", "changed_adapter_weights", "adapter_reload_equal"):
        _require(compatibility.get(name) is True, "training missing evidence: " + name)
    for name in ("supervised_tokens", "visual_inputs", "optimizer_steps", "peak_gpu_memory_bytes", "wall_seconds"):
        _require(_positive(compatibility.get(name)), "training missing measurement: " + name)
    logs = evidence.lines(path / "training.jsonl", "training")
    _require(bool(logs), "real optimizer step logs missing")
    _require(any(row["step"] >= 1 and _positive(row["supervised_tokens"])
                 and type(row["loss"]) in (int, float) and math.isfinite(row["loss"]) for row in logs),
             "training logs lack a finite supervised optimizer step")
    checkpoint = _local_reference(run["checkpoint_uri"], path)
    _require(checkpoint.is_dir(), "training checkpoint must be a local directory")
    _require((checkpoint / "adapter_config.json").is_file()
             and any(checkpoint.glob("*.safetensors")), "reloadable adapter files missing")
    files = sorted(p for p in checkpoint.rglob("*") if p.is_file())
    digest = hash_config({p.relative_to(checkpoint).as_posix(): hash_file(p) for p in files})
    _require(digest == run["checkpoint_hash"], "trained checkpoint content hash mismatch")
    for file in files:
        evidence.record(file)
    return {"run": run, "config": config, "compatibility": compatibility}


def check_g0(*, smoke_run: str | Path | None = None, training_run: str | Path | None = None,
             protocol_path: str | Path = "configs/eval/protocol.draft.json",
             tasks_path: str | Path = "data/manifests/tasks.jsonl",
             profile_path: str | Path | None = None,
             profile_runs: list[str | Path] | None = None,
             ledger_path: str | Path = "budget/ledger.jsonl",
             budget_policy_path: str | Path = "budget/policy.json") -> dict[str, Any]:
    """Return an explicit acceptance decision; never launch work or modify inputs."""
    evidence = _Evidence()
    checks = []
    state: dict[str, Any] = {}

    def check(name, operation):
        try:
            state[name] = operation()
            checks.append({"name": name, "passed": True, "reason": None})
        except (ContractError, OSError, KeyError, TypeError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, ContractError) else f"missing or invalid evidence ({type(exc).__name__})"
            checks.append({"name": name, "passed": False, "reason": reason})

    def protocol_check():
        protocol = evidence.json(Path(protocol_path))
        _require(protocol.get("status") == "FROZEN", "evaluation protocol is not frozen")
        rows = evidence.lines(Path(tasks_path), "task")
        final = eligible_tasks(rows, "final")
        inventory = [r for r in rows if r["split"] == "final"]
        _require(len(inventory) == protocol["full_task_count"], "full benchmark inventory count changed")
        _require(all(r["family_id"] is not None and r["parent_ids"] is not None for r in inventory),
                 "final inventory still contains unresolved lineage")
        for row in inventory:
            if row.get("exclusion_reason"):
                _require(row.get("exclusion_category") == "setup_failure" and row.get("exclusion_evidence_uri"),
                         "operational exclusions lack setup-failure evidence")
        _require(protocol.get("task_manifest_hash") == hash_file(tasks_path), "frozen task manifest hash mismatch")
        _require(protocol.get("repeat_count") == 1 and protocol.get("max_retries") == 1,
                 "G0 requires the preregistered single-repeat/retry protocol")
        _require(all(r["source_revision"] == protocol["benchmark_revision"] and r["task_hash"] for r in final),
                 "final task source/hash identity missing")
        if protocol.get("scope") == "full":
            expected = [r["task_id"] for r in final]
        else:
            _require(protocol.get("scope") == "subset50", "scope must be full or subset50")
            expected = [r["task_id"] for r in select_stratified_tasks(rows, 50, protocol["selection_seed"])]
        _require(protocol.get("final_task_ids") == expected and len(expected) >= 50,
                 "frozen final schedule is inconsistent with registered selection")
        return {"protocol": protocol, "rows": rows, "full_count": len(final)}

    check("frozen_protocol", protocol_check)

    def smoke_check():
        _require(smoke_run is not None, "real W1 smoke run is missing")
        return _smoke(evidence, Path(smoke_run))
    check("real_smoke", smoke_check)

    def training_check():
        _require(training_run is not None, "real W4 training compatibility run is missing")
        _require("frozen_protocol" in state, "training cannot be accepted without a frozen protocol")
        return _training(evidence, Path(training_run), state["frozen_protocol"]["protocol"])
    check("real_training_compatibility", training_check)

    def cost_check():
        _require(profile_path is not None, "measured evaluation cost profile is missing")
        _require("frozen_protocol" in state and "real_smoke" in state,
                 "cost case requires validated frozen protocol and real smoke evidence")
        protocol = state["frozen_protocol"]["protocol"]
        smoke = state["real_smoke"]
        _require(protocol["inference_config_hash"] == inference_hash(smoke["config"]),
                 "smoke inference controls differ from frozen evaluation controls")
        runs = [smoke] + [_smoke(evidence, Path(p)) for p in profile_runs or []]
        _require(len({r["run"]["run_id"] for r in runs}) == len(runs), "duplicate profile run IDs")
        profile = evidence.json(Path(profile_path))
        _require(set(profile.get("run_ids", [])) == {r["run"]["run_id"] for r in runs},
                 "profile run IDs do not match supplied real evidence")
        measured = [a for r in runs for a in r["attempts"]]
        _require(profile.get("sample_count") == len(measured), "profile sample count does not match real attempts")
        _require(profile.get("seconds_per_task", 0) >= max(a["wall_seconds"] for a in measured),
                 "cost timing must cover the slowest observed task")
        _require(bool(profile.get("provider")) and bool(profile.get("price_evidence_uri")),
                 "profile needs a provider and current price evidence")
        _require(all(inference_hash(r["config"]) == protocol["inference_config_hash"] for r in runs),
                 "profile mixes inference settings")
        case = choose_scope(profile, state["frozen_protocol"]["full_count"],
                            protocol["repeat_count"], protocol["evaluation_budget_usd"])
        _require(case["status"] == "READY" and case["selected_scope"] == protocol["scope"],
                 "measured evaluation scope is not affordable")
        _require(protocol.get("cost_case") == case, "frozen cost case differs from measured profile")
        return case
    check("affordable_evaluation", cost_check)

    def budget_check():
        policy = evidence.json(Path(budget_policy_path))
        _require(policy.get("cap_usd") == 300, "budget cap differs from the authorized $300 specification")
        _require(Path(ledger_path).is_file(), "budget ledger missing")
        evidence.record(Path(ledger_path))
        summary = BudgetLedger(ledger_path, policy["cap_usd"], policy["protected_evaluation_usd"]).summary()
        _require(summary["within_cap"], "settled costs and reservations exceed cap")
        _require("real_training_compatibility" in state, "budget reconciliation requires real training evidence")
        training_config = state["real_training_compatibility"]["config"]
        events = evidence.lines(Path(ledger_path), "budget")
        job = next((r for r in reversed(events) if r["job_id"] == training_config.get("job_id")), None)
        _require(job is not None and job["owner"] == "W4" and job["state"] in {"reserved", "settled"},
                 "training job is absent from the authorized budget ledger")
        _require("affordable_evaluation" in state, "evaluation reserve cannot be confirmed without measured costs")
        case = state["affordable_evaluation"]
        estimate = case[case["selected_scope"]]["estimated_usd"]
        _require(summary["protected_evaluation_usd"] >= estimate,
                 "protected evaluation reserve is below the measured cost estimate")
        return summary
    check("protected_budget", budget_check)
    accepted = all(item["passed"] for item in checks)
    protocol = state.get("frozen_protocol", {}).get("protocol")
    return {"schema_version": 1, "milestone": "G0", "accepted": accepted,
            "status": "PASS" if accepted else "BLOCKED", "checked_at": datetime.now(timezone.utc).isoformat(),
            "protocol_hash": hash_config(protocol) if protocol else None,
            "checks": checks, "blockers": [item["reason"] for item in checks if not item["passed"]],
            "evidence_hashes": evidence.hashes,
            "training_input_kind": state.get("real_training_compatibility", {}).get("run", {}).get("input_kind"),
            "training_used_synthetic_input": state.get("real_training_compatibility", {}).get("run", {}).get("synthetic_input"),
            "trained_g1_checkpoint": False,
            "execution_complete": False, "capability_objective": "inconclusive",
            "note": "G0 feasibility only. This does not certify S0/final evaluation or model improvement."}
