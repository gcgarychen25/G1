"""Synthetic artifact validation tests only; these do not execute G0 or a model.

All files are created under pytest tmp_path and never copied into project
results. A positive fixture simulates producer records to verify checker
compatibility; it is not experimental evidence.
"""
import json
from pathlib import Path

import pytest

from g1.contracts import BudgetLedger, canonical_json, hash_config, hash_file
from g1.evaluation import freeze_protocol
from g1.milestone import check_g0


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value) + "\n")


def task(task_id, split="final"):
    return {"task_id": task_id, "source": "fixture-only://independent-source",
            "source_revision": "a" * 40, "split": split, "application": "fixture-app",
            "family_id": "family-" + task_id, "parent_ids": [], "task_hash": "b" * 64,
            "exclusion_reason": None}


def run(run_id, kind, config, **changes):
    return {"schema_version": 1, "run_id": run_id, "kind": kind, "status": "PASS",
            "execution_mode": "real", "code_revision": "c" * 40, "model_revision": "d" * 40,
            "checkpoint_uri": "fixture-only", "checkpoint_hash": "e" * 64,
            "data_manifest_hash": "f" * 64, "protocol_hash": None, "config_hash": hash_config(config),
            "seed": 7, "started_at": "2026-10-26T00:00:00+00:00",
            "ended_at": "2026-10-26T00:01:00+00:00", "artifact_uris": [], **changes}


@pytest.fixture
def g0_fixture(tmp_path):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(canonical_json(task(f"final-{i}")) + "\n" for i in range(50)))
    config = {"model": {"id": "fixture-model", "revision": "d" * 40, "checkpoint_hash": "e" * 64},
              "upstream": {"osworld_revision": "a" * 40}, "server": {"max_new_tokens": 1024}}
    profile = {"measured": True, "run_ids": ["fixture-smoke"], "sample_count": 1,
               "seconds_per_task": 60, "gpu_usd_per_hour": 1, "vm_usd_per_hour": 1,
               "storage_total_usd": 1, "setup_seconds": 60,
               "provider": "fixture-only", "price_evidence_uri": "fixture-only://quote"}
    draft = {"schema_version": 1, "status": "DRAFT", "repeat_count": 1, "max_retries": 1,
             "full_task_count": 50, "benchmark_revision": "a" * 40,
             "baseline_model_id": "fixture-model", "baseline_model_revision": "d" * 40,
             "evaluation_budget_usd": 100, "selection_seed": 7}
    protocol = freeze_protocol(draft, tasks, config, profile)
    protocol_path = tmp_path / "protocol.json"
    profile_path = tmp_path / "profile.json"
    write(protocol_path, protocol)
    write(profile_path, profile)
    smoke = tmp_path / "fixture-smoke"
    attempt_dir = smoke / "attempt-0"
    attempt = {"run_id": "fixture-smoke", "task_id": "development", "attempt_id": "attempt-0",
               "seed": 7, "status": "completed", "execution_mode": "real", "reward": 0.0,
               "success": False, "steps": 1, "input_tokens": 40, "output_tokens": 4,
               "wall_seconds": 60.0, "trace_uri": str(attempt_dir / "trajectory-status.json"),
               "error_type": None}
    write(smoke / "run.json", run("fixture-smoke", "smoke", config))
    write(smoke / "config.json", config)
    write(smoke / "attempts.jsonl", attempt)
    write(attempt_dir / "attempt.json", attempt)
    write(attempt_dir / "task.json", task("development", "dev"))
    write(attempt_dir / "preflight.json", {"status": "PASS", "config_hash": hash_config(config),
          "checkpoint": {"weights_verified": True, "checkpoint_hash": "e" * 64}})
    write(attempt_dir / "reset.json", {"status": "completed", "screenshot": "observations/reset.png"})
    image = attempt_dir / "observations/reset.png"
    image.parent.mkdir()
    image.write_bytes(b"\x89PNG\r\n\x1a\nfixture-only")
    write(attempt_dir / "requests/0000/request.json", {"text": "fixture-only prompt", "image_files": ["image-000.png"]})
    (attempt_dir / "requests/0000/image-000.png").write_bytes(image.read_bytes())
    write(attempt_dir / "requests/0000/response.json", {"text": "fixture-only response", "meta_info": {}})
    write(attempt_dir / "actions.jsonl", {"step": 0, "tool_calls": [{"name": "fixture-only"}]})
    write(attempt_dir / "evaluation.json", {"reward": 0.0, "evaluator": "official DesktopEnv.evaluate"})
    write(attempt_dir / "teardown.json", {"status": "completed"})
    write(attempt_dir / "trajectory-status.json", {"status": "completed"})
    write(attempt_dir / "lite-sample.json", {"fixture_only": True})
    training = tmp_path / "fixture-training"
    training_config = {"model_revision": "d" * 40, "job_id": "fixture-training"}
    adapter = training / "adapter"
    write(adapter / "adapter_config.json", {"fixture_only": True})
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture-only, not a real checkpoint")
    digest = hash_config({p.relative_to(adapter).as_posix(): hash_file(p) for p in adapter.iterdir()})
    write(training / "config.json", training_config)
    write(training / "run.json", run("fixture-training", "sft_compatibility", training_config,
          checkpoint_uri=str(adapter), checkpoint_hash=digest, protocol_hash=hash_config(protocol)))
    write(training / "compatibility.json", {"execution_mode": "real", "finite_loss_observed": True,
          "nonzero_gradient_observed": True, "changed_adapter_weights": True, "adapter_reload_equal": True,
          "supervised_tokens": 5, "visual_inputs": 1, "optimizer_steps": 1,
          "peak_gpu_memory_bytes": 4096, "wall_seconds": 10})
    write(training / "training.jsonl", {"step": 1, "loss": 0.5, "learning_rate": 0.00002,
          "supervised_tokens": 5, "elapsed_seconds": 10, "peak_gpu_memory_bytes": 4096})
    policy = tmp_path / "policy.json"
    write(policy, {"cap_usd": 300, "protected_evaluation_usd": 100})
    ledger = tmp_path / "ledger.jsonl"
    budget = BudgetLedger(ledger)
    budget.reserve("fixture-training", "W4", "fixture-only", "fixture-only-authorization", 10)
    budget.settle("fixture-training", 5, "fixture-only://receipt")
    return {"smoke_run": smoke, "training_run": training, "protocol_path": protocol_path,
            "tasks_path": tasks, "profile_path": profile_path, "ledger_path": ledger,
            "budget_policy_path": policy}


def mutate(path, field, value):
    data = json.loads(path.read_text())
    data[field] = value
    write(path, data)


def test_default_missing_evidence_is_blocked(tmp_path):
    result = check_g0(protocol_path=tmp_path / "missing.json", ledger_path=tmp_path / "missing.jsonl",
                      budget_policy_path=tmp_path / "missing-policy.json")
    assert result["accepted"] is False
    assert result["status"] == "BLOCKED"
    assert len(result["blockers"]) == 5
    assert result["protocol_hash"] is None


def test_complete_synthetic_artifacts_validate_and_zero_reward_is_allowed(g0_fixture):
    result = check_g0(**g0_fixture)
    assert result["accepted"] is True, result["blockers"]
    assert result["status"] == "PASS"
    assert result["execution_complete"] is False  # project training/final release still incomplete
    assert result["capability_objective"] == "inconclusive"
    assert len(result["evidence_hashes"]) >= 20


@pytest.mark.parametrize("mode", ["fixture", "mock", "dry_run", None])
def test_mock_execution_never_accepted(g0_fixture, mode):
    mutate(g0_fixture["smoke_run"] / "run.json", "execution_mode", mode)
    result = check_g0(**g0_fixture)
    assert not result["accepted"]
    assert any("not recorded real execution" in b for b in result["blockers"])


def test_missing_official_evaluator_is_blocked(g0_fixture):
    (g0_fixture["smoke_run"] / "attempt-0/evaluation.json").unlink()
    assert not check_g0(**g0_fixture)["accepted"]


def test_checkpoint_tamper_is_detected(g0_fixture):
    (g0_fixture["training_run"] / "adapter/adapter_model.safetensors").write_bytes(b"changed")
    result = check_g0(**g0_fixture)
    assert any("checkpoint content hash mismatch" in b for b in result["blockers"])


def test_finite_loss_alone_does_not_prove_training(g0_fixture):
    mutate(g0_fixture["training_run"] / "compatibility.json", "nonzero_gradient_observed", False)
    result = check_g0(**g0_fixture)
    assert not result["accepted"]
    assert any("nonzero_gradient_observed" in b for b in result["blockers"])


def test_manifest_tamper_and_unfrozen_protocol_are_blocked(g0_fixture):
    path = g0_fixture["tasks_path"]
    path.write_text(path.read_text() + "\n")
    assert any("manifest hash mismatch" in b for b in check_g0(**g0_fixture)["blockers"])
    mutate(g0_fixture["protocol_path"], "status", "DRAFT")
    assert any("not frozen" in b for b in check_g0(**g0_fixture)["blockers"])


def test_training_protocol_identity_must_match(g0_fixture):
    mutate(g0_fixture["training_run"] / "run.json", "protocol_hash", "0" * 64)
    result = check_g0(**g0_fixture)
    assert any("different protocol" in b for b in result["blockers"])


def test_measured_profile_must_reconcile_to_real_attempt_count(g0_fixture):
    mutate(g0_fixture["profile_path"], "sample_count", 100)
    result = check_g0(**g0_fixture)
    assert any("sample count" in b for b in result["blockers"])


def test_evaluation_reserve_cannot_be_spent_on_training(g0_fixture):
    mutate(g0_fixture["budget_policy_path"], "protected_evaluation_usd", 1)
    result = check_g0(**g0_fixture)
    assert any("reserve is below" in b for b in result["blockers"])


def test_training_job_must_be_reconciled_to_ledger(g0_fixture):
    g0_fixture["ledger_path"].write_text("")
    result = check_g0(**g0_fixture)
    assert any("training job is absent" in b for b in result["blockers"])


def test_independently_authored_dev_task_uses_content_revision(g0_fixture):
    path = g0_fixture["smoke_run"] / "attempt-0/task.json"
    data = json.loads(path.read_text())
    data.update(source="g1://development", source_revision=data["task_hash"],
                lineage_review_evidence="fixture-only://author-review")
    write(path, data)
    result = check_g0(**g0_fixture)
    assert result["accepted"], result["blockers"]
    mutate(path, "parent_ids", None)
    assert not check_g0(**g0_fixture)["accepted"]


def test_real_synthetic_compatibility_is_separate_from_s0(g0_fixture):
    directory = g0_fixture["training_run"]
    labels = {"input_kind": "synthetic_compatibility", "synthetic_input": True,
              "training_eligible": False, "eligible_for_candidate": False}
    export = directory / "synthetic.jsonl"
    write(export, {"fixture_only": True})
    metadata_path = directory / "synthetic.metadata.json"
    write(metadata_path, {**labels, "accepted": False, "native_renderer": True,
                          "export_hash": hash_file(export)})
    config = json.loads((directory / "config.json").read_text())
    config.update(mode="compatibility", export_path=str(export), export_metadata_path=str(metadata_path))
    write(directory / "config.json", config)
    recorded = json.loads((directory / "run.json").read_text())
    recorded.update(**labels, protocol_hash=None, config_hash=hash_config(config))
    write(directory / "run.json", recorded)
    compatibility = json.loads((directory / "compatibility.json").read_text())
    write(directory / "compatibility.json", {**compatibility, **labels})
    result = check_g0(**g0_fixture)
    assert result["accepted"], result["blockers"]
    assert result["training_used_synthetic_input"] is True
    assert result["trained_g1_checkpoint"] is False
    mutate(directory / "run.json", "eligible_for_candidate", True)
    assert not check_g0(**g0_fixture)["accepted"]
