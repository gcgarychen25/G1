import json

import pytest

from g1.contracts import ContractError
from g1.evaluation import choose_scope, estimate_evaluation_cost, freeze_protocol, validate_execution


def profile(seconds=10):
    return {"measured": True, "run_ids": ["real-profile-reference"], "sample_count": 3,
            "seconds_per_task": seconds, "gpu_usd_per_hour": 1, "vm_usd_per_hour": 1,
            "storage_total_usd": 1, "setup_seconds": 60}


def inputs(tmp_path, make_task):
    path = tmp_path / "tasks.jsonl"
    rows = [make_task(str(i), source_revision="a" * 40) for i in range(60)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    draft = {"schema_version": 1, "status": "DRAFT", "repeat_count": 1, "max_retries": 1,
             "full_task_count": 60, "benchmark_revision": "a" * 40, "evaluation_budget_usd": 100,
             "selection_seed": 7, "baseline_model_id": "base", "baseline_model_revision": "c" * 40}
    runtime = {"upstream": {"osworld_revision": "a" * 40}, "server": {"max_new_tokens": 1024},
               "model": {"id": "base", "revision": "c" * 40, "checkpoint_hash": "b" * 64}}
    return path, draft, runtime


def test_missing_profile_is_blocked_without_fabricated_zero():
    result = choose_scope({"measured": False}, 369)
    assert result["status"] == "BLOCKED"
    assert result["full"]["estimated_usd"] is None
    assert result["selected_scope"] is None


def test_cost_includes_retries_both_models_and_storage():
    r = estimate_evaluation_cost(profile(), 50)
    assert r["maximum_attempts"] == 200
    assert r["estimated_seconds"] == 2120
    assert r["estimated_usd"] == pytest.approx(2120 / 3600 * 2 + 1)


def test_scope_preference_and_minimum():
    assert choose_scope(profile(), 369)["selected_scope"] == "full"
    assert choose_scope(profile(600), 369)["selected_scope"] == "subset50"
    assert choose_scope(profile(6000), 369)["status"] == "BLOCKED"


def test_freeze_checks_lineage_and_preserves_schedule(tmp_path, make_task):
    path, draft, runtime = inputs(tmp_path, make_task)
    frozen = freeze_protocol(draft, path, runtime, profile())
    assert frozen["status"] == "FROZEN"
    assert frozen["scope"] == "full"
    assert len(frozen["final_task_ids"]) == 60
    rows = [make_task("unknown", family_id=None, parent_ids=None, exclusion_reason="unknown")]
    path.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ContractError):
        freeze_protocol(draft, path, runtime, profile())


def test_final_requires_frozen_candidate_and_identical_controls(tmp_path, make_task):
    path, draft, runtime = inputs(tmp_path, make_task)
    with pytest.raises(ContractError, match="frozen protocol"):
        validate_execution(draft, path, runtime, "final", "baseline")
    frozen = freeze_protocol(draft, path, runtime, profile())
    with pytest.raises(ContractError, match="freeze release"):
        validate_execution(frozen, path, runtime, "final", "baseline")
    assert len(validate_execution(frozen, path, runtime, "final", "baseline", "d" * 64)) == 60
    runtime["server"]["max_new_tokens"] = 2048
    with pytest.raises(ContractError, match="inference settings"):
        validate_execution(frozen, path, runtime, "final", "baseline", "d" * 64)


def test_manifest_mutation_is_detected(tmp_path, make_task):
    path, draft, runtime = inputs(tmp_path, make_task)
    frozen = freeze_protocol(draft, path, runtime, profile())
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ContractError, match="manifest changed"):
        validate_execution(frozen, path, runtime, "final", "baseline", "d" * 64)


def test_candidate_identity_and_baseline_revision_checked(tmp_path, make_task):
    path, draft, runtime = inputs(tmp_path, make_task)
    frozen = freeze_protocol(draft, path, runtime, profile())
    with pytest.raises(ContractError, match="candidate checkpoint"):
        validate_execution(frozen, path, runtime, "final", "candidate", "d" * 64)
    runtime["model"]["revision"] = "e" * 40
    with pytest.raises(ContractError, match="unmodified base"):
        validate_execution(frozen, path, runtime, "final", "baseline", "d" * 64)


def test_compatibility_adapter_cannot_enter_final_evaluation(tmp_path, make_task):
    path, draft, runtime = inputs(tmp_path, make_task)
    frozen = freeze_protocol(draft, path, runtime, profile())
    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    (adapter / 'g1-training-origin.json').write_text(json.dumps({'eligible_for_candidate': False, 'synthetic_input': True}))
    runtime['model']['checkpoint_path'] = str(adapter)
    with pytest.raises(ContractError, match='ineligible'):
        validate_execution(frozen, path, runtime, 'final', 'candidate', 'b' * 64)
