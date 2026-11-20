import json

import pytest

from g1.contracts import (
    ContractError, append_jsonl, hash_config, hash_file, load_config,
    read_jsonl, validate_record, write_json,
)


def attempt(**changes):
    record = dict(run_id="run-1", task_id="task-1", attempt_id="primary",
                  seed=1, status="completed", reward=0.0, success=False,
                  steps=3, input_tokens=None, output_tokens=None,
                  wall_seconds=2.1, trace_uri="results/run-1/trace.json", error_type=None)
    return dict(record, **changes)


def test_config_hash_is_independent_of_whitespace_and_order(tmp_path):
    first = tmp_path / "one.json"
    first.write_text('{ "b": 2, "a": {"seed": 1}}')
    second = tmp_path / "two.toml"
    second.write_text("b = 2\n[a]\nseed = 1\n")
    assert hash_config(load_config(first)) == hash_config(load_config(second))
    assert hash_file(first) != hash_file(second)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_values_rejected(value):
    with pytest.raises(ContractError):
        hash_config({"temperature": value})
    with pytest.raises(ContractError):
        validate_record("attempt", attempt(reward=value))


def test_duplicate_config_keys_rejected(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"seed": 1, "seed": 2}')
    with pytest.raises(ContractError, match="Duplicate"):
        load_config(config)


@pytest.mark.parametrize("config", [
    {"server": {"api_key": "do-not-echo-this"}},
    {"password": None},
    {"url": "https://user:credential@example.com"},
    {"url": "https://example.com?access_token=do-not-echo-this"},
])
def test_credentials_never_serialized_or_echoed(config):
    with pytest.raises(ContractError) as error:
        hash_config(config)
    assert "do-not-echo-this" not in str(error.value)


def test_external_credential_references_and_usage_metrics_allowed():
    hash_config({"api_key_env": "MODEL_API_KEY", "authorization_ref": "approval-1", "input_tokens": 100})


def test_unknown_lineage_is_representable_but_all_fields_required():
    task = dict(task_id="t1", source="OSWorld-Verified", source_revision=None,
                split="dev", application="chrome", family_id=None, parent_ids=None,
                task_hash=None, exclusion_reason="lineage_not_reviewed")
    validate_record("task", task)
    del task["parent_ids"]
    with pytest.raises(ContractError, match="missing"):
        validate_record("task", task)


@pytest.mark.parametrize("changes", [
    {"steps": True}, {"reward": None}, {"success": 1}, {"wall_seconds": -1},
    {"status": "not_run"}, {"seed": None},
    {"status": "environment_error", "error_type": "reset", "success": False, "reward": 0},
    {"status": "model_failure", "error_type": "parse", "success": True},
])
def test_attempt_semantics_reject_fabricated_or_inconsistent_observations(changes):
    with pytest.raises(ContractError):
        validate_record("attempt", attempt(**changes))


def test_execution_error_preserves_null_observations():
    validate_record("attempt", attempt(status="environment_error", error_type="reset", reward=None, success=None))


def test_append_rejects_duplicate_attempt_keys_and_preserves_retries(tmp_path):
    path = tmp_path / "attempts.jsonl"
    append_jsonl(path, attempt(), kind="attempt")
    with pytest.raises(ContractError, match="Duplicate"):
        append_jsonl(path, attempt(reward=1, success=True), kind="attempt")
    append_jsonl(path, attempt(attempt_id="retry-1"), kind="attempt")
    assert len(read_jsonl(path, "attempt")) == 2


def test_immutable_write_does_not_clobber_existing_result(tmp_path):
    path = tmp_path / "run.json"
    write_json(path, {"status": "RUNNING"})
    with pytest.raises(FileExistsError):
        write_json(path, {"status": "PASS"})
    assert json.loads(path.read_text())["status"] == "RUNNING"


def test_partial_jsonl_is_rejected_before_append(tmp_path):
    path = tmp_path / "attempts.jsonl"
    path.write_text(json.dumps(attempt()))
    with pytest.raises(ContractError, match="newline"):
        append_jsonl(path, attempt(attempt_id="next"), kind="attempt")
    assert not path.read_text().endswith("\n")
