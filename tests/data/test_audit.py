import json

import pytest

from g1.contracts import ContractError, hash_file
from g1.data import audit_manifest, instructions_overlap, load_native_row


def audit(case, **kwargs):
    return audit_manifest(case["manifest"], case["tasks_path"], case["protocol"], root=case["root"], allowed_licenses=["CC0-1.0"], **kwargs)


def test_valid_portable_audit_keeps_unknown_measurements_null(data_case):
    result = audit(data_case)
    assert result["eligible_count"] == 2
    assert result["accepted_count"] == 0
    assert not result["accepted"]
    assert not result["native_validated"]
    assert all(row["reward"] is None for row in data_case["rows"])


@pytest.mark.parametrize("changes,reason", [
    ({"family_id": None, "parent_ids": None}, "unknown_lineage"),
    ({"license": "other"}, "unapproved_license"),
    ({"source_revision": "main"}, "unpinned_source_revision"),
    ({"source_uri": "https://github.com/xlang-ai/OSWorld"}, "evaluation_source_denied"),
    ({"source_split": "validation"}, "nontraining_source_split"),
    ({"verification_status": "unknown"}, "unverified_supervision"),
    ({"verification_status": "verified_success", "reward": None}, "success_without_positive_reward"),
    ({"family_id": "protected-family"}, "protected_task_lineage"),
    ({"parent_ids": ["protected-final"]}, "protected_task_lineage"),
    ({"instruction": "Open the settings menu!"}, "near_duplicate_protected_instruction"),
])
def test_audit_quarantines_provenance_lineage_and_quality_problems(data_case, changes, reason):
    data_case["rows"][0].update(changes)
    data_case["write"](data_case["manifest"], data_case["rows"])
    decision = audit(data_case)["decisions"][0]
    assert not decision["accepted"]
    assert reason in decision["reasons"]


def test_transitive_family_parent_overlap_is_rejected(data_case):
    data_case["rows"][0]["parent_ids"] = ["train-1"]
    data_case["rows"][1]["parent_ids"] = ["protected-final"]
    data_case["write"](data_case["manifest"], data_case["rows"])
    assert all("protected_task_lineage" in d["reasons"] for d in audit(data_case)["decisions"])


def test_missing_image_and_changed_trace_are_quarantined(data_case):
    (data_case["root"] / "screen-0.png").unlink()
    (data_case["root"] / "trace-1.json").write_text("{}")
    reasons = [d["reasons"] for d in audit(data_case)["decisions"]]
    assert "missing_image" in reasons[0]
    assert "trace_hash_mismatch" in reasons[1]


def test_malformed_actions_are_not_repaired(data_case):
    path = data_case["root"] / "trace-0.json"
    row = json.loads(path.read_text())
    row["messages"][1]["tool_calls"][0]["function"]["arguments"] = "{}"
    path.write_text(json.dumps(row))
    data_case["rows"][0]["trace_hash"] = hash_file(path)
    data_case["write"](data_case["manifest"], data_case["rows"])
    assert "malformed_action_arguments" in audit(data_case)["decisions"][0]["reasons"]


def test_duplicate_trace_rows_and_duplicate_sample_ids_rejected(data_case):
    duplicate = dict(data_case["rows"][0], sample_id="duplicate")
    data_case["write"](data_case["manifest"], data_case["rows"] + [duplicate])
    result = audit(data_case)
    assert sum("duplicate_trace_row" in d["reasons"] for d in result["decisions"]) == 2
    data_case["write"](data_case["manifest"], data_case["rows"] + [data_case["rows"][0]])
    with pytest.raises(ContractError, match="Duplicate"):
        audit(data_case)


def test_stale_or_draft_protocol_cannot_approve_data(data_case):
    data_case["protocol"]["status"] = "DRAFT"
    assert audit(data_case)["accepted_count"] == 0
    data_case["protocol"]["status"] = "FROZEN"
    data_case["protocol"]["task_manifest_hash"] = "e" * 64
    assert audit(data_case)["accepted_count"] == 0


def test_image_order_is_verified(data_case):
    data_case["rows"][0]["image_uris"] = ["screen-1.png"]
    with pytest.raises(ContractError, match="order"):
        load_native_row(data_case["rows"][0], data_case["root"])


def test_instruction_heuristic_normalizes_spacing_and_case():
    assert instructions_overlap(" Open   SETTINGS menu!", "open settings menu")
    assert not instructions_overlap("click red button", "save spreadsheet")
