import json

import pytest

from g1.contracts import ContractError, hash_file
from g1.evaluation import import_osworld, select_stratified_tasks, validate_splits


@pytest.mark.parametrize("mode", ["same_id", "family", "shared_parent", "transitive"])
def test_split_leakage_rejected(make_task, mode):
    a, b = make_task("a", "train"), make_task("b", "final")
    rows = [a, b]
    if mode == "same_id":
        b["task_id"] = "a"
    elif mode == "family":
        b["family_id"] = a["family_id"]
    elif mode == "shared_parent":
        a["parent_ids"] = b["parent_ids"] = ["unlisted-original"]
    else:
        a["parent_ids"] = ["middle"]
        rows.append(make_task("middle", "train", parent_ids=["ancestor"]))
        b["parent_ids"] = ["ancestor"]
    with pytest.raises(ContractError):
        validate_splits(rows)


def test_unknown_lineage_needs_quarantine(make_task):
    unknown = make_task(family_id=None, parent_ids=None)
    with pytest.raises(ContractError, match="unknown lineage"):
        validate_splits([unknown])
    unknown["exclusion_reason"] = "lineage_not_reviewed"
    assert validate_splits([unknown])["quarantined_ids"] == ["t1"]


def test_stratification_deterministic_permutation_independent(make_task):
    rows = [make_task(f"a{i}", application="a") for i in range(80)]
    rows += [make_task(f"b{i}", application="b") for i in range(20)]
    one = select_stratified_tasks(rows)
    assert one == select_stratified_tasks(reversed(rows))
    assert len(one) == 50
    assert sum(r["application"] == "a" for r in one) == 40
    assert len({r["task_id"] for r in one}) == 50
    assert one != select_stratified_tasks(rows, seed=123)


def test_select_never_silently_reduces_scope(make_task):
    rows = [make_task(str(i)) for i in range(49)]
    with pytest.raises(ContractError, match="only 49"):
        select_stratified_tasks(rows)


def test_import_preserves_unknowns_hashes_and_requires_review_evidence(tmp_path):
    examples = tmp_path / "evaluation_examples/examples/app"
    examples.mkdir(parents=True)
    (tmp_path / "evaluation_examples/test_all.json").write_text('{"app":["t1"]}')
    path = examples / "t1.json"
    path.write_text('{"id":"t1","instruction":"do a thing"}')
    rows = import_osworld(tmp_path)
    assert rows[0]["task_hash"] == hash_file(path)
    assert rows[0]["family_id"] is rows[0]["parent_ids"] is None
    rows = import_osworld(tmp_path, {"t1": {"family_id": "reviewed", "parent_ids": [], "review_evidence": "audit://1"}})
    assert rows[0]["exclusion_reason"] is None
