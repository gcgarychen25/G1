import pytest

from g1.contracts import ContractError, hash_file, read_jsonl
from g1.data import export_sft, select_mixture


class FixtureRenderer:
    is_native = False

    def render(self, raw):
        return [{"prompt": "synthetic prompt", "response": "synthetic action", "images": raw["images"],
                 "supervised_tokens": None, "prompt_tokens": None}]


def export(case, output, **kwargs):
    return export_sft(case["manifest"], case["tasks_path"], case["protocol"], output, FixtureRenderer(),
                      root=case["root"], allowed_licenses=["CC0-1.0"], **kwargs)


def test_deterministic_export_with_image_hashes_and_no_synthetic_acceptance(data_case):
    first = data_case["root"] / "one" / "train.jsonl"
    second = data_case["root"] / "two" / "train.jsonl"
    a = export(data_case, first, synthetic=True)
    b = export(data_case, second, synthetic=True)
    assert first.read_bytes() == second.read_bytes()
    assert a == b
    assert a["accepted"] is False
    assert a["supervised_tokens"] is None
    assert a["export_hash"] == hash_file(first)
    rows = read_jsonl(first)
    assert len(set(r["sample_id"] for r in rows)) == len(rows)
    for row in rows:
        assert hash_file(first.parent / row["image_paths"][0]) == row["image_hashes"][0]
    with pytest.raises(FileExistsError):
        export(data_case, first, synthetic=True)


def test_fake_renderer_cannot_produce_accepted_export(data_case):
    with pytest.raises(ContractError, match="real pinned native"):
        export(data_case, data_case["root"] / "train-export.jsonl")


def test_mixture_requires_both_cohorts(data_case):
    with pytest.raises(ContractError, match="grounding and workflow"):
        select_mixture(data_case["rows"][:1])
    assert select_mixture(data_case["rows"], seed=12) == select_mixture(list(reversed(data_case["rows"])), seed=12)


def test_blocked_audit_creates_no_export(data_case):
    data_case["protocol"]["status"] = "DRAFT"
    path = data_case["root"] / "blocked.jsonl"
    with pytest.raises(ContractError, match="No accepted"):
        export(data_case, path, synthetic=True)
    assert not path.exists()
