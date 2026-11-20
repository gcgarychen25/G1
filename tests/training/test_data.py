import json
from pathlib import Path

import pytest

from g1.contracts import ContractError, hash_file, load_config
from g1.training import load_examples, supervised_labels, validate_config
from g1.training.config import require_reservation, accepted_inputs, resume_identity


def test_masks_only_supervised_continuation():
    assert supervised_labels([1, 2, 3], [1, 2, 3, 4, 5], 5) == [-100, -100, -100, 4, 5]


@pytest.mark.parametrize("prompt,full,limit", [([1], [1], 3), ([1, 2], [1, 3, 4], 5), ([1], [1, 2, 3], 2), ([], [1], 5)])
def test_rejects_missing_labels_drift_and_truncation(prompt, full, limit):
    with pytest.raises(ContractError):
        supervised_labels(prompt, full, limit)


def example(tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"image fixture - decoding is tested by the processor integration")
    row = {"sample_id": "s:step:0", "prompt": "prompt", "response": "action", "image_paths": ["frame.png"], "image_hashes": [hash_file(image)]}
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(row) + "\n")
    return path, row


def test_resolves_images_relative_to_export(tmp_path):
    path, _ = example(tmp_path)
    assert load_examples(path)[0]["image_paths"] == [str(tmp_path / "frame.png")]


def test_changed_image_and_duplicate_examples_rejected(tmp_path):
    path, row = example(tmp_path)
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ContractError, match="Duplicate"):
        load_examples(path)
    path.write_text(json.dumps(row) + "\n")
    (tmp_path / "frame.png").write_bytes(b"changed")
    with pytest.raises(ContractError, match="hash"):
        load_examples(path)


def test_empty_export_rejected(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ContractError):
        load_examples(path)


def config():
    return load_config(Path(__file__).parents[2] / "configs/sft/g0.json")


def test_default_recipe_valid():
    validate_config(config())


@pytest.mark.parametrize("field,value", [("model_revision", "main"), ("microbatch_size", 2), ("max_steps", 0), ("learning_rate", float("nan")), ("lora_dropout", 1), ("run_id", "../escape")])
def test_invalid_recipes_fail_closed(field, value):
    cfg = config()
    cfg[field] = value
    with pytest.raises(ContractError):
        validate_config(cfg)


def test_no_paid_execution_without_reservation(tmp_path):
    cfg = config()
    cfg["ledger_path"] = str(tmp_path / "ledger.jsonl")
    (tmp_path / "ledger.jsonl").write_text("")
    with pytest.raises(ContractError, match="reservation"):
        require_reservation(cfg)


def test_unaccepted_export_blocked(tmp_path):
    cfg = config()
    metadata = tmp_path / "metadata.json"
    metadata.write_text('{"accepted":false}')
    cfg["export_metadata_path"] = str(metadata)
    with pytest.raises(ContractError, match="not accepted"):
        accepted_inputs(cfg)


def test_resume_allows_new_job_but_rejects_recipe_or_data_change():
    original = config()
    updated = {**original, "run_id": "resume-2", "job_id": "new-reservation", "output_dir": "new-results"}
    assert resume_identity(original, "a" * 64) == resume_identity(updated, "a" * 64)
    updated["learning_rate"] *= 2
    assert resume_identity(original, "a" * 64) != resume_identity(updated, "a" * 64)
    assert resume_identity(original, "a" * 64) != resume_identity(original, "b" * 64)


def test_synthetic_compatibility_cannot_enter_s0(tmp_path):
    path, _ = example(tmp_path)
    cfg = config()
    cfg["export_path"] = str(path)
    cfg["export_metadata_path"] = str(tmp_path / "metadata.json")
    meta = {"input_kind": "synthetic_compatibility", "synthetic_input": True,
            "accepted": False, "training_eligible": False, "eligible_for_candidate": False,
            "native_renderer": True, "export_hash": hash_file(path),
            "processor_revision": cfg["model_revision"], "data_manifest_hash": "a" * 64,
            "adapter_config_hash": "b" * 64, "sample_count": 1}
    Path(cfg["export_metadata_path"]).write_text(json.dumps(meta))
    assert len(accepted_inputs(cfg)[0]) == 1
    cfg["mode"] = "s0"
    with pytest.raises(ContractError, match="cannot be used"):
        accepted_inputs(cfg)
