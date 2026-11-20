"""Small serialization/selection fixtures; never presented as real training data."""
import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from g1.contracts import ContractError, canonical_json, hash_file, load_config, read_jsonl
from g1.data.scalecua import (DATASET_ID, SHARD_PATTERN, SHARD_PREFIX, SOURCE_REVISION,
                              _heldout, _validate_general_protocol, metadata_filter,
                              prepare_scalecua, source_parent_id, verified_shards)


def native_row(index=0, **others):
    image = Image.new("RGB", (32, 32), (index % 255, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image.close()
    return {"metadata": canonical_json({"metadata_kind": "cua", "dims": ["desktop", "use"],
            "extra_tool_schemas": [], "valid_actions": None, "others": {"model_id": "gpt-5.5",
            "task_id": f"task-{index}", "episode_return": 1.0, "exclude_reason": None,
            "source_split": "generated_tasks", **others}}),
            "messages": canonical_json([
                {"role": "user", "content": [{"type": "image", "index": 0}, {"type": "text", "text": "Click the marker"}]},
                {"role": "assistant", "reasoning_content": "The marker is visible.", "tool_calls": [
                    {"id": "c", "type": "function", "function": {"name": "computer", "arguments": {
                        "actions": [{"action": "click", "coordinate": [500, 500]}]}}}]}]),
            "images": [{"bytes": buffer.getvalue(), "path": None}]}


class FixtureRenderer:
    is_native = False
    processor_revision = "a" * 40
    processor_files = {}
    adapter_config_hash = "b" * 64
    cua_revision = "c" * 40

    def __init__(self, reject=()):
        self.reject = set(reject)

    def render(self, row):
        if row["metadata"]["others"]["task_id"] in self.reject:
            raise ContractError("fixture_conversion_failure")
        return [{"prompt": "fixture prompt", "response": "fixture action", "images": row["images"],
                 "image_indices": [0], "supervised_tokens": 4, "prompt_tokens": 10,
                 "response_tokens": [1, 2, 3, 4], "tokenization": "native_prompt_response_concat_v1",
                 "source_turn_index": 0, "reasoning_characters": 22,
                 "source_image_sizes": [[32, 32]], "processed_image_sizes": [[32, 32]]}]


def setup(tmp_path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    shard = tmp_path / "shard-00000-of-00745.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(canonical_json({"dataset_id": DATASET_ID, "source_revision": SOURCE_REVISION,
                      "shards": [{"path": SHARD_PREFIX + shard.name, "size": shard.stat().st_size,
                                  "sha256": hash_file(shard)}]}))
    renderer = tmp_path / "renderer.json"
    renderer.write_text(canonical_json({"teacher_reasoning": "include", "student_thinking": True,
                        "screenshot_policy": "latest", "expected_image_size": [32, 32],
                        "require_full_text_history": True, "max_sequence_length": 32768}))
    config = {"dataset_id": DATASET_ID, "source_revision": SOURCE_REVISION, "shard_pattern": SHARD_PATTERN,
              "source_catalog": str(catalog), "renderer_config": str(renderer), "seed": 42,
              "heldout_manifest": None, "family_overlap_policy": "diagnostic_only"}
    return config


def test_two_trajectory_smoke_preserves_distinct_complete_traces(tmp_path):
    config = setup(tmp_path, [native_row(i) for i in range(4)])
    config['smoke_trajectories'] = 2
    result = prepare_scalecua(config, tmp_path, tmp_path / 'two', renderer=FixtureRenderer(), fixture=True)
    assert result['trajectory_count'] == 2
    assert result['sample_count'] == 2
    rows = read_jsonl(tmp_path / 'two/train.jsonl')
    assert len({row['trajectory_id'] for row in rows}) == 2


@pytest.mark.parametrize("change,reason", [({"episode_return": 0.5}, "not_verifier_success"),
    ({"episode_return": True}, "not_verifier_success"), ({"episode_return": None}, "not_verifier_success"),
    ({"exclude_reason": "footgun:loop"}, "source_exclude_reason"), ({"model_id": "qwen3.5"}, "wrong_teacher")])
def test_source_filter_exact_semantics(change, reason):
    assert metadata_filter(native_row(**change))[0] == reason


def test_upstream_task_source_split_is_not_hf_partition():
    reason, metadata, _ = metadata_filter(native_row(source_split="generated_tasks"))
    assert reason is None
    assert metadata["others"]["source_split"] == "generated_tasks"


def test_wrong_corpus_teacher_or_rl_path_cannot_enter(tmp_path):
    config = setup(tmp_path, [native_row()])
    for field, value in (("dataset_id", "cua-lite/ScaleCUA"), ("shard_pattern", "desktop/use/rl/*"),
                         ("source_revision", "f" * 40)):
        changed = {**config, field: value}
        with pytest.raises(ContractError):
            verified_shards(changed, tmp_path)
    catalog = json.loads(Path(config["source_catalog"]).read_text())
    catalog["shards"][0]["path"] = "desktop/use/rl/desktop.use.rl.gpt5_5/shard-00000-of-00745.parquet"
    Path(config["source_catalog"]).write_text(canonical_json(catalog))
    with pytest.raises(ContractError, match="non-GPT"):
        verified_shards(config, tmp_path)


def test_source_hash_tamper_rejected(tmp_path):
    config = setup(tmp_path, [native_row()])
    (tmp_path / "shard-00000-of-00745.parquet").write_bytes(b"tamper")
    with pytest.raises(ContractError, match="bytes differ"):
        verified_shards(config, tmp_path)


def test_selection_tops_up_after_conversion_and_preserves_surface(tmp_path):
    config = setup(tmp_path, [native_row(i) for i in range(25)])
    first = np.random.default_rng(42).permutation(25).tolist()
    renderer = FixtureRenderer(reject={f"task-{first[0]}"})
    result = prepare_scalecua(config, tmp_path, tmp_path / "export", stage="overfit", renderer=renderer, fixture=True)
    selection = load_config(tmp_path / "export/selected-trajectories.json")
    assert result["trajectory_count"] == result["sample_count"] == 20
    assert selection["selected"][0]["task_id"] == f"task-{first[1]}"
    assert selection["conversion_attempts"] == 21
    assert selection["filtered_counts"]["conversion:fixture_conversion_failure"] == 1
    assert result["accepted"] is False and result["synthetic_input"] is True
    rows = read_jsonl(tmp_path / "export/train.jsonl")
    assert rows[0]["trajectory_step_index"] == 0 and rows[0]["trajectory_step_count"] == 1
    assert rows[0]["parser_surface"] == {"dims": ["desktop", "use"], "extra_tool_schemas": [], "valid_actions": None}
    assert hash_file(tmp_path / "export/train.jsonl") == result["export_hash"]


def test_seed_and_exact_export_are_reproducible(tmp_path):
    config = setup(tmp_path, [native_row(i) for i in range(4)])
    a = prepare_scalecua(config, tmp_path, tmp_path / "a", renderer=FixtureRenderer(), fixture=True)
    b = prepare_scalecua(config, tmp_path, tmp_path / "b", renderer=FixtureRenderer(), fixture=True)
    assert a["selected_trajectory_ids"] == b["selected_trajectory_ids"]
    assert a["export_hash"] == b["export_hash"]
    assert a["selected_manifest_hash"] == b["selected_manifest_hash"]


def test_shortfall_never_creates_accepted_smaller_export(tmp_path):
    config = setup(tmp_path, [native_row(i) for i in range(19)])
    with pytest.raises(ContractError, match="Only 19 trajectories survived; requested 20"):
        prepare_scalecua(config, tmp_path, tmp_path / "short", stage="overfit", renderer=FixtureRenderer(), fixture=True)
    assert not (tmp_path / "short/train.jsonl").exists()
    assert not (tmp_path / "short/train.jsonl.manifest.json").exists()
    assert load_config(tmp_path / "short/selected-trajectories.json")["selected_trajectories"] == 19


def test_main_requires_complete_pool_and_current_decision(tmp_path):
    config = setup(tmp_path, [native_row()])
    with pytest.raises(ContractError, match="all 745"):
        prepare_scalecua(config, tmp_path, tmp_path / "main", stage="general", renderer=FixtureRenderer(), fixture=True)
    assert not (tmp_path / "main").exists()


def test_direct_heldout_collision_filtered_and_parent_overlap_reported(tmp_path):
    parent = "030eeff7-b492-4218-b312-701ec99ee0cc"
    derived = "scalecua_osworld_train_chrome_" + parent.replace("-", "_") + "_task_verify_0"
    config = setup(tmp_path, [native_row(0, task_id="heldout-exact"), native_row(1, task_id=derived)])
    heldout = tmp_path / "heldout.json"
    heldout.write_text(canonical_json({"benchmark": "Lite.OSWorld", "status": "PARTIAL",
                                      "task_ids": ["heldout-exact"], "parent_ids": [parent]}))
    config["heldout_manifest"] = str(heldout)
    result = prepare_scalecua(config, tmp_path, tmp_path / "overlap", renderer=FixtureRenderer(), fixture=True)
    assert result["leakage_status"] == "known_parent_overlap"
    assert source_parent_id(derived) == parent
    selection = load_config(tmp_path / "overlap/selected-trajectories.json")
    assert selection["filtered_counts"]["direct_heldout_task_collision"] == 1


def test_duplicate_trajectory_content_cannot_fill_quota(tmp_path):
    row = native_row()
    config = setup(tmp_path, [copy.deepcopy(row) for _ in range(20)])
    with pytest.raises(ContractError, match="Only 1 trajectories survived"):
        prepare_scalecua(config, tmp_path, tmp_path / "dupe", stage="overfit", renderer=FixtureRenderer(), fixture=True)
    selection = load_config(tmp_path / "dupe/selected-trajectories.json")
    assert selection["filtered_counts"]["conversion:duplicate_trajectory_content"] == 19


def inventory(tmp_path, count=328, **changes):
    value = {"benchmark": "Lite.OSWorld", "status": "FROZEN", "task_count": count,
             "task_ids": [f"heldout-{i}" for i in range(count)], "task_revision": "a" * 40,
             "comparison_strict": False, "protocol_decision_ref": "fixture-reviewed-decision",
             "comparison_mismatch_reason": "Current 328 inventory differs from published 332", **changes}
    path = tmp_path / "heldout.json"
    path.write_text(canonical_json(value))
    return path


def test_explicit_reviewed_328_alternative_is_allowed(tmp_path):
    path = inventory(tmp_path)
    heldout = _heldout({"heldout_manifest": str(path)})
    _validate_general_protocol(heldout, "documented_external_reference_mismatch", "fixture-family-decision")
    assert heldout["hash"] == hash_file(path)


@pytest.mark.parametrize("changes", [
    {"comparison_strict": True}, {"protocol_decision_ref": " "},
    {"comparison_mismatch_reason": None}, {"task_count": 332},
    {"task_revision": None}, {"status": "PARTIAL"}])
def test_unreviewed_or_inconsistent_alternative_cannot_start_general(tmp_path, changes):
    path = inventory(tmp_path, **changes)
    with pytest.raises(ContractError):
        _validate_general_protocol(_heldout({"heldout_manifest": str(path)}), "reject", "fixture-family-decision")


def test_strict_paper_inventory_requires_332_and_family_decision(tmp_path):
    path = inventory(tmp_path, count=332, comparison_strict=True,
                     comparison_mismatch_reason=None, protocol_decision_ref=None)
    heldout = _heldout({"heldout_manifest": str(path)})
    _validate_general_protocol(heldout, "reject", "fixture-family-decision")
    with pytest.raises(ContractError, match="family"):
        _validate_general_protocol(heldout, "diagnostic_only", None)


def test_alternative_evaluation_decision_is_retained_in_export(tmp_path):
    config = setup(tmp_path, [native_row()])
    config["heldout_manifest"] = str(inventory(tmp_path))
    result = prepare_scalecua(config, tmp_path, tmp_path / "alternative", renderer=FixtureRenderer(), fixture=True)
    assert result["evaluation_protocol"]["task_count"] == 328
    assert result["evaluation_protocol"]["comparison_strict"] is False
    assert "Current 328 inventory differs from published 332" in result["mismatches"]
    assert result["heldout_manifest_hash"] == hash_file(config["heldout_manifest"])


def test_evaluation_task_itself_is_a_protected_parent(tmp_path):
    parent = "030eeff7-b492-4218-b312-701ec99ee0cc"
    derived = "scalecua_osworld_train_chrome_" + parent.replace("-", "_") + "_task_verify_0"
    config = setup(tmp_path, [native_row(0, task_id=derived), native_row(1)])
    path = inventory(tmp_path, count=1, task_ids=[parent])
    config.update(heldout_manifest=str(path), family_overlap_policy="reject")
    prepare_scalecua(config, tmp_path, tmp_path / "reject-parent", renderer=FixtureRenderer(), fixture=True)
    selection = load_config(tmp_path / "reject-parent/selected-trajectories.json")
    assert selection["filtered_counts"]["heldout_parent_collision"] == 1
    assert selection["selected"][0]["task_id"] == "task-1"


def test_manifest_pilot_records_drops_without_substitute_rows(tmp_path):
    config = setup(tmp_path, [native_row(i) for i in range(4)])
    source = tmp_path / "muse-manifest.json"
    shard = SHARD_PREFIX + "shard-00000-of-00745.parquet"
    source.write_text(canonical_json({
        "source_revision": SOURCE_REVISION, "trajectories": 2,
        "selected": [{"shard": shard, "row": 3, "task_id": "task-3"},
                     {"shard": shard, "row": 1, "task_id": "task-1"}],
    }))
    output = tmp_path / "pilot"
    result = prepare_scalecua(config, tmp_path, output, stage="manifest_pilot",
                              renderer=FixtureRenderer(reject={"task-1"}), fixture=True,
                              selection_manifest=source)
    selection = load_config(output / "selected-trajectories.json")
    assert result["trajectory_count"] == 1
    assert [row["task_id"] for row in selection["selected"]] == ["task-3"]
    assert selection["input_selection_manifest_sha256"] == hash_file(source)
    assert selection["filtered_counts"] == {"conversion:fixture_conversion_failure": 1}
