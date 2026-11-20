"""Opt-in source/processor integration, never evidence of real training data."""

import os
import json
import io
from dataclasses import replace
from pathlib import Path

import pytest

from g1.contracts import load_config
from g1.data import export_sft

pytestmark = pytest.mark.skipif(os.environ.get("G1_RUN_NATIVE_TESTS") != "1", reason="requires pinned CUA checkout and local real Qwen processor")


def test_native_adapter_real_processor_and_training_collator(data_case):
    from g1.data.native import NativeRenderer
    from g1.training.data import ActionCollator, load_examples

    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs/data/recipe.json")["renderer"]
    config["cua_checkout"] = str(root / config["cua_checkout"])
    config["processor_path"] = str(root / config["processor_path"])
    renderer = NativeRenderer(config)
    output = data_case["root"] / "native" / "train.jsonl"
    result = export_sft(data_case["manifest"], data_case["tasks_path"], data_case["protocol"],
                        output, renderer, root=data_case["root"], allowed_licenses=["CC0-1.0"], synthetic=True)
    assert result["accepted"] is False
    assert result["native_renderer"] is True
    assert result["supervised_tokens"] > 0
    examples = load_examples(output)
    collator = ActionCollator(renderer.processor)
    for example in examples:
        batch = collator([example])
        assert int((batch["labels"] != -100).sum()) == example["supervised_tokens"]
        assert batch["pixel_values"].numel() > 0
    assert collator.supervised_tokens == result["supervised_tokens"]


def renderer_config(mode="reasoning", *, small_fixture=False):
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / f"configs/data/renderer.paper-{mode}.json")
    config["cua_checkout"] = str(root / config["cua_checkout"])
    config["processor_path"] = str(root / config["processor_path"])
    if small_fixture:
        config.pop("expected_image_size")
    return config


def two_turn_row():
    from PIL import Image
    return {
        "metadata": {"metadata_kind": "cua", "dims": ["desktop", "use"],
                     "extra_tool_schemas": [], "valid_actions": None, "others": {}},
        "images": [Image.new("RGB", (128, 128), color) for color in ("red", "blue")],
        "messages": [
            {"role": "user", "content": [{"type": "image", "index": 0}, {"type": "text", "text": "Click both squares."}]},
            {"role": "assistant", "reasoning_content": "First public teacher explanation.",
             "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "computer", "arguments": {"actions": [{"action": "click", "coordinate": [500, 500]}]}}}]},
            {"role": "tool", "tool_call_id": "call_0", "content": [{"type": "image", "index": 1}, {"type": "text", "text": "First click completed."}]},
            {"role": "assistant", "reasoning_content": "Second public teacher explanation.",
             "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "computer", "arguments": {"actions": [{"action": "click", "coordinate": [250, 750]}]}}}]},
        ]}


def test_native_reasoning_full_history_latest_image_and_masks(tmp_path):
    from g1.data.native import NativeRenderer
    from g1.training.data import ActionCollator

    row = two_turn_row()
    renderer = NativeRenderer(renderer_config(small_fixture=True))
    steps = renderer.render(row)
    assert [s["image_indices"] for s in steps] == [[0], [1]]
    assert row["messages"][1]["reasoning_content"] in steps[0]["response"]
    assert row["messages"][1]["reasoning_content"] in steps[1]["prompt"]
    assert "First click completed." in steps[1]["prompt"]
    assert row["messages"][3]["reasoning_content"] not in steps[0]["prompt"] + steps[0]["response"]
    assert "<function=computer_use>" in steps[0]["response"]
    assert all(s["prompt"].count("<|image_pad|>") == 1 for s in steps)
    collator = ActionCollator(renderer.processor, max_length=32768)
    for i, step in enumerate(steps):
        path = tmp_path / f"{i}.png"
        step["images"][0].save(path)
        batch = collator([{**step, "image_paths": [str(path)]}])
        labels = batch["labels"][0]
        assert bool((labels[:step["prompt_tokens"]] == -100).all())
        assert int((labels != -100).sum()) == step["supervised_tokens"]
    action_renderer = NativeRenderer(renderer_config("action-only", small_fixture=True))
    action_steps = action_renderer.render(row)
    for s in action_steps:
        assert "public teacher explanation" not in s["prompt"] + s["response"]
        assert s["student_thinking"] is False and s["teacher_reasoning"] == "omit"
    assert row["messages"][1]["reasoning_content"]  # upstream strip must not mutate the source.


def test_future_image_and_silent_reasoning_loss_fail_closed(monkeypatch):
    from g1.contracts import ContractError
    from g1.data.native import NativeRenderer
    renderer = NativeRenderer(renderer_config(small_fixture=True))
    tokenize = renderer._tokenize
    monkeypatch.setattr(renderer, "_tokenize", lambda *args: replace(tokenize(*args), image_indices=(1,)))
    with pytest.raises(ContractError, match="future_observation_image_leak"):
        renderer.render(two_turn_row())
    monkeypatch.setattr(renderer, "_tokenize", tokenize)
    row = two_turn_row()
    for msg in row["messages"]:
        msg.pop("reasoning_content", None)
    with pytest.raises(ContractError, match="teacher_reasoning_requested_but_unavailable"):
        renderer.render(row)
    renderer.config["student_thinking"] = False
    with pytest.raises(ContractError, match="disagrees"):
        renderer.render(two_turn_row())
    renderer.config["student_thinking"] = True
    renderer.config["expected_image_size"] = [1920, 1080]
    with pytest.raises(ContractError, match="resolution_mismatch"):
        renderer.render(two_turn_row())
    renderer.config.pop("expected_image_size")
    renderer.config["agent_kwargs"]["protocol_kwargs"]["history_n"] = 1
    with pytest.raises(ContractError, match="full_history_window"):
        renderer.render(two_turn_row())


def test_actual_released_gpt55_row_reasoning_and_resolution(tmp_path):
    from g1.contracts import hash_file
    from g1.data.native import NativeRenderer
    from g1.training.data import ActionCollator
    from PIL import Image
    import pyarrow.parquet as pq

    source = os.environ.get("G1_SOURCE_SHARD")
    if not source:
        pytest.skip("set G1_SOURCE_SHARD to verified shard-00000-of-00745.parquet")
    assert hash_file(source) == "471d291c8321e334d934f3945d18b2918ea47df70cc516fdb81fb093760ee0ac"
    raw = pq.ParquetFile(source).read_row_group(0).slice(0, 1).to_pylist()[0]
    row = {"metadata": json.loads(raw["metadata"]), "messages": json.loads(raw["messages"]),
           "images": [Image.open(io.BytesIO(i["bytes"])).convert("RGB") for i in raw["images"]]}
    assert row["metadata"]["others"]["episode_return"] == 1.0
    assert not row["metadata"]["others"].get("exclude_reason")
    renderer = NativeRenderer(renderer_config())
    steps = renderer.render(row)
    assert len(steps) == 3
    assert [s["image_indices"] for s in steps] == [[0], [1], [2]]
    assert all(s["source_image_sizes"] == [[1920, 1080]] for s in steps)
    assert all(s["processed_image_sizes"] == [[1920, 1088]] for s in steps)
    assert steps[0]["reasoning_characters"] > 0
    assert steps[1]["reasoning_characters"] > 0
    assert steps[2]["reasoning_characters"] == 0  # source terminal Done. has no explanation
    collator = ActionCollator(renderer.processor, max_length=32768)
    for index, step in enumerate(steps):
        image_path = tmp_path / f"processed-{index}.png"
        step["images"][0].save(image_path)
        batch = collator([{**step, "image_paths": [str(image_path)]}])
        labels = batch["labels"][0].tolist()
        assert labels == [-100] * step["prompt_tokens"] + step["response_tokens"]
        assert sum(value != -100 for value in labels) == step["supervised_tokens"]
    if report_path := os.environ.get("G1_SOURCE_RENDER_REPORT"):
        report = {"source_shard_sha256": hash_file(source), "source_row": 0,
                  "task_id": row["metadata"]["others"]["task_id"],
                  "processor_revision": renderer.processor_revision,
                  "cua_revision": renderer.cua_revision,
                  "adapter_config_hash": renderer.adapter_config_hash,
                  "training_collator_checked": True,
                  "model_forward_performed": False,
                  "steps": [{k: v for k, v in s.items() if k != "images"} for s in steps]}
        Path(report_path).write_text(json.dumps(report, indent=2) + "\n")
