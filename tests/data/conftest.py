import json

import pytest
from PIL import Image, ImageDraw

from g1.contracts import hash_file


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


@pytest.fixture
def data_case(tmp_path):
    rows = []
    for index, kind in enumerate(("grounding", "workflow")):
        image_path = tmp_path / f"screen-{index}.png"
        image = Image.new("RGB", (128, 128), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((48, 48, 80, 80), fill=("red", "blue")[index])
        image.save(image_path)
        instruction = f"Click the {('red', 'blue')[index]} square."
        native = {
            "metadata": {"metadata_kind": "cua", "dims": ["desktop", "grounding.action" if kind == "grounding" else "use"],
                         "extra_tool_schemas": [], "valid_actions": None, "others": {"id": f"synthetic-{index}"}},
            "images": [image_path.name],
            "messages": [
                {"role": "user", "content": [{"type": "image", "index": 0}, {"type": "text", "text": instruction}]},
                {"role": "assistant", "tool_calls": [{"id": "call_0000", "type": "function", "function": {"name": "computer", "arguments": {"actions": [{"action": "click", "coordinate": [500, 500]}]}}}]}
            ]}
        trace = tmp_path / f"trace-{index}.json"
        trace.write_text(json.dumps(native))
        rows.append({"sample_id": f"synthetic-{index}", "source_uri": "synthetic:test-fixture", "source_revision": "a" * 40,
                     "license": "CC0-1.0", "teacher_id": None, "task_id": f"train-{index}",
                     "family_id": f"train-family-{index}", "parent_ids": [], "trace_uri": trace.name,
                     "trace_hash": hash_file(trace), "image_uris": [image_path.name],
                     "verification_status": "grounding_annotation" if kind == "grounding" else "human_demonstration",
                     "reward": None, "exclusion_reason": None, "source_split": "train", "data_kind": kind,
                     "instruction": instruction, "license_review_evidence": "synthetic-fixture-license",
                     "lineage_review_evidence": "synthetic-fixture-lineage"})
    manifest = tmp_path / "train.jsonl"
    tasks_path = tmp_path / "tasks.jsonl"
    tasks = [{"task_id": "protected-final", "source": "synthetic:test-fixture", "source_revision": "b" * 40,
              "split": "final", "application": "test", "family_id": "protected-family", "parent_ids": [],
              "task_hash": "c" * 64, "exclusion_reason": None, "instruction": "Open the settings menu."}]
    write_jsonl(manifest, rows)
    write_jsonl(tasks_path, tasks)
    protocol = {"status": "FROZEN", "task_manifest_hash": hash_file(tasks_path), "final_task_ids": ["protected-final"]}
    return {"root": tmp_path, "rows": rows, "tasks": tasks, "manifest": manifest, "tasks_path": tasks_path,
            "protocol": protocol, "write": write_jsonl}
