#!/usr/bin/env python3
"""Generate declared synthetic diagnostics for real G0 CUDA compatibility only."""
import argparse
import hashlib
import io
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1.contracts import canonical_json, hash_config, hash_file, load_config, write_json
from g1.data.native import NativeRenderer


def prepare(config, output):
    from PIL import Image, ImageDraw
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new diagnostic output directory")
    renderer = NativeRenderer(config)
    raw_rows, examples = [], []
    output.mkdir(parents=True)
    for index, color in enumerate(("red", "blue")):
        image = Image.new("RGB", (128, 128), "white")
        ImageDraw.Draw(image).rectangle((48, 48, 80, 80), fill=color)
        image.save(output / f"source-{index}.png")
        raw = {"metadata": {"metadata_kind": "cua", "dims": ["desktop", "grounding.action" if index == 0 else "use"],
                            "extra_tool_schemas": [], "valid_actions": None,
                            "others": {"source": "g1://synthetic-compatibility-v1", "id": f"diagnostic-{index}"}},
               "images": [image], "messages": [
                   {"role": "user", "content": [{"type": "image", "index": 0}, {"type": "text", "text": f"Click the {color} square."}]},
                   {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function", "function": {
                       "name": "computer", "arguments": {"actions": [{"action": "click", "coordinate": [500, 500]}]}}}]}]}
        raw_rows.append({**raw, "images": [f"source-{index}.png"]})
        for step_index, step in enumerate(renderer.render(raw)):
            paths, hashes = [], []
            for frame in step["images"]:
                buffer = io.BytesIO()
                frame.save(buffer, format="PNG")
                digest = hashlib.sha256(buffer.getvalue()).hexdigest()
                target = output / f"{digest}.png"
                if not target.exists():
                    target.write_bytes(buffer.getvalue())
                paths.append(target.name)
                hashes.append(digest)
            examples.append({"sample_id": f"synthetic:{index}:step:{step_index}", "prompt": step["prompt"],
                             "response": step["response"], "image_paths": paths, "image_hashes": hashes,
                             "supervised_tokens": step["supervised_tokens"], "input_kind": "synthetic_compatibility"})
    source = output / "source.jsonl"
    source.write_text(''.join(canonical_json(row)+'\n' for row in raw_rows))
    exported = output / "train.jsonl"
    exported.write_text(''.join(canonical_json(row)+'\n' for row in examples))
    metadata = {"schema_version": 1, "input_kind": "synthetic_compatibility", "synthetic_input": True,
                "accepted": False, "training_eligible": False, "eligible_for_candidate": False, "native_renderer": True,
                "purpose": "Processor/masking/optimizer/save-reload diagnostic only; not an SFT corpus or benchmark result",
                "data_manifest_hash": hash_file(source), "export_hash": hash_file(exported),
                "sample_count": len(examples), "processor_revision": renderer.processor_revision,
                "processor_files": renderer.processor_files, "adapter_config_hash": renderer.adapter_config_hash,
                "cua_revision": renderer.cua_revision, "protocol_hash": None,
                "generator_hash": hash_file(__file__)}
    write_json(output / "train.jsonl.manifest.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data/recipe.json")
    parser.add_argument("--output", default="artifacts/g0-compatibility")
    args = parser.parse_args()
    result = prepare(load_config(args.config)["renderer"], args.output)
    print(canonical_json(result))

if __name__ == "__main__":
    main()
