#!/usr/bin/env python3
"""Audit template, token, label, image, and length invariants on an SFT export."""
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from g1.contracts import ContractError, hash_file, load_config, write_json
from g1.training.data import ActionCollator

PROCESSOR_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")


def _percentile(values, probability):
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def _read_rows(export):
    rows = []
    with export.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ContractError("Export is empty")
    sample_ids = [row.get("sample_id") for row in rows]
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids):
        raise ContractError("Export row is missing sample_id")
    if len(set(sample_ids)) != len(sample_ids):
        raise ContractError("Export has duplicate sample_id values")
    return rows


def _resolve_sample_images(export, rows):
    resolved_rows = []
    for row in rows:
        paths, hashes = row.get("image_paths"), row.get("image_hashes")
        if not isinstance(paths, list) or not paths or not isinstance(hashes, list) or len(paths) != len(hashes):
            raise ContractError("Sampled export row has invalid image paths/hashes")
        resolved = []
        for image_path, digest in zip(paths, hashes):
            image = Path(image_path)
            if not image.is_absolute():
                image = export.parent / image
            if not image.is_file() or hash_file(image) != digest:
                raise ContractError("Sampled export image is missing or its hash changed")
            resolved.append(str(image.resolve()))
        resolved_rows.append({**row, "image_paths": resolved})
    return resolved_rows


def _length_stats(rows, max_length):
    totals = [row["prompt_tokens"] + row["supervised_tokens"] for row in rows]
    return {"count": len(totals), "min": min(totals), "p50": _percentile(totals, 0.50),
            "p95": _percentile(totals, 0.95), "p99": _percentile(totals, 0.99),
            "max": max(totals), "max_length": max_length,
            "over_limit": sum(total > max_length for total in totals)}


def _rejections(export_path):
    path = export_path.parent / "conversion-decisions.jsonl"
    if not path.is_file():
        return {"available": False, "rejected": 0, "reasons": {}}
    rejected = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "rejected":
            rejected.append(row)
    return {"available": True, "rejected": len(rejected),
            "reasons": dict(sorted(Counter(row.get("reason", "unknown") for row in rejected).items())),
            "trajectory_ids": [row.get("trajectory_id") for row in rejected]}


def _audit_sample(row, batch, processor, metadata, max_length, expect_one_image):
    tokenizer = processor.tokenizer
    labels = batch["labels"][0].tolist()
    prompt_tokens = row.get("prompt_tokens")
    supervised_tokens = row.get("supervised_tokens")
    response_tokens = row.get("response_tokens")
    if type(prompt_tokens) is not int or type(supervised_tokens) is not int or not isinstance(response_tokens, list):
        raise ContractError("Native row is missing prompt/supervised/response token fields")
    eos_token_id = tokenizer.eos_token_id
    eos_positions = [index for index, token in enumerate(response_tokens) if token == eos_token_id]
    trailing = response_tokens[eos_positions[-1] + 1:] if eos_positions else []
    trailing_text = tokenizer.decode(trailing, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False) if trailing else ""
    response_roundtrip = tokenizer.decode(response_tokens, skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False) == row["response"]
    thinking_expected = bool(metadata.get("protocol", {}).get("student_thinking_mode"))
    checks = {
        "input_ids_match_labels": batch["input_ids"].shape[-1] == len(labels),
        "attention_covers_sequence": int(batch["attention_mask"].sum().item()) == len(labels),
        "prompt_masked": labels[:prompt_tokens] == [-100] * prompt_tokens,
        "response_supervised": labels[prompt_tokens:] == response_tokens,
        "response_tokens_roundtrip": response_roundtrip,
        "supervised_count_matches": sum(token != -100 for token in labels) == supervised_tokens,
        "prompt_has_chatml_start": "<|im_start|>" in row["prompt"],
        "prompt_has_chatml_end": "<|im_end|>" in row["prompt"],
        "thinking_marker_present": (not thinking_expected) or "<think" in row["prompt"],
        "response_ends_with_stop": row["response"].rstrip().endswith("<|im_end|>"),
        "stop_token_in_response": bool(eos_positions),
        "stop_token_supervised": eos_token_id in labels[prompt_tokens:],
        "stop_token_at_boundary": bool(eos_positions) and not trailing_text.strip(),
        "images_aligned": len(row["image_paths"]) == len(row.get("image_indices") or []),
        "one_image": (not expect_one_image) or len(row["image_paths"]) == 1,
        "length_within_limit": prompt_tokens + supervised_tokens <= max_length,
    }
    return {"sample_id": row["sample_id"], "prompt_tokens": prompt_tokens,
            "supervised_tokens": supervised_tokens, "total_tokens": prompt_tokens + supervised_tokens,
            "eos_token_id": eos_token_id, "checks": checks, "passed": all(checks.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True)
    parser.add_argument("--export-metadata", required=True)
    parser.add_argument("--model-path", default="Qwen3.5-4B")
    parser.add_argument("--model-revision", default="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--expect-one-image", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    try:
        export = Path(args.export)
        metadata = load_config(args.export_metadata)
        if metadata.get("export_hash") != hash_file(export):
            raise ContractError("Export hash differs from its sidecar")
        rows = _read_rows(export)
        if metadata.get("sample_count") is not None and metadata["sample_count"] != len(rows):
            raise ContractError("Export sample count differs from its sidecar")
        sampled_rows = _resolve_sample_images(export, [{**row} for row in rows[:args.samples]])
        processor_path = Path(args.model_path)
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(
            processor_path, revision=args.model_revision, local_files_only=True, trust_remote_code=False)
        collator = ActionCollator(processor, args.max_length)
        samples = [_audit_sample(row, collator([row]), processor, metadata, args.max_length, args.expect_one_image)
                   for row in sampled_rows]
        recorded = metadata.get("processor_files")
        processor_files = {name: hash_file(processor_path / name) for name in PROCESSOR_FILES
                           if (processor_path / name).is_file()}
        processor_files_match = None if not isinstance(recorded, dict) else recorded == processor_files
        length_stats = _length_stats(rows, args.max_length)
        rejections = _rejections(export)
        status = "PASS" if (all(sample["passed"] for sample in samples)
                            and length_stats["over_limit"] == 0
                            and processor_files_match is not False) else "BLOCKED"
        report = {"schema_version": 1, "status": status, "export_path": str(export),
                  "export_hash": hash_file(export), "samples_checked": len(samples),
                  "samples": samples, "length_stats": length_stats,
                  "processor_files": processor_files, "processor_files_match": processor_files_match,
                  "rejections": rejections}
        if args.output:
            write_json(args.output, report)
        print(json.dumps({"status": status, "samples": len(samples),
                          "length_stats": length_stats, "processor_files_match": processor_files_match,
                          "rejections": rejections["rejected"]}, sort_keys=True))
        return 0 if status == "PASS" else 2
    except (ContractError, OSError, ImportError, ValueError) as exc:
        print(f"audit_sft_chain: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
