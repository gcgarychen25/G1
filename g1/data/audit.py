"""Conservative source, lineage, image, and action audit for native LiteSamples."""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from collections import Counter
from pathlib import Path

from g1.contracts import ContractError, canonical_json, hash_config, hash_file, parse_json, read_jsonl, validate_record
from g1.evaluation.splits import validate_splits


def local_path(value: str, root: str | Path) -> Path:
    if not isinstance(value, str) or not value or "://" in value:
        raise ContractError("Artifact must be a staged local path")
    path = Path(value)
    return path.resolve() if path.is_absolute() else (Path(root) / path).resolve()


def load_native_row(record: dict, root: str | Path) -> tuple[dict, list[str], list[str]]:
    """Load one native JSON/JSONL/parquet row and decode images without fetching.

    Parquet images may be embedded bytes or local paths. Embedded image URIs in
    the manifest are `<trace_uri>#row=<n>&image=<i>`; external image URIs must
    match the raw row's path strings. `trace_hash` hashes the whole source file.
    """
    path = local_path(record["trace_uri"], root)
    if not path.is_file():
        raise ContractError("missing_trace")
    if hash_file(path) != record["trace_hash"]:
        raise ContractError("trace_hash_mismatch")
    row_index = record.get("trace_row", 0)
    if type(row_index) is not int or row_index < 0:
        raise ContractError("invalid_trace_row")
    if path.suffix == ".json":
        if row_index != 0:
            raise ContractError("JSON trace accepts only trace_row=0")
        raw = parse_json(path.read_text(encoding="utf-8"))
    elif path.suffix == ".jsonl":
        rows = read_jsonl(path)
        if row_index >= len(rows):
            raise ContractError("trace_row_out_of_range")
        raw = rows[row_index]
    elif path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ContractError("Parquet loading requires pyarrow") from None
        raw = None
        seen = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            if seen <= row_index < seen + batch.num_rows:
                raw = batch.slice(row_index - seen, 1).to_pylist()[0]
                break
            seen += batch.num_rows
        if raw is None:
            raise ContractError("trace_row_out_of_range")
    else:
        raise ContractError("Native traces must be .json, .jsonl, or .parquet")
    if not isinstance(raw, dict):
        raise ContractError("native_row_not_object")
    raw = dict(raw)
    for key in ("metadata", "messages", "images"):
        if isinstance(raw.get(key), str):
            raw[key] = parse_json(raw[key])
    images = raw.get("images")
    if not isinstance(images, list) or not images:
        raise ContractError("missing_images")
    from PIL import Image

    decoded, image_uris, hashes = [], [], []
    for index, image in enumerate(images):
        if isinstance(image, dict) and image.get("bytes") is not None:
            payload = image["bytes"]
            if not isinstance(payload, bytes):
                raise ContractError("embedded_image_must_be_bytes")
            uri = f"{record['trace_uri']}#row={row_index}&image={index}"
        else:
            uri = image.get("path") if isinstance(image, dict) else image
            image_path = local_path(uri, root)
            if not image_path.is_file():
                raise ContractError("missing_image")
            payload = image_path.read_bytes()
        try:
            with Image.open(io.BytesIO(payload)) as im:
                im.load()
                decoded.append(im.convert("RGB"))
        except Exception:
            raise ContractError("invalid_image") from None
        image_uris.append(uri)
        hashes.append(hashlib.sha256(payload).hexdigest())
    if image_uris != record["image_uris"]:
        raise ContractError("image_manifest_order_mismatch")
    if record.get("image_hashes") is not None and record["image_hashes"] != hashes:
        raise ContractError("image_hash_mismatch")
    raw["images"] = decoded
    validate_native_structure(raw)
    return raw, image_uris, hashes


def validate_native_structure(raw: dict) -> None:
    """Portable shape checks; full native action schemas run before export."""
    metadata = raw.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("metadata_kind") != "cua":
        raise ContractError("invalid_native_metadata")
    dims = metadata.get("dims")
    if not isinstance(dims, list) or len(dims) != 2 or dims[0] not in {"desktop", "browser", "mobile"}:
        raise ContractError("invalid_native_dims")
    messages = raw.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ContractError("missing_messages")
    supervised = False
    referenced = set()
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
            raise ContractError("invalid_message_role")
        content = message.get("content", [])
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    raise ContractError("invalid_content")
                if part.get("type") == "image":
                    index = part.get("index")
                    if type(index) is not int or not 0 <= index < len(raw["images"]):
                        raise ContractError("invalid_image_reference")
                    referenced.add(index)
        elif not isinstance(content, str):
            raise ContractError("invalid_content")
        if message["role"] != "assistant":
            continue
        calls = message.get("tool_calls", [])
        if not isinstance(calls, list):
            raise ContractError("malformed_tool_calls")
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("id"), str):
                raise ContractError("malformed_tool_call")
            function = call.get("function", {})
            if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not isinstance(function.get("arguments"), dict):
                raise ContractError("malformed_action_arguments")
            if function["name"] in {"computer", "mobile"}:
                actions = function["arguments"].get("actions")
                if not isinstance(actions, list) or not actions:
                    raise ContractError("malformed_action_batch")
                for action in actions:
                    if not isinstance(action, dict) or not isinstance(action.get("action"), str):
                        raise ContractError("malformed_action")
                    coordinate = action.get("coordinate")
                    if coordinate is not None and (not isinstance(coordinate, list) or len(coordinate) != 2 or any(type(v) is not int or not 0 <= v <= 1000 for v in coordinate)):
                        raise ContractError("invalid_normalized_coordinate")
            supervised = True
        if content:
            supervised = True
    if not referenced:
        raise ContractError("no_referenced_images")
    if not supervised:
        raise ContractError("no_assistant_supervision")


def normalized_instruction(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def instructions_overlap(a: str, b: str, threshold: float = 0.9) -> bool:
    a, b = normalized_instruction(a), normalized_instruction(b)
    if not a or not b:
        return False
    if a == b:
        return True
    aa, bb = set(a.split()), set(b.split())
    return len(aa & bb) / len(aa | bb) >= threshold


def frozen_exclusions(protocol: dict, tasks_path: str | Path, tasks: list[dict]) -> bool:
    validate_splits(tasks)
    if protocol.get("status") != "FROZEN" or protocol.get("task_manifest_hash") != hash_file(tasks_path):
        return False
    finals = set(protocol.get("final_task_ids", []))
    eligible = {r["task_id"] for r in tasks if r["split"] == "final" and not r["exclusion_reason"] and r["family_id"] is not None and r["parent_ids"] is not None and r["task_hash"] is not None}
    return bool(finals) and finals <= eligible


def audit_manifest(manifest_path, tasks_path, protocol, *, root=".", allowed_licenses=(), native_validator=None, near_duplicate_threshold=0.9):
    """Audit every row, retaining quarantine reasons instead of dropping rows.

    All dev/final records are protected, including operationally excluded ones.
    Connected ancestry is checked transitively across the entire input pool.
    """
    if not 0 < near_duplicate_threshold <= 1:
        raise ContractError("near_duplicate_threshold must be in (0,1]")
    rows = read_jsonl(manifest_path, "train")
    tasks = read_jsonl(tasks_path, "task")
    frozen = frozen_exclusions(protocol, tasks_path, tasks)
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    def union(a,b):
        parent[find(a)] = find(b)
    for row in tasks + rows:
        if row.get("task_id") is None:
            continue
        node = "task:" + row["task_id"]
        find(node)
        if row.get("family_id"):
            union(node, "family:" + row["family_id"])
        for ancestor in row.get("parent_ids") or []:
            union(node, "task:" + ancestor)
    protected = {find("task:" + r["task_id"]) for r in tasks if r["split"] in {"dev", "final"}}
    protected_tasks = [r for r in tasks if r["split"] in {"dev", "final"}]
    protected_instructions = [r["instruction"] for r in protected_tasks if isinstance(r.get("instruction"), str) and r["instruction"].strip()]
    instructions_complete = len(protected_instructions) == len(protected_tasks)
    duplicates = Counter((r.get("trace_hash"), r.get("trace_row", 0)) for r in rows)
    decisions = []
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        reasons = []
        source_labels = (row.get("source_uri"), row.get("source_origin_uri"))
        if any(isinstance(label, str) and "osworld" in label.casefold() for label in source_labels):
            reasons.append("evaluation_source_denied")
        if row["exclusion_reason"]:
            reasons.append("source_exclusion")
        if not row["source_revision"] or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", row["source_revision"]):
            reasons.append("unpinned_source_revision")
        if not row["license"] or row["license"] not in allowed_licenses or not row.get("license_review_evidence"):
            reasons.append("unapproved_license")
        if row["task_id"] is None or row["family_id"] is None or row["parent_ids"] is None or not row.get("lineage_review_evidence"):
            reasons.append("unknown_lineage")
        if row.get("source_split") != "train":
            reasons.append("nontraining_source_split")
        if row.get("data_kind") not in {"grounding", "workflow"}:
            reasons.append("unknown_data_kind")
        if row["task_id"] is not None and find("task:" + row["task_id"]) in protected:
            reasons.append("protected_task_lineage")
        instruction = row.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            reasons.append("missing_instruction_for_overlap_check")
        elif any(instructions_overlap(instruction, other, near_duplicate_threshold) for other in protected_instructions):
            reasons.append("near_duplicate_protected_instruction")
        if row["verification_status"] not in {"verified_success", "human_demonstration", "grounding_annotation"}:
            reasons.append("unverified_supervision")
        if row["verification_status"] == "verified_success" and (row["reward"] is None or row["reward"] <= 0):
            reasons.append("success_without_positive_reward")
        if row["verification_status"] == "grounding_annotation" and row.get("data_kind") != "grounding":
            reasons.append("grounding_status_on_workflow")
        if duplicates[(row.get("trace_hash"), row.get("trace_row", 0))] > 1:
            reasons.append("duplicate_trace_row")
        image_hashes = []
        native_checked = False
        try:
            raw, _, image_hashes = load_native_row(row, root)
            original_source = raw["metadata"].get("others", {}).get("source")
            if isinstance(original_source, str) and "osworld" in original_source.casefold():
                reasons.append("evaluation_source_denied")
            user_text = []
            for message in raw["messages"]:
                if message.get("role") != "user":
                    continue
                content = message.get("content")
                if isinstance(content, str):
                    user_text.append(content)
                elif isinstance(content, list):
                    user_text.extend(part["text"] for part in content if part.get("type") == "text" and isinstance(part.get("text"), str))
            native_instruction = " ".join(user_text)
            if instruction and normalized_instruction(instruction) not in normalized_instruction(native_instruction):
                reasons.append("instruction_trace_mismatch")
            native_kind = "workflow" if raw["metadata"]["dims"][1] == "use" else "grounding" if raw["metadata"]["dims"][1].startswith("grounding.") else None
            if row.get("data_kind") != native_kind:
                reasons.append("data_kind_trace_mismatch")
            if native_validator is not None:
                native_validator(raw)
                native_checked = True
        except (ContractError, OSError, ValueError, TypeError, KeyError) as exc:
            # Store an error class/code, never arbitrary source payloads.
            reasons.append(str(exc) if isinstance(exc, ContractError) else f"native_validation_{type(exc).__name__}")
        if not frozen:
            reasons.append("exclusions_not_frozen")
        if not instructions_complete:
            reasons.append("protected_instructions_incomplete")
        decisions.append({"sample_id": row["sample_id"], "eligible": not reasons,
                          "accepted": not reasons and native_checked,
                          "reasons": sorted(set(reasons)), "image_hashes": image_hashes,
                          "native_validated": native_checked})
    return {"schema_version": 1, "accepted": bool(rows) and all(r["accepted"] for r in decisions),
            "data_manifest_hash": hash_file(manifest_path), "task_manifest_hash": hash_file(tasks_path),
            "protocol_hash": hash_config(protocol), "exclusions_frozen": frozen,
            "sample_count": len(rows), "accepted_count": sum(r["accepted"] for r in decisions),
            "eligible_count": sum(r["eligible"] for r in decisions),
            "quarantined_count": sum(not r["eligible"] for r in decisions),
            "protected_instructions_complete": instructions_complete,
            "native_validated": bool(rows) and all(r["native_validated"] for r in decisions),
            "decisions": decisions,
            "limitations": ["Lineage review cannot prove absence from base-model pretraining.",
                            "Normalized instruction overlap is a heuristic, not a leakage-free guarantee.",
                            "Positive reward does not establish demonstration quality; manual review remains required."]}
