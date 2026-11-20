"""Deterministic audited LiteSample -> model-ready JSONL export."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from g1.contracts import ContractError, canonical_json, hash_config, hash_file, read_jsonl, write_json
from .audit import audit_manifest, load_native_row


def select_mixture(rows, *, seed=20261025, max_trajectories=256, grounding_fraction=0.5):
    if type(max_trajectories) is not int or max_trajectories < 2:
        raise ContractError("Mixed export requires max_trajectories >= 2")
    if not 0 < grounding_fraction < 1:
        raise ContractError("grounding_fraction must be in (0,1)")
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ContractError("Duplicate sample_id")
    rank = lambda row: hashlib.sha256(f"g1-mixture-v1\0{seed}\0{row['sample_id']}".encode()).hexdigest()
    grounding = sorted((r for r in rows if r["data_kind"] == "grounding"), key=rank)
    workflow = sorted((r for r in rows if r["data_kind"] == "workflow"), key=rank)
    if not grounding or not workflow:
        raise ContractError("Mixed export needs accepted grounding and workflow trajectories")
    # Preserve the declared ratio; do not fill a missing cohort with the other.
    total = min(max_trajectories, int(len(grounding) / grounding_fraction), int(len(workflow) / (1 - grounding_fraction)))
    n_grounding = max(1, min(total - 1, round(total * grounding_fraction)))
    n_workflow = total - n_grounding
    return sorted(grounding[:n_grounding] + workflow[:n_workflow], key=rank)


def export_sft(manifest_path, tasks_path, protocol, output, renderer, *, root=".", allowed_licenses=(), seed=20261025, max_trajectories=256, grounding_fraction=0.5, synthetic=False):
    """Export only accepted rows; fixtures must explicitly set synthetic=True.

    Native errors fail the export instead of silently dropping hard examples.
    A sidecar is created last and certifies the exact completed output bytes.
    """
    audit = audit_manifest(manifest_path, tasks_path, protocol, root=root,
                           allowed_licenses=allowed_licenses,
                           native_validator=getattr(renderer, "validate", None))
    accepted_ids = {row["sample_id"] for row in audit["decisions"] if row["eligible"] if synthetic or row["accepted"]}
    all_rows = read_jsonl(manifest_path, "train")
    eligible = [row for row in all_rows if row["sample_id"] in accepted_ids]
    if not synthetic and not getattr(renderer, "is_native", False):
        raise ContractError("Accepted export requires the real pinned native renderer")
    if not eligible:
        raise ContractError("No accepted training rows; resolve audit quarantine before export")
    selected = select_mixture(eligible, seed=seed, max_trajectories=max_trajectories, grounding_fraction=grounding_fraction)
    output = Path(output)
    sidecar = output.with_suffix(output.suffix + ".manifest.json")
    audit_path = output.with_suffix(output.suffix + ".audit.json")
    if output.exists() or sidecar.exists() or audit_path.exists():
        raise FileExistsError("Export paths already exist; choose a new immutable output")
    rows = []
    image_bytes = {}
    for record in selected:
        raw, _, source_hashes = load_native_row(record, root)
        if raw["metadata"].get("others", {}).get("truncated") is True:
            raise ContractError("Truncated trajectories require an explicit later recipe")
        for step_index, step in enumerate(renderer.render(raw)):
            paths, hashes = [], []
            for image in step["images"]:
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                payload = buffer.getvalue()
                digest = hashlib.sha256(payload).hexdigest()
                name = f"images/{digest}.png"
                image_bytes[name] = payload
                paths.append(name)
                hashes.append(digest)
            if not step["prompt"] or not step["response"] or not paths:
                raise ContractError("Rendered step lacks prompt, supervision, or images")
            rows.append({"sample_id": f"{record['sample_id']}:step:{step_index}",
                         "prompt": step["prompt"], "response": step["response"],
                         "image_paths": paths, "image_hashes": hashes,
                         "trajectory_id": record["sample_id"], "step_index": step_index,
                         "source_uri": record["source_uri"], "source_revision": record["source_revision"],
                         "source_trace_hash": record["trace_hash"], "source_image_hashes": source_hashes,
                         "data_kind": record["data_kind"],
                         "supervised_tokens": step.get("supervised_tokens"), "prompt_tokens": step.get("prompt_tokens"),
                         **{key: step[key] for key in ("response_tokens", "tokenization") if key in step}})
    if not rows:
        raise ContractError("Export has no supervised steps")
    output.parent.mkdir(parents=True, exist_ok=True)
    for relative, payload in sorted(image_bytes.items()):
        image_path = output.parent / relative
        image_path.parent.mkdir(exist_ok=True)
        if image_path.exists():
            if image_path.read_bytes() != payload:
                raise ContractError("Content-addressed image collision")
        else:
            with image_path.open("xb") as target:
                target.write(payload)
    with output.open("x", encoding="utf-8") as target:
        for row in rows:
            target.write(canonical_json(row) + "\n")
    write_json(audit_path, audit)
    native = bool(getattr(renderer, "is_native", False))
    count = lambda key: sum(r[key] for r in rows) if all(type(r[key]) is int for r in rows) else None
    sidecar_record = {
        "schema_version": 1, "accepted": native and not synthetic and audit["exclusions_frozen"],
        "synthetic": synthetic, "native_renderer": native,
        "data_manifest_hash": audit["data_manifest_hash"], "task_manifest_hash": audit["task_manifest_hash"],
        "protocol_hash": audit["protocol_hash"], "audit_hash": hash_file(audit_path),
        "processor_revision": getattr(renderer, "processor_revision", None),
        "processor_files": getattr(renderer, "processor_files", {}),
        "adapter_config_hash": getattr(renderer, "adapter_config_hash", None),
        "cua_revision": getattr(renderer, "cua_revision", None),
        "export_hash": hash_file(output), "sample_count": len(rows), "trajectory_count": len(selected),
        "image_count": sum(len(r["image_paths"]) for r in rows), "unique_image_count": len(image_bytes),
        "supervised_tokens": count("supervised_tokens"), "prompt_tokens": count("prompt_tokens"),
        "seed": seed, "grounding_fraction": grounding_fraction,
        "selected_trajectory_ids": [r["sample_id"] for r in selected],
        "cohort_trajectory_counts": {kind: sum(r["data_kind"] == kind for r in selected) for kind in ("grounding", "workflow")},
        "quarantined_input_count": audit["quarantined_count"],
    }
    write_json(sidecar, sidecar_record)
    return sidecar_record
