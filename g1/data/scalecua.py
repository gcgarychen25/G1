"""Exact Lite.ScaleCUA GPT-5.5 selection around the existing native renderer.

Source ordering and NumPy permutation follow CUA-Lite export_sft's sampling
contract. Conversion failures are recorded and topped up; output counts never
silently shrink. No benchmark environment or paid service is launched here.
"""
from __future__ import annotations

import hashlib
import io
import math
import re
from collections import Counter
from pathlib import Path

from g1.contracts import ContractError, canonical_json, hash_config, hash_file, load_config, parse_json, write_json
from .audit import validate_native_structure
from .native import NativeRenderer

DATASET_ID = "cua-lite/Lite.ScaleCUA"
SOURCE_REVISION = "40c2acc496df283f175929313686255b2baa6869"
SHARD_PREFIX = "desktop/use/train/desktop.use.train.gpt5_5/"
SHARD_PATTERN = SHARD_PREFIX + "*"
SHARD_RE = re.compile(r"desktop/use/train/desktop\.use\.train\.gpt5_5/shard-\d{5}-of-00745\.parquet")
PARENT_RE = re.compile(r"([0-9a-f]{8})[_-]([0-9a-f]{4})[_-]([0-9a-f]{4})[_-]([0-9a-f]{4})[_-]([0-9a-f]{12})")


def _json(value):
    return parse_json(value) if isinstance(value, str) else value


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def source_parent_id(task_id):
    match = PARENT_RE.search(task_id)
    return "-".join(match.groups()) if match else None


def metadata_filter(raw):
    """Return source rejection reason or parsed metadata/messages.

    `others.source_split` describes upstream task provenance (generated_tasks),
    not the HF train/rl path. Cohort membership is enforced by pinned shard paths.
    """
    metadata = _json(raw.get("metadata"))
    messages = _json(raw.get("messages"))
    if not isinstance(metadata, dict) or metadata.get("dims") != ["desktop", "use"]:
        return "wrong_canonical_dims", None, None
    others = metadata.get("others", {})
    if not isinstance(others, dict):
        return "invalid_metadata_others", None, None
    if others.get("exclude_reason"):
        return "source_exclude_reason", None, None
    reward = others.get("episode_return")
    if type(reward) not in (int, float) or not math.isfinite(reward) or reward <= 0.5:
        return "not_verifier_success", None, None
    if others.get("model_id") != "gpt-5.5":
        return "wrong_teacher", None, None
    if not isinstance(others.get("task_id"), str) or not others["task_id"]:
        return "missing_task_id", None, None
    if not isinstance(messages, list) or not messages:
        return "missing_messages", None, None
    return None, metadata, messages


def verified_shards(config, root):
    """Match staged files against immutable HF LFS SHA256s, not filenames alone."""
    _require(config.get("dataset_id") == DATASET_ID, "Only cua-lite/Lite.ScaleCUA is supported")
    _require(config.get("source_revision") == SOURCE_REVISION, "Dataset revision differs from inspected source")
    _require(config.get("shard_pattern") == SHARD_PATTERN, "Use only the exact GPT-5.5 desktop train cohort")
    catalog = load_config(config["source_catalog"])
    _require(catalog.get("source_revision") == SOURCE_REVISION and catalog.get("dataset_id") == DATASET_ID,
             "Source catalog identity mismatch")
    entries = catalog.get("shards", [])
    _require(len({r["path"] for r in entries}) == len(entries), "Duplicate source catalog paths")
    root = Path(root)
    staged = []
    for item in sorted(entries, key=lambda x: x["path"]):
        _require(SHARD_RE.fullmatch(item["path"]), "Catalog contains a non-GPT-5.5/train shard")
        candidates = [p for p in (root / item["path"], root / Path(item["path"]).name) if p.is_file()]
        if not candidates:
            continue
        if len(candidates) > 1 and candidates[0].resolve() != candidates[1].resolve():
            raise ContractError("Ambiguous staged shard; keep one local copy per source path")
        path = candidates[0]
        _require(path.stat().st_size == item["size"] and hash_file(path) == item["sha256"],
                 "Staged shard bytes differ from pinned Hugging Face source")
        staged.append({**item, "local_path": str(path)})
    _require(bool(staged), "No pinned GPT-5.5 train shards staged; download the exact catalog paths first")
    return staged, len(entries) == 745 and len(staged) == 745


class _ParquetRows:
    def __init__(self):
        import pyarrow.parquet as pq
        self.pq = pq
        self.cached = None
        self.table = None

    def scan(self, shards):
        for shard in shards:
            offset = 0
            file = self.pq.ParquetFile(shard["local_path"])
            for batch in file.iter_batches(batch_size=64, columns=["metadata", "messages"]):
                for raw in batch.to_pylist():
                    yield shard, offset, raw
                    offset += 1

    def get(self, candidate):
        file = self.pq.ParquetFile(candidate["local_path"])
        offset = candidate["row_index"]
        for group in range(file.num_row_groups):
            count = file.metadata.row_group(group).num_rows
            if offset < count:
                key = (candidate["local_path"], group)
                if key != self.cached:
                    self.table = file.read_row_group(group)
                    self.cached = key
                return self.table.slice(offset, 1).to_pylist()[0]
            offset -= count
        raise ContractError("Source parquet row index is out of range")


def _decode(raw):
    from PIL import Image
    metadata, messages = _json(raw["metadata"]), _json(raw["messages"])
    images, hashes = [], []
    try:
        for entry in raw.get("images", []):
            _require(isinstance(entry, dict) and isinstance(entry.get("bytes"), bytes),
                     "Pinned Lite.ScaleCUA rows must contain embedded image bytes")
            payload = entry["bytes"]
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
                images.append(image.convert("RGB"))
            hashes.append(hashlib.sha256(payload).hexdigest())
        result = {"metadata": metadata, "messages": messages, "images": images}
        validate_native_structure(result)
        return result, hashes
    except Exception:
        for image in images:
            image.close()
        raise


def _heldout(config):
    path = config.get("heldout_manifest")
    if path is None:
        return {"status": "PARTIAL", "task_ids": set(), "parent_ids": set(), "hash": None}
    manifest = load_config(path)
    _require(manifest.get("benchmark") == "Lite.OSWorld", "Held-out inventory must identify Lite.OSWorld")
    _require(isinstance(manifest.get("task_ids"), list), "Held-out inventory needs explicit task IDs")
    task_ids = manifest["task_ids"]
    _require(all(isinstance(item, str) and item for item in task_ids), "Held-out task IDs must be nonempty strings")
    _require(len(task_ids) == len(set(task_ids)), "Duplicate held-out task IDs")
    parent_ids = manifest.get("parent_ids", [])
    _require(isinstance(parent_ids, list) and all(isinstance(item, str) and item for item in parent_ids),
             "Held-out parent IDs must be nonempty strings")
    return {"status": manifest.get("status", "PARTIAL"), "task_ids": set(task_ids),
            # An evaluation task UUID is itself a protected ancestor when a
            # generated training task names it, even without a parent_ids list.
            "parent_ids": set(parent_ids) | set(task_ids), "hash": hash_file(path),
            "manifest": manifest}


def _validate_general_protocol(heldout, policy, decision):
    inventory = heldout.get("manifest", {})
    revision = inventory.get("task_revision")
    _require(heldout["status"] == "FROZEN" and len(heldout["task_ids"]) > 0
             and type(inventory.get("task_count")) is int
             and inventory["task_count"] == len(heldout["task_ids"])
             and isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision),
             "General 5K requires a pinned, explicitly frozen Lite.OSWorld inventory")
    strict = inventory.get("comparison_strict") is True
    mismatch = inventory.get("comparison_mismatch_reason")
    reference = inventory.get("protocol_decision_ref")
    _require((strict and len(heldout["task_ids"]) == 332) or
             (inventory.get("comparison_strict") is False
              and isinstance(reference, str) and bool(reference.strip())
              and isinstance(mismatch, str) and bool(mismatch.strip())),
             "A non-paper evaluation inventory requires an explicit reviewed mismatch decision")
    _require(policy in {"reject", "documented_external_reference_mismatch"}
             and isinstance(decision, str) and bool(decision.strip()),
             "Record a task-family overlap decision before General SFT")


def prepare_scalecua(config, shard_root, output_dir, *, stage="smoke", renderer=None, fixture=False, selection_manifest=None):
    """Export 1-2 smoke, 20 overfit, or 5000 main trajectories after quality filtering.

    `fixture=True` is test-only and can never produce accepted training inputs.
    Main selection requires all source shards and an explicit held-out/family
    decision. Smoke/overfit may inspect a partial source pool, labeled as such.
    """
    smoke_count = config.get("smoke_trajectories", 1)
    _require(type(smoke_count) is int and smoke_count in (1, 2), "Smoke supports one or two trajectories")
    counts = {"smoke": smoke_count, "overfit": 20, "general": 5000}
    fixed = stage == "manifest_pilot"
    _require(stage in counts or fixed, "Unknown ScaleCUA selection stage")
    _require(fixed == (selection_manifest is not None), "Manifest selection requires manifest_pilot")
    manifest = load_config(selection_manifest) if fixed else None
    target = len(manifest["selected"]) if fixed else counts[stage]
    _require(type(config.get("seed")) is int and config["seed"] >= 0, "seed must be a nonnegative integer")
    shards, complete_pool = verified_shards(config, shard_root)
    heldout = _heldout(config)
    policy = config.get("family_overlap_policy", "diagnostic_only")
    _require(policy in {"diagnostic_only", "reject", "documented_external_reference_mismatch"},
             "Unknown task-family overlap policy")
    if stage == "general":
        _require(complete_pool, "General 5K selection requires all 745 pinned GPT-5.5 train shards")
        _validate_general_protocol(heldout, policy, config.get("family_policy_decision"))
    renderer_config = load_config(config["renderer_config"])
    renderer = renderer or NativeRenderer(renderer_config)
    native = bool(getattr(renderer, "is_native", False))
    _require(native or fixture, "Production export requires the real pinned native renderer")
    reader = _ParquetRows()
    candidates, filtered = [], Counter()
    source_rows = 0
    def source_rows_with_identity():
        if not fixed:
            for shard, index, raw in reader.scan(shards):
                yield shard, index, raw
            return
        _require(manifest["source_revision"] == SOURCE_REVISION, "Selection source revision mismatch")
        by_path = {shard["path"]: shard for shard in shards}
        entries = manifest["selected"]
        _require(target == manifest["trajectories"] == len({(e["shard"], e["row"]) for e in entries}),
                 "Manifest contains duplicate or missing trajectory rows")
        for entry in sorted(entries, key=lambda e: (e["shard"], e["row"])):
            shard, index = by_path[entry["shard"]], entry["row"]
            _require(type(index) is int and index >= 0, "Invalid manifest row index")
            raw = reader.get({"local_path": shard["local_path"], "row_index": index})
            _require(_json(raw["metadata"])["others"]["task_id"] == entry["task_id"],
                     "Manifest and pinned source row task IDs differ")
            yield shard, index, raw

    rejected_metadata = []
    for shard, index, raw in source_rows_with_identity():
        source_rows += 1
        try:
            reason, metadata, messages = metadata_filter(raw)
        except (ContractError, ValueError, TypeError):
            reason = "invalid_source_json"
        if reason:
            filtered[reason] += 1
            if fixed:
                rejected_metadata.append({"trajectory_id": f"{shard['path']}#row={index}",
                                          "status": "rejected", "reason": reason})
            continue
        task_id = metadata["others"]["task_id"]
        if task_id in heldout["task_ids"]:
            filtered["direct_heldout_task_collision"] += 1
            continue
        parent_id = source_parent_id(task_id)
        if parent_id in heldout["parent_ids"] and policy == "reject":
            filtered["heldout_parent_collision"] += 1
            continue
        # Source location identifies a unique trajectory even when the corpus
        # retains multiple rollouts of the same task. Content duplicates are
        # checked after image decode, before they can fill the output quota.
        trajectory_id = f"{shard['path']}#row={index}"
        candidates.append({"trajectory_id": trajectory_id, "task_id": task_id,
                           "parent_id": parent_id, "shard_path": shard["path"],
                           "shard_sha256": shard["sha256"], "local_path": shard["local_path"],
                           "row_index": index, "episode_return": metadata["others"]["episode_return"]})
    import numpy as np
    order = np.random.default_rng(config["seed"]).permutation(len(candidates)).tolist() if len(candidates) > target else list(range(len(candidates)))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    decisions_path = destination / "conversion-decisions.jsonl"
    selected, prepared_paths, seen_content = [], [], set()
    source_reasoning_turns = rendered_reasoning_turns = 0
    geometry = Counter()
    unique_images = set()
    processed_images = supervised_tokens = prompt_tokens = steps_count = 0
    with decisions_path.open("x", encoding="utf-8", buffering=1) as decisions:
        for rejection in rejected_metadata:
            decisions.write(canonical_json(rejection) + "\n")
        for position in order:
            candidate = candidates[position]
            images_to_close = []
            try:
                raw, image_hashes = _decode(reader.get(candidate))
                images_to_close.extend(raw["images"])
                logical_hash = hash_config({"metadata": raw["metadata"], "messages": raw["messages"],
                                            "image_hashes": image_hashes})
                _require(logical_hash not in seen_content, "duplicate_trajectory_content")
                # A successful-but-truncated record is a different quality
                # condition; retain the explicit filter in the selection report.
                _require(raw["metadata"]["others"].get("truncated") is not True, "truncated_trajectory")
                rendered = renderer.render(raw)
                _require(bool(rendered), "no_supervisable_native_steps")
                records = []
                for step_index, step in enumerate(rendered):
                    images_to_close.extend(step["images"])
                    paths, hashes = [], []
                    for image in step["images"]:
                        buffer = io.BytesIO()
                        image.save(buffer, format="PNG")
                        payload = buffer.getvalue()
                        digest = hashlib.sha256(payload).hexdigest()
                        path = destination / "images" / f"{digest}.png"
                        path.parent.mkdir(exist_ok=True)
                        if not path.exists():
                            path.write_bytes(payload)
                        paths.append(path.relative_to(destination).as_posix())
                        hashes.append(digest)
                    _require(paths and step["prompt"] and step["response"], "empty_visual_supervision")
                    _require(type(step.get("supervised_tokens")) is int and step["supervised_tokens"] > 0,
                             "native_supervised_token_count_missing")
                    if native:
                        _require(step.get("tokenization") == "native_prompt_response_concat_v1"
                                 and isinstance(step.get("response_tokens"), list)
                                 and len(step["response_tokens"]) == step["supervised_tokens"],
                                 "native_response_token_boundary_missing")
                    surface = {key: raw["metadata"].get(key) for key in ("dims", "extra_tool_schemas", "valid_actions")}
                    records.append({"sample_id": f"{candidate['trajectory_id']}:step:{step_index}",
                                    "trajectory_id": candidate["trajectory_id"], "trajectory_step_index": step_index,
                                    "trajectory_step_count": len(rendered), "task_id": candidate["task_id"],
                                    "prompt": step["prompt"], "response": step["response"],
                                    "image_paths": paths, "image_hashes": hashes,
                                    "image_indices": step["image_indices"], "parser_surface": surface,
                                    "supervised_tokens": step["supervised_tokens"], "prompt_tokens": step["prompt_tokens"],
                                    "response_tokens": step.get("response_tokens"), "tokenization": step.get("tokenization"),
                                    "source_turn_index": step.get("source_turn_index", step_index),
                                    "reasoning_characters": step.get("reasoning_characters"),
                                    "source_image_sizes": step.get("source_image_sizes"),
                                    "processed_image_sizes": step.get("processed_image_sizes"),
                                    "source_revision": SOURCE_REVISION, "source_trace_hash": logical_hash})
                # Commit one entire converted trajectory; never retain a partial
                # trajectory after a later step fails conversion.
                partial = destination / "converted" / f"{len(selected):05d}.jsonl"
                partial.parent.mkdir(exist_ok=True)
                partial.write_text("".join(canonical_json(r) + "\n" for r in records), encoding="utf-8")
                prepared_paths.append(partial)
                seen_content.add(logical_hash)
                reasoning = sum(bool(m.get("reasoning_content")) for m in raw["messages"] if m.get("role") == "assistant")
                source_reasoning_turns += reasoning
                rendered_reasoning_turns += sum(bool(s.get("reasoning_characters")) for s in records)
                for record in records:
                    processed_images += len(record["image_paths"])
                    unique_images.update(record["image_hashes"])
                    supervised_tokens += record["supervised_tokens"]
                    prompt_tokens += record["prompt_tokens"]
                    for size in record.get("processed_image_sizes") or []:
                        geometry[f"{size[0]}x{size[1]}"] += 1
                steps_count += len(records)
                selected.append({k: v for k, v in candidate.items() if k != "local_path"} | {
                    "source_trace_hash": logical_hash, "source_image_hashes": image_hashes,
                    "step_count": len(records), "source_reasoning_turns": reasoning,
                    "heldout_parent_overlap": candidate["parent_id"] in heldout["parent_ids"]})
                decisions.write(canonical_json({"trajectory_id": candidate["trajectory_id"], "status": "selected"}) + "\n")
                if len(selected) == target:
                    break
            except (ContractError, ValueError, TypeError, KeyError, OSError) as exc:
                reason = str(exc) if isinstance(exc, ContractError) else type(exc).__name__
                filtered["conversion:" + reason] += 1
                decisions.write(canonical_json({"trajectory_id": candidate["trajectory_id"], "status": "rejected", "reason": reason}) + "\n")
            finally:
                closed = set()
                for image in images_to_close:
                    if id(image) not in closed:
                        image.close()
                        closed.add(id(image))
    selection = {"schema_version": 1, "dataset_id": DATASET_ID, "source_revision": SOURCE_REVISION,
                 "stage": stage, "requested_trajectories": target, "selected_trajectories": len(selected),
                 "source_rows": source_rows, "metadata_eligible_candidates": len(candidates),
                 "conversion_attempts": sum(1 for _ in decisions_path.open()),
                 "filtered_counts": dict(sorted(filtered.items())), "seed": config["seed"],
                 "selection_algorithm": ("immutable_export_manifest_shard_rows" if fixed else
                                         "sorted_shards_rows_then_numpy_default_rng_permutation_then_conversion_topup"),
                 "complete_source_pool": complete_pool, "staged_shards": len(shards),
                 "shards": [{k: v for k, v in shard.items() if k != "local_path"} for shard in shards],
                 "selected": selected, "duplicate_task_ids": {k: v for k, v in Counter(r["task_id"] for r in selected).items() if v > 1},
                 "heldout_manifest_hash": heldout["hash"], "family_overlap_policy": policy,
                 "evaluation_protocol": heldout.get("manifest"),
                 "family_policy_decision": config.get("family_policy_decision"),
                 "leakage_status": "known_parent_overlap" if any(r["heldout_parent_overlap"] for r in selected) else
                                   "checked_against_registered_inventory" if heldout["status"] == "FROZEN" else "partial",
                 "limitations": ["Source train membership does not prove absence of task-family overlap.",
                                 "General SFT requires a pinned held-out protocol and reviewed family policy."]}
    if fixed:
        selection["input_selection_manifest_sha256"] = hash_file(selection_manifest)
    selected_path = destination / "selected-trajectories.json"
    write_json(selected_path, selection)
    _require(bool(selected) if fixed else len(selected) == target,
             f"Only {len(selected)} trajectories survived; requested {target}. See {selected_path}")
    exported = destination / "train.jsonl"
    with exported.open("x", encoding="utf-8") as target_file:
        for path in prepared_paths:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    target_file.write(line)
    protocol = {"reasoning_supervision": renderer_config.get("teacher_reasoning"),
                "student_thinking_mode": renderer_config.get("student_thinking"),
                "image_policy": renderer_config.get("screenshot_policy"),
                "source_image_size": renderer_config.get("expected_image_size"),
                "processed_image_sizes": dict(geometry),
                "history_policy": "full_text" if renderer_config.get("require_full_text_history") else "configured_window",
                "renderer_config_hash": hash_config(renderer_config), "renderer_config": renderer_config,
                "max_sequence_length": renderer_config.get("max_sequence_length"), "truncation": "reject_entire_trajectory"}
    metadata = {"schema_version": 1, "input_kind": "real_cua_sft", "dataset_id": DATASET_ID,
                "teacher_id": "gpt5_5", "source_revision": SOURCE_REVISION, "shard_pattern": SHARD_PATTERN,
                "accepted": native and not fixture, "training_eligible": native and not fixture,
                "native_renderer": native, "synthetic_input": bool(fixture), "stage": stage,
                "data_manifest_hash": hash_file(selected_path), "selected_manifest_hash": hash_file(selected_path),
                "selected_manifest_path": selected_path.name, "export_hash": hash_file(exported),
                "sample_count": steps_count, "trajectory_count": len(selected),
                "selected_trajectory_ids": [r["trajectory_id"] for r in selected],
                "complete_source_pool": complete_pool, "selection_seed": config["seed"],
                "source_reasoning_turns": source_reasoning_turns, "rendered_reasoning_turns": rendered_reasoning_turns,
                "image_count": processed_images, "unique_image_count": len(unique_images),
                "supervised_tokens": supervised_tokens, "prompt_tokens": prompt_tokens,
                "processor_revision": renderer.processor_revision, "processor_files": renderer.processor_files,
                "adapter_config_hash": renderer.adapter_config_hash, "cua_revision": renderer.cua_revision,
                "protocol": protocol, "leakage_status": selection["leakage_status"],
                "evaluation_protocol": heldout.get("manifest"), "heldout_manifest_hash": heldout["hash"],
                "family_overlap_policy": policy, "family_policy_decision": config.get("family_policy_decision"),
                "strict_paper_match": False, "comparison": "external_paper_reference_with_recorded_mismatches",
                "mismatches": ([] if complete_pool else ["selection_from_partial_staged_source_pool"])
                              + (["historical_Lite_OSWorld_332_inventory_unresolved"] if heldout["status"] != "FROZEN" else [])
                              + ([heldout["manifest"]["comparison_mismatch_reason"]]
                                 if heldout.get("manifest", {}).get("comparison_strict") is False else [])
                              + (["known_training_evaluation_parent_overlap"]
                                 if selection["leakage_status"] == "known_parent_overlap" else [])}
    write_json(destination / "train.jsonl.manifest.json", metadata)
    return metadata
