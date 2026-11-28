#!/usr/bin/env python3
"""Multi-core parallel ScaleCUA exporter producing G1-accepted native SFT bundles.

Uses ProcessPoolExecutor across Perlmutter's CPU cores (e.g. 32-64 workers) to
export 5,000+ trajectories in minutes while preserving the exact deterministic
selection order, native_prompt_response_concat_v1 tokenization boundary,
content-addressed PNGs, and provenance sidecar accepted by `g1.training.config`.

Supports both Stage 1 (generalist 5,000 trajectories) and Stage 2 (domain-weighted
specialist mixtures via `--target-domains` + `--domain-ratio`).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1.contracts import ContractError, canonical_json, hash_config, hash_file, load_config, write_json
from g1.data.native import NativeRenderer
from g1.data.scalecua import (
    DATASET_ID,
    SHARD_PATTERN,
    SHARD_RE,
    SOURCE_REVISION,
    _decode,
    _json,
    metadata_filter,
    source_parent_id,
)

_RENDERER: NativeRenderer | None = None
_IMAGES_DIR: Path | None = None
_DEST_DIR: Path | None = None
_PQ = None


def _verify_one_shard(args: tuple[dict, str]) -> dict | None:
    item, root_str = args
    root = Path(root_str)
    if not SHARD_RE.fullmatch(item["path"]):
        raise ContractError(f"Catalog contains a non-GPT-5.5/train shard: {item['path']}")
    candidates = [p for p in (root / item["path"], root / Path(item["path"]).name) if p.is_file()]
    if not candidates:
        return None
    if len(candidates) > 1 and candidates[0].resolve() != candidates[1].resolve():
        raise ContractError("Ambiguous staged shard; keep one local copy per source path")
    path = candidates[0]
    if path.stat().st_size != item["size"] or hash_file(path) != item["sha256"]:
        raise ContractError(f"Staged shard bytes differ from pinned Hugging Face source: {item['path']}")
    return {**item, "local_path": str(path)}


def verified_shards_parallel(source_catalog: str, root: str, workers: int) -> tuple[list[dict], bool]:
    catalog = load_config(source_catalog)
    if catalog.get("source_revision") != SOURCE_REVISION or catalog.get("dataset_id") != DATASET_ID:
        raise ContractError("Source catalog identity mismatch")
    entries = catalog.get("shards", [])
    if len({r["path"] for r in entries}) != len(entries):
        raise ContractError("Duplicate source catalog paths")
    ordered = sorted(entries, key=lambda x: x["path"])
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(ordered)))) as pool:
        results = list(pool.map(_verify_one_shard, [(item, root) for item in ordered]))
    staged = [r for r in results if r is not None]
    if not staged:
        raise ContractError("No pinned GPT-5.5 train shards staged; download the exact catalog paths first")
    return staged, len(entries) == 745 and len(staged) == 745


def _init_worker(renderer_cfg: dict, dest_dir: str) -> None:
    global _RENDERER, _IMAGES_DIR, _DEST_DIR, _PQ
    import pyarrow.parquet as pq
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    _PQ = pq
    _DEST_DIR = Path(dest_dir)
    _IMAGES_DIR = _DEST_DIR / "images"
    _IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    _RENDERER = NativeRenderer(renderer_cfg)


def _read_row(local_path: str, row_index: int) -> dict:
    pf = _PQ.ParquetFile(local_path)
    offset = row_index
    for group in range(pf.num_row_groups):
        count = pf.metadata.row_group(group).num_rows
        if offset < count:
            table = pf.read_row_group(group)
            return table.slice(offset, 1).to_pylist()[0]
        offset -= count
    raise ContractError("Row index out of range")


def _convert_candidate(candidate: dict) -> dict:
    images_to_close = []
    try:
        raw_row = _read_row(candidate["local_path"], candidate["row_index"])
        raw, image_hashes = _decode(raw_row)
        images_to_close.extend(raw["images"])
        logical_hash = hash_config({
            "metadata": raw["metadata"],
            "messages": raw["messages"],
            "image_hashes": image_hashes,
        })
        if raw["metadata"]["others"].get("truncated") is True:
            raise ContractError("truncated_trajectory")
        rendered = _RENDERER.render(raw)
        if not rendered:
            raise ContractError("no_supervisable_native_steps")
        records = []
        surface = {k: raw["metadata"].get(k) for k in ("dims", "extra_tool_schemas", "valid_actions")}
        for step_index, step in enumerate(rendered):
            images_to_close.extend(step["images"])
            paths, hashes = [], []
            for image in step["images"]:
                buf = io.BytesIO()
                image.save(buf, format="PNG", compress_level=1)
                payload = buf.getvalue()
                digest = hashlib.sha256(payload).hexdigest()
                out_img = _IMAGES_DIR / f"{digest}.png"
                if not out_img.exists():
                    tmp = _IMAGES_DIR / f".{digest}.{os.getpid()}.tmp"
                    tmp.write_bytes(payload)
                    os.replace(tmp, out_img)
                paths.append(out_img.relative_to(_DEST_DIR).as_posix())
                hashes.append(digest)
            if not (paths and step["prompt"] and step["response"]):
                raise ContractError("empty_visual_supervision")
            records.append({
                "sample_id": f"{candidate['trajectory_id']}:step:{step_index}",
                "trajectory_id": candidate["trajectory_id"],
                "trajectory_step_index": step_index,
                "trajectory_step_count": len(rendered),
                "task_id": candidate["task_id"],
                "domain": candidate["domain"],
                "prompt": step["prompt"],
                "response": step["response"],
                "image_paths": paths,
                "image_hashes": hashes,
                "image_indices": step["image_indices"],
                "parser_surface": surface,
                "supervised_tokens": step["supervised_tokens"],
                "prompt_tokens": step["prompt_tokens"],
                "response_tokens": step["response_tokens"],
                "tokenization": step["tokenization"],
                "source_turn_index": step.get("source_turn_index", step_index),
                "reasoning_characters": step.get("reasoning_characters"),
                "source_image_sizes": step.get("source_image_sizes"),
                "processed_image_sizes": step.get("processed_image_sizes"),
                "source_revision": SOURCE_REVISION,
                "source_trace_hash": logical_hash,
            })
        reasoning_turns = sum(
            bool(m.get("reasoning_content"))
            for m in raw["messages"]
            if m.get("role") == "assistant"
        )
        return {
            "ok": True,
            "candidate": candidate,
            "logical_hash": logical_hash,
            "image_hashes": image_hashes,
            "source_reasoning_turns": reasoning_turns,
            "records": records,
        }
    except Exception as exc:
        reason = str(exc) if isinstance(exc, ContractError) else f"{type(exc).__name__}: {exc}"
        return {"ok": False, "candidate": candidate, "reason": reason}
    finally:
        seen = set()
        for im in images_to_close:
            if id(im) not in seen:
                im.close()
                seen.add(id(im))


def _scan_shard(shard: dict) -> tuple[int, list[dict], Counter]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(shard["local_path"])
    cands = []
    filt = Counter()
    row_idx = 0
    for batch in pf.iter_batches(batch_size=128, columns=["metadata", "messages"]):
        for raw in batch.to_pylist():
            try:
                reason, meta, _ = metadata_filter(raw)
            except Exception:
                reason, meta = "invalid_source_json", None
            if reason:
                filt[reason] += 1
            else:
                others = meta["others"]
                task_id = others["task_id"]
                cands.append({
                    "trajectory_id": f"{shard['path']}#row={row_idx}",
                    "task_id": task_id,
                    "parent_id": source_parent_id(task_id),
                    "domain": others.get("domain", "unknown"),
                    "shard_path": shard["path"],
                    "shard_sha256": shard["sha256"],
                    "local_path": shard["local_path"],
                    "row_index": row_idx,
                    "episode_return": others["episode_return"],
                })
            row_idx += 1
    return row_idx, cands, filt


def main() -> int:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-root", required=True)
    parser.add_argument("--source-catalog", default="configs/data/scalecua-source.json")
    parser.add_argument("--renderer-config", default="configs/data/renderer.paper-reasoning.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-trajectories", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--target-domains", nargs="*", default=None,
                        help="Optional domain list for Stage 2 specialist exports.")
    parser.add_argument("--domain-ratio", type=float, default=0.75,
                        help="Fraction of trajectories from --target-domains when set (remainder is replay).")
    parser.add_argument("--cua-checkout", default=None)
    parser.add_argument("--processor-path", default=None)
    args = parser.parse_args()

    t0 = time.monotonic()
    shards, complete_pool = verified_shards_parallel(args.source_catalog, args.shard_root, args.workers)
    print(f"Verified {len(shards)} shards (complete_pool={complete_pool}) in {time.monotonic() - t0:.1f}s", flush=True)

    # Parallel metadata scan across shards
    t_scan = time.monotonic()
    source_rows = 0
    candidates = []
    filtered = Counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(shards))) as pool:
        for n_rows, shard_cands, shard_filt in pool.map(_scan_shard, shards):
            source_rows += n_rows
            candidates.extend(shard_cands)
            filtered.update(shard_filt)
    print(f"Scanned {source_rows} rows -> {len(candidates)} eligible candidates in {time.monotonic() - t_scan:.1f}s", flush=True)

    rng = np.random.default_rng(args.seed)
    if args.target_domains:
        target_set = set(args.target_domains)
        in_dom = [c for c in candidates if c["domain"] in target_set]
        out_dom = [c for c in candidates if c["domain"] not in target_set]
        in_order = [in_dom[i] for i in rng.permutation(len(in_dom)).tolist()]
        out_order = [out_dom[i] for i in rng.permutation(len(out_dom)).tolist()]
        want_in = min(len(in_order), int(round(args.num_trajectories * args.domain_ratio)))
        want_out = args.num_trajectories - want_in
        ordered_candidates = in_order[: int(want_in * 1.15) + 64] + out_order[: int(want_out * 1.15) + 64]
        quotas = {"in_domain": want_in, "replay": want_out}
    else:
        perm = rng.permutation(len(candidates)).tolist()
        ordered_candidates = [candidates[i] for i in perm]
        quotas = None

    renderer_cfg = load_config(args.renderer_config)
    if args.cua_checkout:
        renderer_cfg["cua_checkout"] = args.cua_checkout
    if args.processor_path:
        renderer_cfg["processor_path"] = args.processor_path

    # Probe renderer metadata once on main process before fanning out
    main_renderer = NativeRenderer(renderer_cfg)
    processor_revision = main_renderer.processor_revision
    processor_files = main_renderer.processor_files
    adapter_config_hash = main_renderer.adapter_config_hash
    cua_revision = main_renderer.cua_revision
    del main_renderer

    dest = Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "images").mkdir(exist_ok=True)

    selected = []
    seen_content = set()
    domain_counts = Counter()
    geometry = Counter()
    unique_images = set()
    source_reasoning_turns = rendered_reasoning_turns = 0
    processed_images = supervised_tokens = prompt_tokens = steps_count = 0
    in_selected = out_selected = 0
    target_set = set(args.target_domains) if args.target_domains else set()

    exported_path = dest / "train.jsonl"
    decisions_path = dest / "conversion-decisions.jsonl"

    t_conv = time.monotonic()
    chunk_size = max(args.workers * 4, 128)
    with (
        exported_path.open("x", encoding="utf-8", buffering=1024 * 1024) as out_f,
        decisions_path.open("x", encoding="utf-8", buffering=1) as dec_f,
        ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(renderer_cfg, str(dest))) as pool,
    ):
        cursor = 0
        while len(selected) < args.num_trajectories and cursor < len(ordered_candidates):
            batch_cands = ordered_candidates[cursor: cursor + chunk_size]
            cursor += len(batch_cands)
            for res in pool.map(_convert_candidate, batch_cands):
                cand = res["candidate"]
                if not res["ok"]:
                    filtered["conversion:" + res["reason"]] += 1
                    dec_f.write(canonical_json({"trajectory_id": cand["trajectory_id"], "status": "rejected", "reason": res["reason"]}) + "\n")
                    continue
                if res["logical_hash"] in seen_content:
                    filtered["conversion:duplicate_trajectory_content"] += 1
                    dec_f.write(canonical_json({"trajectory_id": cand["trajectory_id"], "status": "rejected", "reason": "duplicate_trajectory_content"}) + "\n")
                    continue
                if quotas is not None:
                    is_in = cand["domain"] in target_set
                    if is_in and in_selected >= quotas["in_domain"]:
                        continue
                    if not is_in and out_selected >= quotas["replay"]:
                        continue
                    if is_in:
                        in_selected += 1
                    else:
                        out_selected += 1
                seen_content.add(res["logical_hash"])
                records = res["records"]
                for rec in records:
                    out_f.write(canonical_json(rec) + "\n")
                    processed_images += len(rec["image_paths"])
                    unique_images.update(rec["image_hashes"])
                    supervised_tokens += rec["supervised_tokens"]
                    prompt_tokens += rec["prompt_tokens"]
                    for size in rec.get("processed_image_sizes") or []:
                        geometry[f"{size[0]}x{size[1]}"] += 1
                steps_count += len(records)
                source_reasoning_turns += res["source_reasoning_turns"]
                rendered_reasoning_turns += sum(bool(r.get("reasoning_characters")) for r in records)
                domain_counts[cand["domain"]] += 1
                selected.append({k: v for k, v in cand.items() if k != "local_path"} | {
                    "source_trace_hash": res["logical_hash"],
                    "source_image_hashes": res["image_hashes"],
                    "step_count": len(records),
                    "source_reasoning_turns": res["source_reasoning_turns"],
                })
                dec_f.write(canonical_json({"trajectory_id": cand["trajectory_id"], "status": "selected"}) + "\n")
                if len(selected) % 250 == 0 or len(selected) == args.num_trajectories:
                    elapsed = time.monotonic() - t_conv
                    print(f"Exported {len(selected)}/{args.num_trajectories} trajs ({steps_count} turns, {elapsed:.1f}s)", flush=True)
                if len(selected) >= args.num_trajectories:
                    break

    if len(selected) != args.num_trajectories:
        raise ContractError(f"Only {len(selected)} trajectories survived; requested {args.num_trajectories}")

    selection = {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "source_revision": SOURCE_REVISION,
        "stage": "slora",
        "requested_trajectories": args.num_trajectories,
        "selected_trajectories": len(selected),
        "source_rows": source_rows,
        "metadata_eligible_candidates": len(candidates),
        "filtered_counts": dict(sorted(filtered.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "target_domains": args.target_domains,
        "domain_ratio": args.domain_ratio if args.target_domains else None,
        "seed": args.seed,
        "complete_source_pool": complete_pool,
        "staged_shards": len(shards),
        "selected": selected,
    }
    selected_path = dest / "selected-trajectories.json"
    write_json(selected_path, selection)

    protocol = {
        "reasoning_supervision": renderer_cfg.get("teacher_reasoning"),
        "student_thinking_mode": renderer_cfg.get("student_thinking"),
        "image_policy": renderer_cfg.get("screenshot_policy"),
        "source_image_size": renderer_cfg.get("expected_image_size"),
        "processed_image_sizes": dict(geometry),
        "history_policy": "full_text" if renderer_cfg.get("require_full_text_history") else "configured_window",
        "renderer_config_hash": hash_config(renderer_cfg),
        "renderer_config": renderer_cfg,
        "max_sequence_length": renderer_cfg.get("max_sequence_length"),
        "truncation": "reject_entire_trajectory",
    }
    metadata = {
        "schema_version": 1,
        "input_kind": "real_cua_sft",
        "dataset_id": DATASET_ID,
        "teacher_id": "gpt5_5",
        "source_revision": SOURCE_REVISION,
        "shard_pattern": SHARD_PATTERN,
        "accepted": True,
        "training_eligible": True,
        "native_renderer": True,
        "synthetic_input": False,
        "stage": "slora",
        "data_manifest_hash": hash_file(selected_path),
        "selected_manifest_hash": hash_file(selected_path),
        "selected_manifest_path": selected_path.name,
        "export_hash": hash_file(exported_path),
        "sample_count": steps_count,
        "trajectory_count": len(selected),
        "selected_trajectory_ids": [r["trajectory_id"] for r in selected],
        "complete_source_pool": complete_pool,
        "selection_seed": args.seed,
        "domain_counts": dict(sorted(domain_counts.items())),
        "source_reasoning_turns": source_reasoning_turns,
        "rendered_reasoning_turns": rendered_reasoning_turns,
        "image_count": processed_images,
        "unique_image_count": len(unique_images),
        "supervised_tokens": supervised_tokens,
        "prompt_tokens": prompt_tokens,
        "processor_revision": processor_revision,
        "processor_files": processor_files,
        "adapter_config_hash": adapter_config_hash,
        "cua_revision": cua_revision,
        "protocol": protocol,
    }
    write_json(dest / "train.jsonl.manifest.json", metadata)
    print(f"DONE in {time.monotonic() - t0:.1f}s: {len(selected)} trajs, {steps_count} turns, {supervised_tokens} supervised toks, domains={dict(domain_counts)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
