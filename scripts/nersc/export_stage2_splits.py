#!/usr/bin/env python3
"""Single-pass parallel exporter for Stage 2 Domain-Specialized S-LoRA & controls.

Produces 7 strictly provenance-verified, Stage-1-disjoint bundles sharing ONE
content-addressed `shared-export/images/` directory:

  Validation (family-disjoint from ALL Stage 2 train splits):
    - val_office      (48 trajs: 16 calc + 16 impress + 16 writer, >=6 parents)
    - val_multiapp    (48 trajs: multi_apps, >=5 parents)
    - val_nontarget   (48 trajs: 8 each across chrome/gimp/os/thunderbird/vlc/vs_code, >=12 parents)

  Stage 2 Train Splits (1,280 unique trajs each, horizon-weighted 80% >= 6 turns):
    - specialist_office     (920 balanced LibreOffice + 360 non-office replay)
    - specialist_multiapp   (920 multi_apps + 360 non-multi_apps replay)
    - general_matched_ctrl  (1,280 proportional across all 10 domains, 80% >= 6 turns)

  Step-0 Router Validation (100% disjoint from Stage 1 and ALL Stage 2 train splits):
    - router_val_300  (100 office + 100 multi_apps + 100 general, step-0 image + instruction)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1.contracts import ContractError, canonical_json, hash_config, hash_file, load_config, write_json
from g1.data.native import NativeRenderer
from g1.data.scalecua import (
    DATASET_ID,
    SHARD_PATTERN,
    SOURCE_REVISION,
    _decode,
    _json,
    metadata_filter,
    source_parent_id,
)
from scripts.nersc.export_stage1_parallel import verified_shards_parallel

OFFICE_DOMAINS = ("libreoffice_calc", "libreoffice_impress", "libreoffice_writer")
MULTIAPP_DOMAINS = ("multi_apps",)
NONTARGET_DOMAINS = ("chrome", "gimp", "os", "thunderbird", "vlc", "vs_code")
ALL_DOMAINS = (*OFFICE_DOMAINS, *MULTIAPP_DOMAINS, *NONTARGET_DOMAINS)

_RENDERER: NativeRenderer | None = None
_IMAGES_DIR: Path | None = None
_SHARED_DIR: Path | None = None
_PQ = None


def _route_label(domain: str) -> str:
    if domain in OFFICE_DOMAINS:
        return "office"
    if domain in MULTIAPP_DOMAINS:
        return "multi_apps"
    return "general"


def _extract_user_instruction(messages: list[dict]) -> str:
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    txt = item["text"].strip()
                    if txt:
                        parts.append(txt)
                elif isinstance(item, str) and item.strip():
                    parts.append(item.strip())
            if parts:
                return "\n".join(parts)
    return ""


def _scan_unseen_shard(args: tuple[dict, set[str]]) -> tuple[int, list[dict], Counter]:
    shard, stage1_used = args
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(shard["local_path"])
    cands: list[dict] = []
    filt: Counter = Counter()
    row_idx = 0
    for batch in pf.iter_batches(batch_size=128, columns=["metadata", "messages"]):
        for raw in batch.to_pylist():
            try:
                reason, meta, msgs = metadata_filter(raw)
            except Exception:
                reason, meta, msgs = "invalid_source_json", None, None
            if reason:
                filt[reason] += 1
            else:
                tid = f"{shard['path']}#row={row_idx}"
                if tid in stage1_used:
                    filt["excluded_stage1_used"] += 1
                else:
                    others = meta["others"]
                    m_list = msgs if isinstance(msgs, list) else _json(raw.get("messages"))
                    asst = [m for m in (m_list or []) if isinstance(m, dict) and m.get("role") == "assistant"]
                    has_cot = any(bool(m.get("reasoning_content")) for m in asst)
                    if not has_cot or not asst:
                        filt["no_cot_or_asst"] += 1
                    else:
                        task_id = str(others["task_id"])
                        cands.append({
                            "trajectory_id": tid,
                            "task_id": task_id,
                            "parent_id": source_parent_id(task_id),
                            "domain": str(others.get("domain", "unknown")),
                            "shard_path": shard["path"],
                            "shard_sha256": shard["sha256"],
                            "local_path": shard["local_path"],
                            "row_index": row_idx,
                            "episode_return": others["episode_return"],
                            "n_asst": len(asst),
                        })
            row_idx += 1
    return row_idx, cands, filt


def _init_worker(renderer_cfg: dict, shared_dir: str) -> None:
    global _RENDERER, _IMAGES_DIR, _SHARED_DIR, _PQ
    import pyarrow.parquet as pq

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    _PQ = pq
    _SHARED_DIR = Path(shared_dir)
    _IMAGES_DIR = _SHARED_DIR / "images"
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
                paths.append(f"images/{digest}.png")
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
            "user_instruction": _extract_user_instruction(raw["messages"]),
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


def _proportional_quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder proportional integer allocation summing to exact `total`."""
    grand = sum(counts.values())
    if grand < total:
        raise ContractError(f"Pool too small ({grand}) for requested quota ({total})")
    raw = {k: (v * total) / grand for k, v in counts.items()}
    alloc = {k: min(counts[k], int(math.floor(raw[k]))) for k in counts}
    rem = total - sum(alloc.values())
    order = sorted(counts.keys(), key=lambda k: (-(raw[k] - alloc[k]), k))
    idx = 0
    while rem > 0:
        k = order[idx % len(order)]
        if alloc[k] < counts[k]:
            alloc[k] += 1
            rem -= 1
        idx += 1
    return alloc


def _holdout_domain_val_parents(
    domain_cands: list[dict],
    target_val: int,
    min_parents: int,
    rng: random.Random,
) -> tuple[set[str], list[dict]]:
    """Select moderate-sized parent families for family-disjoint validation."""
    by_parent: dict[str, list[dict]] = defaultdict(list)
    for c in domain_cands:
        by_parent[c["parent_id"]].append(c)

    # Prefer moderate-sized parent families so we preserve diverse train families
    moderate = sorted([p for p, rows in by_parent.items() if 4 <= len(rows) <= 30])
    others = sorted([p for p, rows in by_parent.items() if p not in set(moderate)])
    rng.shuffle(moderate)
    rng.shuffle(others)
    candidates_order = moderate + others

    need_cands = int(math.ceil(target_val * 1.15)) + 3
    picked_parents: set[str] = set()
    picked_cands: list[dict] = []
    for p in candidates_order:
        if len(picked_parents) >= min_parents and len(picked_cands) >= need_cands:
            break
        picked_parents.add(p)
        picked_cands.extend(by_parent[p])
    if len(picked_cands) < target_val:
        raise ContractError(f"Insufficient val parent candidates: {len(picked_cands)} < {target_val}")
    return picked_parents, picked_cands


def _horizon_stratum_plan(
    cands: list[dict],
    target_n: int,
    long_frac: float,
    rng: random.Random,
    *,
    long_threshold: int = 6,
    buffer_mult: float = 1.03,
    min_buffer: int = 2,
) -> dict:
    """Order long (>=6t) and short (1-5t) candidates with conversion buffer."""
    long_cands = [c for c in cands if c["n_asst"] >= long_threshold]
    short_cands = [c for c in cands if c["n_asst"] < long_threshold]
    rng.shuffle(long_cands)
    rng.shuffle(short_cands)

    want_long = min(len(long_cands), int(round(target_n * long_frac)))
    want_short = target_n - want_long
    if len(short_cands) < want_short:
        want_short = len(short_cands)
        want_long = min(len(long_cands), target_n - want_short)
    if want_long + want_short < target_n:
        raise ContractError(f"Insufficient candidates ({len(cands)}) for target_n={target_n}")

    long_buf_n = min(len(long_cands), int(math.ceil(want_long * buffer_mult)) + min_buffer)
    short_buf_n = min(len(short_cands), int(math.ceil(want_short * buffer_mult)) + min_buffer)
    return {
        "target_n": target_n,
        "want_long": want_long,
        "want_short": want_short,
        "long_pool": long_cands[:long_buf_n],
        "short_pool": short_cands[:short_buf_n],
        "long_overflow": long_cands[long_buf_n:],
        "short_overflow": short_cands[short_buf_n:],
    }


def _select_from_plan(
    plans: list[dict],
    converted: dict[str, dict],
) -> list[dict]:
    """Select exact horizon-weighted trajectories from already-converted pool."""
    chosen: list[dict] = []
    seen_tids: set[str] = set()
    seen_hashes: set[str] = set()

    def take(pool: list[dict], limit: int) -> int:
        taken = 0
        for c in pool:
            if taken >= limit:
                break
            tid = c["trajectory_id"]
            if tid in seen_tids:
                continue
            res = converted.get(tid)
            if not res or not res.get("ok"):
                continue
            if res["logical_hash"] in seen_hashes:
                continue
            seen_tids.add(tid)
            seen_hashes.add(res["logical_hash"])
            chosen.append(res)
            taken += 1
        return taken

    for plan in plans:
        got_long = take(plan["long_pool"], plan["want_long"])
        got_short = take(plan["short_pool"], plan["want_short"])
        deficit = plan["target_n"] - (got_long + got_short)
        if deficit > 0:
            # Fill any rare conversion rejection from remaining converted long then short pool
            deficit -= take(plan["long_pool"] + plan["short_pool"], deficit)
        if deficit > 0:
            raise ContractError(
                f"Failed to fill stratum target_n={plan['target_n']} (got {plan['target_n'] - deficit}); "
                f"increase buffer_mult"
            )
    return chosen


def _materialize_bundle(
    dest: Path,
    shared_images: Path,
    chosen_results: list[dict],
    *,
    stage_label: str,
    seed: int,
    source_rows: int,
    eligible_unseen: int,
    complete_pool: bool,
    staged_shards: int,
    renderer_cfg: dict,
    renderer_meta: dict,
    extra_selection_meta: dict,
) -> dict:
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(shared_images, dest), dest / "images")

    train_path = dest / "train.jsonl"
    selected: list[dict] = []
    domain_counts: Counter = Counter()
    horizon_counts: Counter = Counter()
    geometry: Counter = Counter()
    unique_images: set[str] = set()
    source_reasoning_turns = rendered_reasoning_turns = 0
    processed_images = supervised_tokens = prompt_tokens = steps_count = 0

    with train_path.open("w", encoding="utf-8", buffering=1024 * 1024) as out_f:
        for res in chosen_results:
            cand = res["candidate"]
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
            horizon_counts["ge6" if cand["n_asst"] >= 6 else "1_to_5"] += 1
            selected.append({k: v for k, v in cand.items() if k != "local_path"} | {
                "source_trace_hash": res["logical_hash"],
                "source_image_hashes": res["image_hashes"],
                "step_count": len(records),
                "source_reasoning_turns": res["source_reasoning_turns"],
            })

    selection = {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "source_revision": SOURCE_REVISION,
        "stage": "slora",
        "stage2_bundle": stage_label,
        "requested_trajectories": len(chosen_results),
        "selected_trajectories": len(selected),
        "source_rows": source_rows,
        "unseen_eligible_candidates": eligible_unseen,
        "domain_counts": dict(sorted(domain_counts.items())),
        "horizon_counts": dict(sorted(horizon_counts.items())),
        "seed": seed,
        "complete_source_pool": complete_pool,
        "staged_shards": staged_shards,
        **extra_selection_meta,
        "selected": selected,
    }
    selected_path = dest / "selected-trajectories.json"
    write_json(selected_path, selection)
    sel_hash = hash_file(selected_path)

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
        "stage2_bundle": stage_label,
        "data_manifest_hash": sel_hash,
        "selected_manifest_hash": sel_hash,
        "selected_manifest_path": selected_path.name,
        "export_hash": hash_file(train_path),
        "sample_count": steps_count,
        "trajectory_count": len(selected),
        "selected_trajectory_ids": [r["trajectory_id"] for r in selected],
        "complete_source_pool": complete_pool,
        "selection_seed": seed,
        "domain_counts": dict(sorted(domain_counts.items())),
        "horizon_counts": dict(sorted(horizon_counts.items())),
        "source_reasoning_turns": source_reasoning_turns,
        "rendered_reasoning_turns": rendered_reasoning_turns,
        "image_count": processed_images,
        "unique_image_count": len(unique_images),
        "supervised_tokens": supervised_tokens,
        "prompt_tokens": prompt_tokens,
        **renderer_meta,
        "protocol": protocol,
    }
    write_json(dest / "train.jsonl.manifest.json", metadata)
    return {
        "bundle": stage_label,
        "dir": str(dest),
        "trajectories": len(selected),
        "turns": steps_count,
        "mean_turns": round(steps_count / max(len(selected), 1), 2),
        "supervised_tokens": supervised_tokens,
        "prompt_tokens": prompt_tokens,
        "unique_parents": len({r["parent_id"] for r in selected}),
        "domain_counts": dict(sorted(domain_counts.items())),
        "horizon_counts": dict(sorted(horizon_counts.items())),
        "ge6_fraction": round(horizon_counts["ge6"] / max(len(selected), 1), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-root", required=True)
    parser.add_argument("--stage1-manifest", required=True)
    parser.add_argument("--source-catalog", default="configs/data/scalecua-source.json")
    parser.add_argument("--renderer-config", default="configs/data/renderer.paper-reasoning.json")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shard-index", type=int, default=None,
                        help="Optional multi-node shard index [0, shard-count) for parallel cache population.")
    parser.add_argument("--shard-count", type=int, default=1,
                        help="Total multi-node shards when --shard-index is used.")
    parser.add_argument("--finalize-only", action="store_true",
                        help="Read cached conversions, convert any missing items, and materialize all 7 bundles.")
    parser.add_argument("--cua-checkout", required=True)
    parser.add_argument("--processor-path", required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    s1_manifest = load_config(args.stage1_manifest)
    stage1_used = {r["trajectory_id"] for r in s1_manifest["selected"]}
    print(f"[Stage 2 Export] Stage 1 exclusion set: {len(stage1_used)} trajs", flush=True)

    shards, complete_pool = verified_shards_parallel(args.source_catalog, args.shard_root, args.workers)
    print(f"[Stage 2 Export] Verified {len(shards)} shards (complete_pool={complete_pool}) in {time.monotonic()-t0:.1f}s", flush=True)

    t_scan = time.monotonic()
    source_rows = 0
    unseen_cands: list[dict] = []
    filtered: Counter = Counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(shards))) as pool:
        for n_rows, shard_cands, shard_filt in pool.map(_scan_unseen_shard, [(s, stage1_used) for s in shards]):
            source_rows += n_rows
            unseen_cands.extend(shard_cands)
            filtered.update(shard_filt)
    print(
        f"[Stage 2 Export] Scanned {source_rows} rows -> {len(unseen_cands)} strictly Stage-1-disjoint unseen eligible trajs "
        f"in {time.monotonic()-t_scan:.1f}s",
        flush=True,
    )

    by_domain: dict[str, list[dict]] = defaultdict(list)
    for c in unseen_cands:
        by_domain[c["domain"]].append(c)

    rng = random.Random(args.seed)

    # 1. Hold out family-disjoint validation parents FIRST
    val_parents: set[str] = set()
    val_office_plans: list[dict] = []
    for d in OFFICE_DOMAINS:
        ps, pcands = _holdout_domain_val_parents(by_domain[d], target_val=16, min_parents=2, rng=rng)
        val_parents.update(ps)
        val_office_plans.append(_horizon_stratum_plan(pcands, target_n=16, long_frac=0.75, rng=rng))

    ps_ma, pcands_ma = _holdout_domain_val_parents(by_domain["multi_apps"], target_val=48, min_parents=5, rng=rng)
    val_parents.update(ps_ma)
    val_multiapp_plans = [_horizon_stratum_plan(pcands_ma, target_n=48, long_frac=0.80, rng=rng)]

    val_nontarget_plans: list[dict] = []
    for d in NONTARGET_DOMAINS:
        ps, pcands = _holdout_domain_val_parents(by_domain[d], target_val=8, min_parents=2, rng=rng)
        val_parents.update(ps)
        val_nontarget_plans.append(_horizon_stratum_plan(pcands, target_n=8, long_frac=0.70, rng=rng))

    # Build strict val-family-disjoint Stage 2 train pool
    train_pool_by_dom: dict[str, list[dict]] = defaultdict(list)
    for c in unseen_cands:
        if c["parent_id"] not in val_parents:
            train_pool_by_dom[c["domain"]].append(c)
    train_pool_counts = {d: len(train_pool_by_dom[d]) for d in ALL_DOMAINS}
    print(
        f"[Stage 2 Export] Held out {len(val_parents)} val parent families; "
        f"remaining train pool = {sum(train_pool_counts.values())} trajs: {train_pool_counts}",
        flush=True,
    )

    # 2. Plan Stage 2 train splits (1,280 trajs each; 920 target + 360 replay for specialists)
    rng_off = random.Random(args.seed + 101)
    spec_office_plans = [
        _horizon_stratum_plan(train_pool_by_dom["libreoffice_calc"], 307, 0.80, rng_off),
        _horizon_stratum_plan(train_pool_by_dom["libreoffice_impress"], 307, 0.80, rng_off),
        _horizon_stratum_plan(train_pool_by_dom["libreoffice_writer"], 306, 0.80, rng_off),
    ]
    non_office_counts = {d: len(train_pool_by_dom[d]) for d in (*MULTIAPP_DOMAINS, *NONTARGET_DOMAINS)}
    for d, q in _proportional_quotas(non_office_counts, 360).items():
        spec_office_plans.append(_horizon_stratum_plan(train_pool_by_dom[d], q, 0.75, rng_off))

    rng_ma = random.Random(args.seed + 202)
    spec_multiapp_plans = [
        _horizon_stratum_plan(train_pool_by_dom["multi_apps"], 920, 0.80, rng_ma),
    ]
    non_ma_counts = {d: len(train_pool_by_dom[d]) for d in (*OFFICE_DOMAINS, *NONTARGET_DOMAINS)}
    for d, q in _proportional_quotas(non_ma_counts, 360).items():
        spec_multiapp_plans.append(_horizon_stratum_plan(train_pool_by_dom[d], q, 0.75, rng_ma))

    rng_ctrl = random.Random(args.seed + 303)
    ctrl_plans = []
    for d, q in _proportional_quotas(train_pool_counts, 1280).items():
        ctrl_plans.append(_horizon_stratum_plan(train_pool_by_dom[d], q, 0.80, rng_ctrl))

    # 3. Collect unique candidate union across all 6 primary bundles
    cand_union: dict[str, dict] = {}
    all_plan_lists = [
        val_office_plans,
        val_multiapp_plans,
        val_nontarget_plans,
        spec_office_plans,
        spec_multiapp_plans,
        ctrl_plans,
    ]
    for plist in all_plan_lists:
        for plan in plist:
            for c in plan["long_pool"] + plan["short_pool"]:
                cand_union[c["trajectory_id"]] = c

    print(f"[Stage 2 Export] Unique candidate union to convert ONCE: {len(cand_union)} trajs", flush=True)

    renderer_cfg = load_config(args.renderer_config)
    renderer_cfg["cua_checkout"] = args.cua_checkout
    renderer_cfg["processor_path"] = args.processor_path

    main_renderer = NativeRenderer(renderer_cfg)
    renderer_meta = {
        "processor_revision": main_renderer.processor_revision,
        "processor_files": main_renderer.processor_files,
        "adapter_config_hash": main_renderer.adapter_config_hash,
        "cua_revision": main_renderer.cua_revision,
    }
    del main_renderer

    out_root = Path(args.output_root)
    shared_dir = out_root / "shared-export"
    shared_images = shared_dir / "images"
    cache_dir = shared_dir / "cache"
    shared_images.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(tid: str) -> Path:
        h = hashlib.sha256(tid.encode("utf-8")).hexdigest()
        return cache_dir / f"{h}.json"

    def convert_batch(cands_list: list[dict], label: str, *, load_results: bool = True) -> dict[str, dict]:
        t_c = time.monotonic()
        res_map: dict[str, dict] = {}
        todo: list[dict] = []
        cached_cnt = 0
        for c in cands_list:
            cp = _cache_path(c["trajectory_id"])
            if cp.is_file():
                cached_cnt += 1
                if load_results:
                    res_map[c["trajectory_id"]] = json.loads(cp.read_text(encoding="utf-8"))
            else:
                todo.append(c)
        print(f"[{label}] total={len(cands_list)} cached={cached_cnt} todo={len(todo)}", flush=True)
        if not todo:
            return res_map

        ok_cnt = fail_cnt = 0
        fail_reasons: Counter = Counter()
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(renderer_cfg, str(shared_dir)),
        ) as pool:
            for idx, res in enumerate(pool.map(_convert_candidate, todo, chunksize=2), 1):
                tid = res["candidate"]["trajectory_id"]
                cp = _cache_path(tid)
                tmp = cache_dir / f".{cp.stem}.{os.getpid()}.tmp"
                tmp.write_text(json.dumps(res), encoding="utf-8")
                os.replace(tmp, cp)
                if load_results:
                    res_map[tid] = res
                if res["ok"]:
                    ok_cnt += 1
                else:
                    fail_cnt += 1
                    fail_reasons[res["reason"]] += 1
                if idx % 100 == 0 or idx == len(todo):
                    print(
                        f"[{label}] Converted {idx}/{len(todo)} (ok={ok_cnt}, fail={fail_cnt}, "
                        f"{time.monotonic()-t_c:.1f}s)",
                        flush=True,
                    )
        if fail_cnt:
            print(f"[{label}] Rejection breakdown: {dict(fail_reasons)}", flush=True)
        return res_map

    ordered_union = [cand_union[k] for k in sorted(cand_union)]
    if args.shard_index is not None:
        my_slice = [c for i, c in enumerate(ordered_union) if i % args.shard_count == args.shard_index]
        convert_batch(my_slice, f"Shard {args.shard_index}/{args.shard_count}", load_results=False)
        print(
            f"[Stage 2 Export] Shard {args.shard_index}/{args.shard_count} DONE in {time.monotonic()-t0:.1f}s "
            f"({len(my_slice)} trajs)",
            flush=True,
        )
        return 0

    converted = convert_batch(ordered_union, "Pass 1: Train+Val", load_results=True)

    # 4. Select exact splits from converted pool
    val_office_res = _select_from_plan(val_office_plans, converted)
    val_multiapp_res = _select_from_plan(val_multiapp_plans, converted)
    val_nontarget_res = _select_from_plan(val_nontarget_plans, converted)
    spec_office_res = _select_from_plan(spec_office_plans, converted)
    spec_multiapp_res = _select_from_plan(spec_multiapp_plans, converted)
    ctrl_res = _select_from_plan(ctrl_plans, converted)

    # 5. Build router_val_300 (100 office, 100 multi_apps, 100 general) 100% disjoint from all 3 train splits!
    all_train_tids = {
        r["candidate"]["trajectory_id"]
        for r in (spec_office_res + spec_multiapp_res + ctrl_res)
    }
    rng_router = random.Random(args.seed + 404)
    router_extra_cands: list[dict] = []
    router_base: dict[str, list[dict]] = {
        "office": list(val_office_res),
        "multi_apps": list(val_multiapp_res),
        "general": list(val_nontarget_res),
    }
    router_extra_pools: dict[str, list[dict]] = {}
    for route, base_list in router_base.items():
        already = {r["candidate"]["trajectory_id"] for r in base_list}
        extra = [
            c for c in unseen_cands
            if _route_label(c["domain"]) == route
            and c["trajectory_id"] not in all_train_tids
            and c["trajectory_id"] not in already
        ]
        # Prefer val-parent unseen trajectories first, then remaining unused train-pool trajectories
        extra_val_p = [c for c in extra if c["parent_id"] in val_parents]
        extra_other = [c for c in extra if c["parent_id"] not in val_parents]
        rng_router.shuffle(extra_val_p)
        rng_router.shuffle(extra_other)
        ordered_extra = (extra_val_p + extra_other)[:80]
        router_extra_pools[route] = ordered_extra
        for c in ordered_extra:
            if c["trajectory_id"] not in converted:
                router_extra_cands.append(c)

    if router_extra_cands:
        converted.update(convert_batch(router_extra_cands, "Pass 2: Router-Val Extras"))

    router_rows: list[dict] = []
    for route in ("office", "multi_apps", "general"):
        picked = list(router_base[route])
        seen_hashes = {r["logical_hash"] for r in picked}
        seen_tids = {r["candidate"]["trajectory_id"] for r in picked}
        for c in router_extra_pools[route]:
            if len(picked) >= 100:
                break
            tid = c["trajectory_id"]
            if tid in seen_tids:
                continue
            res = converted.get(tid)
            if not res or not res.get("ok") or res["logical_hash"] in seen_hashes:
                continue
            seen_tids.add(tid)
            seen_hashes.add(res["logical_hash"])
            picked.append(res)
        if len(picked) != 100:
            raise ContractError(f"router_val_300 class {route} got only {len(picked)}/100 trajectories")
        for res in picked:
            cand = res["candidate"]
            step0 = res["records"][0]
            router_rows.append({
                "trajectory_id": cand["trajectory_id"],
                "task_id": cand["task_id"],
                "parent_id": cand["parent_id"],
                "domain": cand["domain"],
                "true_route": route,
                "n_asst": cand["n_asst"],
                "user_instruction": res["user_instruction"],
                "step0_image_path": step0["image_paths"][0],
                "step0_image_hash": step0["image_hashes"][0],
            })

    # 6. Strict provenance & disjointness assertions BEFORE writing bundles
    val_all = val_office_res + val_multiapp_res + val_nontarget_res
    train_all = spec_office_res + spec_multiapp_res + ctrl_res
    all_exported_tids = {r["candidate"]["trajectory_id"] for r in (val_all + train_all)} | {r["trajectory_id"] for r in router_rows}
    if all_exported_tids & stage1_used:
        raise ContractError("FATAL: Stage 1 overlap detected in Stage 2 bundles!")
    val_parent_set = {r["candidate"]["parent_id"] for r in val_all}
    train_parent_set = {r["candidate"]["parent_id"] for r in train_all}
    if val_parent_set & train_parent_set:
        raise ContractError("FATAL: Parent family overlap between Stage 2 Val and Stage 2 Train!")
    if {r["trajectory_id"] for r in router_rows} & all_train_tids:
        raise ContractError("FATAL: Overlap between router_val_300 and Stage 2 Train!")

    assert sum(1 for r in spec_office_res if r["candidate"]["domain"] in OFFICE_DOMAINS) == 920
    assert sum(1 for r in spec_office_res if r["candidate"]["domain"] not in OFFICE_DOMAINS) == 360
    assert sum(1 for r in spec_multiapp_res if r["candidate"]["domain"] in MULTIAPP_DOMAINS) == 920
    assert sum(1 for r in spec_multiapp_res if r["candidate"]["domain"] not in MULTIAPP_DOMAINS) == 360
    assert len(ctrl_res) == 1280
    assert len(val_office_res) == 48 and len(val_multiapp_res) == 48 and len(val_nontarget_res) == 48
    assert len(router_rows) == 300

    # 7. Materialize all 6 SFT/Val bundles + router_val_300
    common_kw = dict(
        shared_images=shared_images,
        seed=args.seed,
        source_rows=source_rows,
        eligible_unseen=len(unseen_cands),
        complete_pool=complete_pool,
        staged_shards=len(shards),
        renderer_cfg=renderer_cfg,
        renderer_meta=renderer_meta,
    )
    summaries = {
        "val_office": _materialize_bundle(
            out_root / "val_office", chosen_results=val_office_res, stage_label="val_office",
            extra_selection_meta={"split_kind": "val_family_disjoint", "target_domains": list(OFFICE_DOMAINS)},
            **common_kw,
        ),
        "val_multiapp": _materialize_bundle(
            out_root / "val_multiapp", chosen_results=val_multiapp_res, stage_label="val_multiapp",
            extra_selection_meta={"split_kind": "val_family_disjoint", "target_domains": list(MULTIAPP_DOMAINS)},
            **common_kw,
        ),
        "val_nontarget": _materialize_bundle(
            out_root / "val_nontarget", chosen_results=val_nontarget_res, stage_label="val_nontarget",
            extra_selection_meta={"split_kind": "val_family_disjoint", "target_domains": list(NONTARGET_DOMAINS)},
            **common_kw,
        ),
        "specialist_office": _materialize_bundle(
            out_root / "specialist_office", chosen_results=spec_office_res, stage_label="specialist_office",
            extra_selection_meta={
                "split_kind": "train_specialist",
                "target_domains": list(OFFICE_DOMAINS),
                "target_count": 920,
                "replay_count": 360,
                "horizon_long_target_fraction": 0.80,
            },
            **common_kw,
        ),
        "specialist_multiapp": _materialize_bundle(
            out_root / "specialist_multiapp", chosen_results=spec_multiapp_res, stage_label="specialist_multiapp",
            extra_selection_meta={
                "split_kind": "train_specialist",
                "target_domains": list(MULTIAPP_DOMAINS),
                "target_count": 920,
                "replay_count": 360,
                "horizon_long_target_fraction": 0.80,
            },
            **common_kw,
        ),
        "general_matched_ctrl": _materialize_bundle(
            out_root / "general_matched_ctrl", chosen_results=ctrl_res, stage_label="general_matched_ctrl",
            extra_selection_meta={
                "split_kind": "train_matched_control",
                "target_domains": list(ALL_DOMAINS),
                "horizon_long_target_fraction": 0.80,
            },
            **common_kw,
        ),
    }

    router_dir = out_root / "router_val_300"
    shutil.rmtree(router_dir, ignore_errors=True)
    router_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(shared_images, router_dir), router_dir / "images")
    with (router_dir / "router_eval.jsonl").open("w", encoding="utf-8") as rf:
        for row in router_rows:
            rf.write(canonical_json(row) + "\n")
    router_summary = {
        "dir": str(router_dir),
        "count": len(router_rows),
        "route_counts": dict(sorted(Counter(r["true_route"] for r in router_rows).items())),
        "domain_counts": dict(sorted(Counter(r["domain"] for r in router_rows).items())),
        "nonempty_instructions": sum(1 for r in router_rows if r["user_instruction"]),
        "overlap_with_stage1": 0,
        "overlap_with_stage2_train": 0,
    }
    write_json(router_dir / "router_eval.manifest.json", router_summary)

    final_summary = {
        "schema_version": 1,
        "seed": args.seed,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "stage1_excluded_trajectories": len(stage1_used),
        "unseen_eligible_pool": len(unseen_cands),
        "unique_candidates_converted": len(converted),
        "unique_shared_pngs": len(list(shared_images.glob("*.png"))),
        "disjointness_checks": {
            "stage1_overlap": 0,
            "val_train_parent_overlap": 0,
            "router_train_trajectory_overlap": 0,
            "val_parent_families_held_out": len(val_parent_set),
        },
        "bundles": summaries,
        "router_val_300": router_summary,
    }
    write_json(out_root / "stage2-export-summary.json", final_summary)
    print("\n=== STAGE 2 SINGLE-PASS EXPORT COMPLETE ===", flush=True)
    print(json.dumps(final_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
