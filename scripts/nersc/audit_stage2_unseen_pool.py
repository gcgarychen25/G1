#!/usr/bin/env python3
"""Audit the exact Stage-1-disjoint unseen eligible gpt5_5 trajectory pool on Perlmutter.

Reuses g1.data.scalecua.metadata_filter & source_parent_id for 100% identical
eligibility semantics to Stage 1, reporting exact per-domain unseen counts,
unique parent families (overall and disjoint from Stage 1), and turn-length
histograms (1-5, 6-10, 11-20, 21+ turns).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1.data.scalecua import _json, metadata_filter, source_parent_id


def _scan_one(args: tuple[str, str, set[str]]) -> list[tuple[str, int, str, str]]:
    sp_str, rel_path, used_ids = args
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(sp_str)
    out = []
    row_idx = 0
    for batch in pf.iter_batches(batch_size=128, columns=["metadata", "messages"]):
        for raw in batch.to_pylist():
            try:
                reason, meta, msgs = metadata_filter(raw)
            except Exception:
                reason, meta, msgs = "invalid", None, None
            if not reason and meta is not None:
                tid = f"{rel_path}#row={row_idx}"
                if tid not in used_ids:
                    others = meta["others"]
                    dom = str(others.get("domain", "unknown"))
                    task_id = str(others["task_id"])
                    parent = source_parent_id(task_id)
                    m_list = msgs if isinstance(msgs, list) else _json(raw.get("messages"))
                    asst = [m for m in (m_list or []) if isinstance(m, dict) and m.get("role") == "assistant"]
                    has_cot = any(bool(m.get("reasoning_content")) for m in asst)
                    if has_cot and len(asst) > 0:
                        out.append((dom, len(asst), parent, tid))
            row_idx += 1
    return out


def main() -> int:
    sel_path = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/export-gpt55-5k-reasoning/selected-trajectories.json"
    )
    raw_dir = Path(
        sys.argv[2]
        if len(sys.argv) > 2
        else "/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/raw-shards/desktop/use/train/desktop.use.train.gpt5_5"
    )
    out_json = Path(
        sys.argv[3]
        if len(sys.argv) > 3
        else "/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/stage2-unseen-pool-audit.json"
    )

    sel = json.loads(sel_path.read_text())
    used_ids = {r["trajectory_id"] for r in sel["selected"]}
    used_parents = {r["parent_id"] for r in sel["selected"] if r.get("parent_id")}
    shards = sorted(raw_dir.glob("shard-*.parquet"))
    print(f"Stage 1 used: {len(used_ids)} trajs ({len(used_parents)} parents) | Scanning {len(shards)} shards...", flush=True)

    tasks = [(str(sp), f"desktop/use/train/desktop.use.train.gpt5_5/{sp.name}", used_ids) for sp in shards]
    dom_counts: Counter[str] = Counter()
    dom_buckets: dict[str, Counter[str]] = defaultdict(Counter)
    dom_turns: dict[str, list[int]] = defaultdict(list)
    dom_parents: dict[str, set[str]] = defaultdict(set)
    dom_new_parents: dict[str, set[str]] = defaultdict(set)
    dom_new_parent_trajs: Counter[str] = Counter()

    with ProcessPoolExecutor(max_workers=16) as pool:
        for res in pool.map(_scan_one, tasks):
            for dom, n_asst, parent, tid in res:
                dom_counts[dom] += 1
                dom_turns[dom].append(n_asst)
                dom_parents[dom].add(parent)
                if parent not in used_parents:
                    dom_new_parents[dom].add(parent)
                    dom_new_parent_trajs[dom] += 1
                if n_asst <= 5:
                    b = "1-5"
                elif n_asst <= 10:
                    b = "6-10"
                elif n_asst <= 20:
                    b = "11-20"
                else:
                    b = "21+"
                dom_buckets[dom][b] += 1

    tot = sum(dom_counts.values())
    print(f"\n=== EXACT UNSEEN ELIGIBLE GPT5_5 + <think> POOL: {tot} TRAJECTORIES ===")
    print(
        f"  {'Domain':22s} | {'Unseen':>6} | {'Parents':>7} | {'NewFamT':>7} | "
        f"{'1-5t':>5} | {'6-10t':>5} | {'11-20t':>6} | {'21+t':>5} | {'>=6t':>6} | {'>=8t':>6} | {'MeanT':>5}"
    )
    per_domain = {}
    for d in sorted(dom_counts):
        c = dom_counts[d]
        bk = dom_buckets[d]
        ge6 = sum(1 for t in dom_turns[d] if t >= 6)
        ge8 = sum(1 for t in dom_turns[d] if t >= 8)
        mt = sum(dom_turns[d]) / c
        print(
            f"  {d:22s} | {c:>6} | {len(dom_parents[d]):>7} | {dom_new_parent_trajs[d]:>7} | "
            f"{bk['1-5']:>5} | {bk['6-10']:>5} | {bk['11-20']:>6} | {bk['21+']:>5} | {ge6:>6} | {ge8:>6} | {mt:5.1f}"
        )
        per_domain[d] = {
            "unseen": c,
            "unique_parents": len(dom_parents[d]),
            "stage1_disjoint_parents": len(dom_new_parents[d]),
            "stage1_disjoint_parent_trajs": dom_new_parent_trajs[d],
            "buckets": dict(bk),
            "ge6_turns": ge6,
            "ge8_turns": ge8,
            "mean_turns": round(mt, 2),
        }

    office_doms = ("libreoffice_calc", "libreoffice_impress", "libreoffice_writer")
    office_tot = sum(dom_counts[d] for d in office_doms)
    office_ge6 = sum(per_domain[d]["ge6_turns"] for d in office_doms if d in per_domain)
    office_ge8 = sum(per_domain[d]["ge8_turns"] for d in office_doms if d in per_domain)
    ma_tot = dom_counts["multi_apps"]
    ma_ge6 = per_domain.get("multi_apps", {}).get("ge6_turns", 0)
    ma_ge8 = per_domain.get("multi_apps", {}).get("ge8_turns", 0)
    print(f"\nLibreOffice Suite (calc+impress+writer): unseen={office_tot}, >=6t={office_ge6}, >=8t={office_ge8}")
    print(f"multi_apps:                              unseen={ma_tot}, >=6t={ma_ge6}, >=8t={ma_ge8}")

    summary = {
        "stage1_used_trajectories": len(used_ids),
        "stage1_used_parents": len(used_parents),
        "total_unseen_eligible": tot,
        "per_domain": per_domain,
        "office_suite": {"unseen": office_tot, "ge6_turns": office_ge6, "ge8_turns": office_ge8},
        "multi_apps": {"unseen": ma_tot, "ge6_turns": ma_ge6, "ge8_turns": ma_ge8},
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved audit receipt to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
