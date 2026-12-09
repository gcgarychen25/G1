#!/usr/bin/env python3
"""Deterministically split official eval64 into two domain-stratified 32-task halves.

Half A (32 tasks) and Half B (32 tasks) are strictly disjoint, domain-balanced across all
10 OSWorld apps, and ordered heavy-domains-first (`multi_apps`, `gimp`, `libreoffice_*`)
to eliminate tail stragglers when filling 32 concurrent OSWorld containers on `n2-standard-32`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPLITS_JSON = REPO_ROOT / "configs" / "eval" / "osworld-stage3-splits.json"

DOMAIN_PRIORITY = {
    "multi_apps": 0,
    "gimp": 1,
    "libreoffice_impress": 2,
    "libreoffice_calc": 3,
    "libreoffice_writer": 4,
    "chrome": 5,
    "thunderbird": 6,
    "vs_code": 7,
    "vlc": 8,
    "os": 9,
}


def split_eval64_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically deal 64 official eval64 tasks round-robin by (domain, task_id)."""
    if len(rows) != 64:
        raise ValueError(f"Expected 64 eval64 rows, got {len(rows)}")
    seen = {r["task_id"] for r in rows}
    if len(seen) != 64:
        raise ValueError(f"Duplicate task_id in eval64 (unique={len(seen)})")

    ordered = sorted(rows, key=lambda r: (str(r["domain"]), str(r["task_id"])))
    half_a: list[dict[str, Any]] = []
    half_b: list[dict[str, Any]] = []
    for idx, row in enumerate(ordered):
        if idx % 2 == 0:
            half_a.append(dict(row))
        else:
            half_b.append(dict(row))

    # Heavy domains first so 32-container waves finish tightly without long multi_apps tails.
    sort_key = lambda r: (DOMAIN_PRIORITY.get(str(r["domain"]), 99), str(r["task_id"]))
    half_a.sort(key=sort_key)
    half_b.sort(key=sort_key)
    return half_a, half_b


def write_osworld_parquet(rows: list[dict[str, Any]], out_path: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = [{"env_key": f"lite.osworld@{r['task_id']}", "split": "eval"} for r in rows]
    tbl = pa.Table.from_pydict({"metadata": meta})
    pq.write_table(tbl, out_path)
    return out_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_eval64_halves(splits_json: Path, out_dir: Path) -> dict[str, Any]:
    data = json.loads(splits_json.read_text(encoding="utf-8"))
    eval64 = list(data["eval64"])
    half_a, half_b = split_eval64_rows(eval64)

    out_dir.mkdir(parents=True, exist_ok=True)
    pq_a = write_osworld_parquet(half_a, out_dir / "eval64_half_a.parquet")
    pq_b = write_osworld_parquet(half_b, out_dir / "eval64_half_b.parquet")
    pq_all = write_osworld_parquet(half_a + half_b, out_dir / "eval64_all64.parquet")

    manifest = {
        "schema_version": 1,
        "source_splits_json": str(splits_json),
        "total_tasks": len(eval64),
        "half_a": {
            "count": len(half_a),
            "parquet": str(pq_a),
            "sha256": sha256_file(pq_a),
            "domain_counts": dict(sorted(Counter(r["domain"] for r in half_a).items())),
            "task_ids": [r["task_id"] for r in half_a],
        },
        "half_b": {
            "count": len(half_b),
            "parquet": str(pq_b),
            "sha256": sha256_file(pq_b),
            "domain_counts": dict(sorted(Counter(r["domain"] for r in half_b).items())),
            "task_ids": [r["task_id"] for r in half_b],
        },
        "all64_parquet": str(pq_all),
        "disjoint_verified": not (
            {r["task_id"] for r in half_a} & {r["task_id"] for r in half_b}
        ),
    }
    manifest_path = out_dir / "eval64_halves_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-json", type=Path, default=DEFAULT_SPLITS_JSON)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_eval64_halves(args.splits_json, args.out_dir)
    print(
        f"Built eval64 halves: A={manifest['half_a']['count']} ({manifest['half_a']['domain_counts']}), "
        f"B={manifest['half_b']['count']} ({manifest['half_b']['domain_counts']}), "
        f"disjoint={manifest['disjoint_verified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
