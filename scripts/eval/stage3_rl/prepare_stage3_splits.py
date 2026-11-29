#!/usr/bin/env python3
"""Freeze a reproducible, zero-leakage 3-way stratified split of official Lite.OSWorld (328 tasks).

Splits:
  1. eval64      ( 64 tasks): Frozen Dev / Model-Selection split, bit-identical to Stage 0-2
                              selection64.json (seed "g1-cua-step1-eval64-20261127").
  2. rl_train164 (164 tasks): Strictly disjoint Stage 3 Online RL Training Pool, further
                              partitioned into 10 stratified 16-task waves (wave_00..wave_09)
                              plus 4 reserve tasks, with slow/heavy domains scheduled first.
  3. test100     (100 tasks): Strictly Untouched Held-Out OOD Final Test Set (opened ONCE in
                              Stage 4), never seen by SFT, RL, or checkpoint selection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

OFFICIAL_CATALOG_SHA256 = "c6fea2868e34d46f65d4d1c590bbd03366be52e4b7dbb75faca722b1b9ee3937"
EVAL64_SEED = "g1-cua-step1-eval64-20261127"
STAGE3_SPLIT_SEED = "g1-stage3-split-v1"

# Schedule slower / longer-horizon domains first inside every wave so straggler
# multi_apps / gimp / libreoffice tasks do not cause idle tail drain across workers.
DOMAIN_WAVE_PRIORITY: dict[str, int] = {
    "multi_apps": 0,
    "gimp": 1,
    "vs_code": 2,
    "libreoffice_calc": 3,
    "libreoffice_impress": 4,
    "libreoffice_writer": 5,
    "vlc": 6,
    "thunderbird": 7,
    "os": 8,
    "chrome": 9,
}


def hamilton_quotas(strata_sizes: dict[str, int], target_size: int, *, min_per_stratum: int = 1) -> dict[str, int]:
    """Exact largest-remainder (Hamilton) proportional allocation across strata."""
    pool_size = sum(strata_sizes.values())
    if pool_size < target_size:
        raise ValueError(f"Pool size {pool_size} < requested {target_size}")
    if target_size < min_per_stratum * len(strata_sizes):
        raise ValueError(
            f"Requested {target_size} < min_per_stratum ({min_per_stratum}) * num_strata ({len(strata_sizes)})"
        )

    exact = {d: target_size * n / pool_size for d, n in strata_sizes.items()}
    quota = {d: min(strata_sizes[d], max(min_per_stratum, int(exact[d]))) for d in strata_sizes}
    remainder = target_size - sum(quota.values())

    if remainder > 0:
        ranked = sorted(
            [d for d in strata_sizes if quota[d] < strata_sizes[d]],
            key=lambda d: (exact[d] - quota[d], strata_sizes[d], d),
            reverse=True,
        )
        for d in ranked[:remainder]:
            quota[d] += 1
    elif remainder < 0:
        ranked = sorted(
            [d for d in strata_sizes if quota[d] > min_per_stratum],
            key=lambda d: (exact[d] - quota[d], d),
        )
        for d in ranked[: (-remainder)]:
            quota[d] -= 1

    assert sum(quota.values()) == target_size, f"Quota sum {sum(quota.values())} != {target_size}"
    for d, q in quota.items():
        assert 0 <= q <= strata_sizes[d], f"Quota {q} out of bounds for {d} ({strata_sizes[d]})"
    return quota


def load_official_catalog(catalog_path: Path, *, verify_sha256: bool = True) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    """Load eligible rows from pinned Lite.OSWorld eval.jsonl grouped by domain."""
    raw_bytes = catalog_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if verify_sha256 and actual_sha != OFFICIAL_CATALOG_SHA256:
        raise ValueError(
            f"Lite.OSWorld eval catalog SHA-256 mismatch: {actual_sha} != {OFFICIAL_CATALOG_SHA256}"
        )

    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        metadata = row["metadata"]
        others = metadata["others"]
        if others.get("exclude_reason"):
            continue
        domain = others["domain"]
        strata[domain].append({
            "domain": domain,
            "osworld_id": metadata["osworld_id"],
            "task_id": row["task_id"],
            "instruction": row.get("instruction", row.get("task", metadata.get("instruction", ""))),
            "has_chrome_open_tabs": any(
                step.get("type") == "chrome_open_tabs"
                for step in (others.get("config") or [])
                if isinstance(step, dict)
            ),
        })
    return actual_sha, dict(sorted(strata.items()))


def _hash_rank(seed: str, osworld_id: str) -> bytes:
    return hashlib.sha256(f"{seed}:{osworld_id}".encode("utf-8")).digest()


def _order_for_execution(rows: list[dict[str, Any]], seed: str) -> list[dict[str, Any]]:
    """Deterministic shuffle within heavy/light tiers so slow domains launch first."""
    ordered = list(rows)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    ordered.sort(key=lambda r: (0 if DOMAIN_WAVE_PRIORITY.get(r["domain"], 5) <= 4 else 1))
    return ordered


def build_stage3_splits(
    strata: dict[str, list[dict[str, Any]]],
    *,
    eval_size: int = 64,
    test_size: int = 100,
    wave_size: int = 16,
    eval_seed: str = EVAL64_SEED,
    stage3_seed: str = STAGE3_SPLIT_SEED,
) -> dict[str, Any]:
    """Deterministically build disjoint eval64, rl_train164 (with stratified waves), and test100."""
    total_counts = {d: len(rows) for d, rows in sorted(strata.items())}
    total_tasks = sum(total_counts.values())
    if total_tasks < eval_size + test_size + wave_size:
        raise ValueError(f"Catalog too small ({total_tasks}) for eval={eval_size}, test={test_size}, wave={wave_size}")

    # 1. Exact reproduction of Stage 0-2 eval64 (must stay byte-for-byte identical!).
    eval_quota = hamilton_quotas(total_counts, eval_size, min_per_stratum=1)
    eval64_rows: list[dict[str, Any]] = []
    remaining_by_domain: dict[str, list[dict[str, Any]]] = {}

    for domain, rows in sorted(strata.items()):
        ranked = sorted(rows, key=lambda r: _hash_rank(eval_seed, r["osworld_id"]))
        q = eval_quota[domain]
        eval64_rows.extend(ranked[:q])
        remaining_by_domain[domain] = ranked[q:]

    eval64_rows = _order_for_execution(eval64_rows, eval_seed)

    # 2. Stratified split of remaining (total - eval_size) into untouched test100 & rl_train164.
    rem_counts = {d: len(rows) for d, rows in sorted(remaining_by_domain.items())}
    test_quota = hamilton_quotas(rem_counts, test_size, min_per_stratum=1)
    test100_rows: list[dict[str, Any]] = []
    rl_train_by_domain: dict[str, list[dict[str, Any]]] = {}

    for domain, rows in sorted(remaining_by_domain.items()):
        ranked = sorted(rows, key=lambda r: _hash_rank(stage3_seed, r["osworld_id"]))
        qt = test_quota[domain]
        test100_rows.extend(ranked[:qt])
        rl_train_by_domain[domain] = ranked[qt:]

    test100_rows = _order_for_execution(test100_rows, f"{stage3_seed}:test100")

    # 3. Partition rl_train164 into sequential stratified 16-task waves (wave_00..wave_K) + reserve.
    #    Each wave pulls proportionally from remaining rl_train tasks so wave_00 (Step 3.0) and
    #    every subsequent wave preserve the exact 10-domain OSWorld mix.
    wave_queues = {d: list(rows) for d, rows in sorted(rl_train_by_domain.items())}
    waves: list[dict[str, Any]] = []
    rl_train_ordered: list[dict[str, Any]] = []
    wave_idx = 0

    while sum(len(q) for q in wave_queues.values()) >= wave_size:
        avail_counts = {d: len(q) for d, q in wave_queues.items() if q}
        min_per = 1 if len(avail_counts) <= wave_size and all(n >= 1 for n in avail_counts.values()) else 0
        w_quota = hamilton_quotas(avail_counts, wave_size, min_per_stratum=min_per)
        w_rows: list[dict[str, Any]] = []
        for domain in sorted(w_quota):
            take = w_quota[domain]
            w_rows.extend(wave_queues[domain][:take])
            wave_queues[domain] = wave_queues[domain][take:]
        # Heavy domains first inside each wave to prevent straggler tail drain across 64 workers.
        w_rows = _order_for_execution(w_rows, f"{stage3_seed}:wave_{wave_idx:02d}")
        waves.append({
            "wave_id": f"wave_{wave_idx:02d}",
            "size": len(w_rows),
            "domain_counts": dict(sorted(Counter(r["domain"] for r in w_rows).items())),
            "tasks": w_rows,
        })
        rl_train_ordered.extend(w_rows)
        wave_idx += 1

    reserve_rows: list[dict[str, Any]] = []
    for domain in sorted(wave_queues):
        reserve_rows.extend(wave_queues[domain])
    reserve_rows = _order_for_execution(reserve_rows, f"{stage3_seed}:reserve")
    rl_train_ordered.extend(reserve_rows)

    # Strict disjointness & completeness invariants.
    eval_ids = {r["osworld_id"] for r in eval64_rows}
    train_ids = {r["osworld_id"] for r in rl_train_ordered}
    test_ids = {r["osworld_id"] for r in test100_rows}

    assert len(eval_ids) == eval_size
    assert len(test_ids) == test_size
    assert len(train_ids) == total_tasks - eval_size - test_size
    assert eval_ids.isdisjoint(train_ids), "Leakage between eval64 and rl_train!"
    assert eval_ids.isdisjoint(test_ids), "Leakage between eval64 and test100!"
    assert train_ids.isdisjoint(test_ids), "Leakage between rl_train and test100!"
    assert len(eval_ids | train_ids | test_ids) == total_tasks

    return {
        "schema_version": 1,
        "eval64_seed": eval_seed,
        "stage3_split_seed": stage3_seed,
        "eligible_total": total_tasks,
        "eligible_catalog": total_counts,
        "split_sizes": {
            "eval64": len(eval64_rows),
            "rl_train164": len(rl_train_ordered),
            "test100": len(test100_rows),
            "num_full_waves": len(waves),
            "wave_size": wave_size,
            "rl_train_reserve": len(reserve_rows),
        },
        "domain_table": {
            d: {
                "total": total_counts[d],
                "eval64": eval_quota[d],
                "rl_train164": len(rl_train_by_domain[d]),
                "test100": test_quota[d],
            }
            for d in sorted(total_counts)
        },
        "eval64": eval64_rows,
        "test100": test100_rows,
        "rl_train164": rl_train_ordered,
        "waves": waves,
        "rl_train_reserve": reserve_rows,
    }


def write_parquet(rows: list[dict[str, Any]], out_path: Path, *, split_label: str) -> None:
    import pandas as pd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "metadata": [
            {"env_key": f"lite.osworld@{row['task_id']}", "split": split_label}
            for row in rows
        ],
    }).to_parquet(out_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage Stage 3 OSWorld 3-way splits and wave parquets.")
    parser.add_argument("--cua-root", type=Path, help="Path to pinned cua-lite checkout containing eval.jsonl")
    parser.add_argument("--catalog", type=Path, help="Direct path to eval.jsonl (overrides --cua-root)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON manifest and parquets")
    parser.add_argument("--verify-selection64", type=Path, default=None, help="Verify eval64 matches archived selection64.json")
    parser.add_argument("--skip-sha-check", action="store_true", help="Skip official catalog SHA-256 check (tests only)")
    parser.add_argument("--skip-parquet", action="store_true", help="Write JSON manifest only")
    args = parser.parse_args()

    if args.catalog is not None:
        catalog_path = args.catalog
    elif args.cua_root is not None:
        catalog_path = args.cua_root / "lite/gym/envs/lite/osworld/data/eval.jsonl"
    else:
        raise ValueError("Must provide either --cua-root or --catalog")

    catalog_sha, strata = load_official_catalog(catalog_path, verify_sha256=not args.skip_sha_check)
    manifest = build_stage3_splits(strata)
    manifest["catalog_sha256"] = catalog_sha

    if args.verify_selection64 is not None:
        archived = json.loads(args.verify_selection64.read_text(encoding="utf-8"))
        archived_ids = [r["osworld_id"] for r in archived["selected"]]
        built_ids = [r["osworld_id"] for r in manifest["eval64"]]
        if archived_ids != built_ids:
            raise ValueError(
                f"eval64 order/membership mismatch vs {args.verify_selection64}: "
                f"set_equal={set(archived_ids) == set(built_ids)}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "stage3-splits.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if not args.skip_parquet:
        write_parquet(manifest["eval64"], args.out_dir / "tasks_eval64.parquet", split_label="eval")
        write_parquet(manifest["test100"], args.out_dir / "tasks_test100.parquet", split_label="test")
        write_parquet(manifest["rl_train164"], args.out_dir / "tasks_rl_train164.parquet", split_label="train")
        for wave in manifest["waves"]:
            write_parquet(
                wave["tasks"],
                args.out_dir / "waves" / f"{wave['wave_id']}.parquet",
                split_label=wave["wave_id"],
            )

    summary = {
        "catalog_sha256": catalog_sha,
        "split_sizes": manifest["split_sizes"],
        "domain_table": manifest["domain_table"],
        "wave_00_domains": manifest["waves"][0]["domain_counts"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
