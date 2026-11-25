"""Generate deterministic OSWorld-Verified train/dev/heldout splits for G1 OPD."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from g1.contracts import ContractError, hash_file, write_json

DEFAULT_SEED = 20261124
BENCHMARK_REVISION = "044bc33901cb893808e3f91ebc9a17ed8e54b44c"

# Pin the Harbor smoke-verified Chrome task in dev so Gate B MVP never touches heldout.
PINNED_DEV_TASKS = {
    "chrome": ["bb5e4c0d-f964-439c-97b6-bdb9747de3f4"],
}

# Tasks present in older OSWorld catalog snapshots but retired from Harbor's pinned
# xlang-ai/OSWorld/main/evaluation_examples/test_all.json index.
RETIRED_UPSTREAM_TASKS = {
    "chrome": {"da46d875-6b82-4681-9284-653b0c7ae241"},
}

# Preserve previously held-out Chrome / LibreOffice tasks inside heldout (zero leakage).
TARGET_COUNTS = {
    "chrome": {"train": 31, "dev": 4, "heldout": 10, "reserve": 0},
    "libreoffice_writer": {"train": 14, "dev": 3, "heldout": 6, "reserve": 0},
    "libreoffice_calc": {"train": 31, "dev": 3, "heldout": 6, "reserve": 7},
    "libreoffice_impress": {"train": 30, "dev": 3, "heldout": 6, "reserve": 8},
}


def _rank_key(seed: int, app: str, task_id: str) -> str:
    return hashlib.sha256(f"g1-opd-split-v1:{seed}:{app}:{task_id}".encode("utf-8")).hexdigest()


def build_opd_splits(
    catalog_path: Path,
    prior_heldout_paths: list[Path],
    seed: int = DEFAULT_SEED,
) -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    pinned_heldout: dict[str, set[str]] = {app: set() for app in TARGET_COUNTS}
    checked_manifests = []
    for path in prior_heldout_paths:
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        by_cat = raw.get("tasks_by_category", raw)
        checked_manifests.append({"path": str(path.as_posix()), "sha256": hash_file(path)})
        for app in TARGET_COUNTS:
            for tid in by_cat.get(app, []):
                pinned_heldout[app].add(tid)

    splits_by_app: dict[str, dict[str, list[str]]] = {}
    for app, counts in TARGET_COUNTS.items():
        retired = RETIRED_UPSTREAM_TASKS.get(app, set())
        all_ids = sorted(tid for tid in set(catalog.get(app, [])) if tid not in retired)
        expected_total = sum(counts.values())
        if len(all_ids) != expected_total:
            raise ContractError(f"{app}: expected {expected_total} tasks in catalog, got {len(all_ids)}")
        all_set = set(all_ids)
        forced_dev = [tid for tid in PINNED_DEV_TASKS.get(app, []) if tid in all_set]
        forced_heldout = sorted(tid for tid in pinned_heldout[app] if tid in all_set and tid not in forced_dev)
        if len(forced_dev) > counts["dev"]:
            raise ContractError(f"{app}: pinned dev tasks exceed dev quota")
        if len(forced_heldout) > counts["heldout"]:
            raise ContractError(f"{app}: pinned heldout tasks exceed heldout quota")

        used = set(forced_dev) | set(forced_heldout)
        remaining = sorted((tid for tid in all_ids if tid not in used), key=lambda t: _rank_key(seed, app, t))
        cursor = 0

        need_heldout = counts["heldout"] - len(forced_heldout)
        heldout = sorted(forced_heldout + remaining[cursor:cursor + need_heldout])
        cursor += need_heldout

        need_dev = counts["dev"] - len(forced_dev)
        dev = sorted(forced_dev + remaining[cursor:cursor + need_dev])
        cursor += need_dev

        train = sorted(remaining[cursor:cursor + counts["train"]])
        cursor += counts["train"]

        reserve = sorted(remaining[cursor:cursor + counts["reserve"]])
        cursor += counts["reserve"]
        if cursor != len(remaining):
            raise ContractError(f"{app}: leftover unassigned tasks")

        splits_by_app[app] = {
            "train": train,
            "dev": dev,
            "heldout": heldout,
            "reserve": reserve,
        }

    # Group into the two OPD training domains: chrome and libreoffice.
    domains = {
        "chrome": {
            split: [{"application": "chrome", "task_id": tid} for tid in splits_by_app["chrome"][split]]
            for split in ("train", "dev", "heldout", "reserve")
        },
        "libreoffice": {
            split: [
                {"application": app, "task_id": tid}
                for app in ("libreoffice_writer", "libreoffice_calc", "libreoffice_impress")
                for tid in splits_by_app[app][split]
            ]
            for split in ("train", "dev", "heldout", "reserve")
        },
    }

    # Global disjointness verification.
    seen: dict[tuple[str, str], str] = {}
    for app, buckets in splits_by_app.items():
        for split, tids in buckets.items():
            for tid in tids:
                key = (app, tid)
                if key in seen:
                    raise ContractError(f"Task {key} appears in both {seen[key]} and {split}")
                seen[key] = split

    summary = {
        domain: {split: len(items) for split, items in buckets.items()}
        for domain, buckets in domains.items()
    }
    return {
        "schema_version": 1,
        "benchmark": "OSWorld-Verified",
        "benchmark_revision": BENCHMARK_REVISION,
        "source_catalog": str(catalog_path.as_posix()),
        "source_catalog_sha256": hash_file(catalog_path),
        "seed": seed,
        "selection_method": (
            "Preserve pinned Harbor smoke task in chrome dev and prior heldout manifests in heldout; "
            "rank remaining tasks per application by ascending SHA-256 of g1-opd-split-v1:{seed}:{app}:{task_id}."
        ),
        "prior_heldout_manifests_preserved": checked_manifests,
        "summary": summary,
        "splits_by_application": splits_by_app,
        "domains": domains,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="configs/eval/osworld-test-all.json")
    parser.add_argument("--output", default="configs/eval/osworld-opd-splits.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    manifest = build_opd_splits(
        catalog_path=Path(args.catalog),
        prior_heldout_paths=[
            Path("configs/eval/osworld-heldout-20.manifest.json"),
            Path("configs/eval/lite-osworld-chrome-heldout-5.json"),
        ],
        seed=args.seed,
    )
    write_json(Path(args.output), manifest)
    print(json.dumps(manifest["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
