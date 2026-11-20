#!/usr/bin/env python3
"""Audit pinned Lite.ScaleCUA metadata and select reward-ranked candidates."""
import argparse
from collections import Counter, defaultdict, deque
import csv
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1.contracts import load_config, write_json
from g1.data.scalecua import DATASET_ID, SOURCE_REVISION, SHARD_RE, source_parent_id, verified_shards


def select_candidates(candidates, count, family_cap, seed):
    tiers = defaultdict(lambda: defaultdict(list))
    for row in candidates:
        tiers[row["episode_return"]][row["domain"]].append(row)
    rng = random.Random(seed)
    family_counts = Counter()
    selected = []
    for reward in sorted(tiers, reverse=True):
        domains = sorted(tiers[reward])
        rng.shuffle(domains)
        queues = deque()
        for domain in domains:
            rows = tiers[reward][domain]
            rng.shuffle(rows)
            queues.append(deque(rows))
        while queues and len(selected) < count:
            queue = queues.popleft()
            row = queue.popleft()
            if family_cap is None or family_counts[row["task_family"]] < family_cap:
                selected.append(row)
                family_counts[row["task_family"]] += 1
            if queue:
                queues.append(queue)
        if len(selected) == count:
            break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--shard-root")
    source.add_argument("--remote-metadata", action="store_true",
                        help="Read pinned Hugging Face Parquet metadata by HTTP range")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", default="configs/data/scalecua.reasoning.json")
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--family-cap", type=int, help="Optional maximum traces per task family")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heldout-task-ids", type=Path, help="Text file with one held-out task ID per line")
    args = parser.parse_args()
    if args.count < 1 or (args.family_cap is not None and args.family_cap < 1):
        parser.error("count and family cap must be positive")

    from pyarrow.parquet import ParquetFile

    config = load_config(args.config)
    if args.remote_metadata:
        import fsspec
        catalog = load_config(config["source_catalog"])
        if (catalog["dataset_id"], catalog["source_revision"]) != (DATASET_ID, SOURCE_REVISION):
            parser.error("source catalog does not match the pinned dataset")
        shards = sorted(catalog["shards"], key=lambda item: item["path"])
        if not all(SHARD_RE.fullmatch(item["path"]) for item in shards):
            parser.error("source catalog contains unexpected shards")
        complete = len({item["path"] for item in shards}) == len(shards) == 745
        http = fsspec.filesystem("https")

        def open_shard(shard):
            url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{SOURCE_REVISION}/{shard['path']}"
            return http.open(url, "rb", size=shard["size"], block_size=256 * 1024,
                             cache_type="readahead")
    else:
        shards, complete = verified_shards(config, args.shard_root)

        def open_shard(shard):
            return open(shard["local_path"], "rb")
    heldout_families = set()
    if args.heldout_task_ids:
        for task in args.heldout_task_ids.read_text().splitlines():
            if task.strip():
                heldout_families.add(source_parent_id(task.strip()) or task.strip())

    all_returns = Counter()
    eligible_returns = Counter()
    rejected = Counter()
    candidates = []
    for shard in shards:
        offset = 0
        with open_shard(shard) as handle:
            batches = list(ParquetFile(handle).iter_batches(columns=["metadata"]))
        for batch in batches:
            for raw in batch.to_pylist():
                metadata = json.loads(raw["metadata"])
                others = metadata.get("others", {})
                reward = others.get("episode_return")
                task = others.get("task_id")
                valid_reward = type(reward) in (int, float) and math.isfinite(reward)
                all_returns[reward if valid_reward else None] += 1
                if metadata.get("dims") != ["desktop", "use"] or others.get("model_id") != "gpt-5.5":
                    rejected["wrong_source"] += 1
                elif others.get("exclude_reason"):
                    rejected["source_excluded"] += 1
                elif not valid_reward or reward <= 0.5:
                    rejected["return_missing_or_at_most_half"] += 1
                elif not isinstance(task, str) or not task:
                    rejected["missing_task_id"] += 1
                else:
                    family = source_parent_id(task) or task
                    if family in heldout_families:
                        rejected["heldout_family"] += 1
                    else:
                        eligible_returns[reward] += 1
                        candidates.append({
                            "shard": shard["path"], "row": offset, "task_id": task,
                            "task_family": family, "domain": str(others.get("domain") or "unknown"),
                            "episode_return": reward,
                        })
                offset += 1

    selected = select_candidates(candidates, args.count, args.family_cap, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "returns.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode_return", "all_rows", "eligible_rows"])
        for reward in sorted(all_returns, key=lambda x: (x is None, x)):
            writer.writerow([reward if reward is not None else "missing", all_returns[reward], eligible_returns[reward]])
    report = {
        "dataset_id": DATASET_ID, "source_revision": SOURCE_REVISION,
        "shards_scanned": len(shards), "complete_source_pool": complete,
        "source_access": "pinned_http_ranges" if args.remote_metadata else "sha256_verified_local",
        "rows_scanned": sum(all_returns.values()), "eligible": len(candidates),
        "eligible_full_reward": eligible_returns[1], "rejected": dict(rejected),
        "seed": args.seed, "family_cap": args.family_cap, "requested": args.count,
        "selected": len(selected), "shortfall": args.count - len(selected),
        "selected_by_domain": dict(Counter(row["domain"] for row in selected)),
        "heldout_families_excluded": len(heldout_families),
        "selection_status": "metadata_candidates_only",
        "candidates": selected,
    }
    write_json(args.output / "selection.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "candidates"}, indent=2))


if __name__ == "__main__":
    main()
