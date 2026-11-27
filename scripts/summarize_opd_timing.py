"""Compare the two Chrome OPD throughput arms from their local run receipts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def duration(row: dict) -> float:
    return row["ended_monotonic"] - row["started_monotonic"]


def union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            begin, previous_end = merged[-1]
            merged[-1] = (begin, max(end, previous_end))
        else:
            merged.append((start, end))
    return merged


def overlap_seconds(rollouts: list[dict], scores: list[dict]) -> float:
    a = union([(r["started_monotonic"], r["ended_monotonic"]) for r in rollouts])
    b = union([(r["started_monotonic"], r["ended_monotonic"]) for r in scores])
    return sum(max(0, min(end_a, end_b) - max(start_a, start_b))
               for start_a, end_a in a for start_b, end_b in b)


def peak_queue(waiting: list[dict]) -> tuple[int, int]:
    changes = []
    for r in waiting:
        if duration(r) > 0:
            changes.extend([
                (r["started_monotonic"], 1, r["tokens"]),
                (r["ended_monotonic"], -1, -r["tokens"]),
            ])
    episodes = tokens = max_episodes = max_tokens = 0
    for _, n, count in sorted(changes):
        episodes += n
        tokens += count
        max_episodes = max(max_episodes, episodes)
        max_tokens = max(max_tokens, tokens)
    return max_episodes, max_tokens


def gpu_samples(root: Path) -> dict:
    path = root / "gpu-metrics.csv"
    if not path.is_file():
        return {}
    samples: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            ts = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
            utc = ts.replace(tzinfo=timezone.utc).timestamp()
            utilization = float(row["utilization.gpu [%]"].split()[0])
            memory = float(row["memory.used [MiB]"].split()[0])
            samples[row["index"]].append((utc, utilization, memory))
    return dict(samples)


def gpu_summary(samples: dict, start: float, end: float) -> dict:
    result = {}
    for device, rows in samples.items():
        inside = [row for row in rows if start <= row[0] <= end]
        if inside:
            result[device] = {
                "samples": len(inside),
                "mean_utilization_pct": mean(r[1] for r in inside),
                "fraction_below_10pct": mean(r[1] < 10 for r in inside),
                "peak_memory_gib": max(r[2] for r in inside) / 1024,
            }
    return result


def load_arm(root: Path) -> tuple[dict, dict, list[dict], dict]:
    path = root / "results"
    phases_path = path / "phase-timings.jsonl"
    phases = [json.loads(row) for row in phases_path.read_text().splitlines()] if phases_path.is_file() else []
    train_summary = read_json(path / "summary.json")
    info = read_json(root / "accounting.json")
    samples = gpu_samples(root)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for r in phases:
        if "wave" in r:
            grouped[r["wave"]].append(r)
    waves = []
    per_task = {}
    published = 0
    for wave, rows in sorted(grouped.items()):
        by_phase: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_phase[r["phase"]].append(r)
        rollouts = by_phase["rollout"]
        scores = by_phase["teacher_score"]
        waits = by_phase["teacher_wait"]
        complete = next(iter(by_phase["wave"]), None)
        ack = next((r for r in by_phase["weight_reload"] if r["acknowledged"]), None)
        committed = complete is not None and ack is not None
        consumed = set(complete["episode_ids"]) if committed else set()
        if committed:
            if len(consumed) != complete["episodes_in_batch"]:
                raise ValueError(f"{root} wave {wave} episode count does not reconcile")
            published += complete["episodes_in_batch"]
        elapsed = None
        utilization = {}
        if rollouts and ack:
            first = min(rollouts, key=lambda r: r["started_monotonic"])
            elapsed = ack["ended_monotonic"] - first["started_monotonic"]
            utilization = gpu_summary(samples, first["started_utc"], ack["ended_utc"])
        rank = max(rollouts, key=duration) if rollouts else {}
        max_episodes, max_tokens = peak_queue(waits)
        last_end = max((r["ended_monotonic"] for r in rollouts), default=None)
        waves.append({
            "wave": wave, "published": committed, "attempts": len(rollouts),
            "attempt_statuses": dict(Counter(r["status"] for r in rollouts)),
            "consumed_episodes": len(consumed),
            "consumed_tokens": complete["tokens_in_batch"] if committed else None,
            "seconds_to_publish": elapsed,
            "last_rollout_to_publish_seconds": ack["ended_monotonic"] - last_end if ack and last_end is not None else None,
            "rollout_score_overlap_seconds": overlap_seconds(rollouts, scores),
            "peak_teacher_queue_episodes": max_episodes,
            "peak_teacher_queue_tokens": max_tokens,
            "slowest_attempt": rank or None,
            "phase_seconds_summed": {k: sum(map(duration, v)) for k, v in by_phase.items()},
            "teacher_reload_seconds": sum(r["reload_seconds"] for r in scores) if scores and all(
                r.get("reload_seconds") is not None for r in scores
            ) else None,
            "gpu": utilization,
            "episodes_per_a100_hour": len(consumed) * 1800 / elapsed if committed and elapsed else None,
            "tokens_per_a100_hour": complete["tokens_in_batch"] * 1800 / elapsed if committed and elapsed else None,
        })
        for row in sorted(rollouts, key=lambda r: r["attempt"]):
            slot = (wave, row["slot"], row["task_id"])
            ep_id = row["episode_id"]
            attempt_dir = path / "episodes" / f"wave-{wave:03d}" / f"slot-{row['slot']:02d}-try{row['attempt']}"
            episode = read_json(attempt_dir / "episode.json")
            turns = episode.get("turns", [])
            score = next((r for r in scores if r["episode_id"] == ep_id), {})
            wait = next((r for r in waits if r["episode_id"] == ep_id), {})
            gen = [t["gen_wall_seconds"] for t in turns if t.get("gen_wall_seconds", 0) > 0]
            step = [t["step_rpc_seconds"] for t in turns if t.get("step_rpc_seconds") is not None]
            prompts = [t["prompt_tokens"] for t in turns if t.get("prompt_tokens") is not None]
            per_task[slot] = {
                "attempts": row["attempt"] + 1,
                "seed": row["seed"],
                "policy_version": row["policy_version"],
                "status": row["status"], "reward": row["reward"], "consumed": ep_id in consumed,
                "turns": len(turns), "prompt_tokens": sum(prompts) if len(prompts) == len(turns) else None,
                "response_tokens": row["tokens"],
                "malformed_turns": sum(bool(t.get("model_output_error")) for t in turns),
                "rollout_seconds": duration(row), "reset_seconds": row["reset_seconds"],
                "standby_seconds": row["standby_seconds"], "verify_seconds": row["verify_seconds"],
                "generation_seconds": sum(gen) if gen else None, "action_rpc_seconds": sum(step) if step else None,
                "score_seconds": score.get("score_seconds"), "score_wait_seconds": duration(wait) if wait else None,
            }
    if train_summary.get("passed") and published != train_summary["episodes_incorporated"]:
        raise ValueError(f"{root} published episodes do not match the training summary")
    elapsed = info.get("elapsed_seconds")
    gpu_hours = elapsed * info.get("gpus", 2) / 3600 if elapsed else None
    return {
        "path": str(root), "waves": waves, "trainer_summary": train_summary,
        "timing": {k: duration(next(r for r in phases if r["phase"] == k))
                   for k in ("trainer_startup", "pool_ready_wait") if any(r["phase"] == k for r in phases)},
        "accounting": info, "allocated_a100_hours": gpu_hours,
        "published_episodes": published,
        "all_in_episodes_per_a100_hour": published / gpu_hours if gpu_hours else None,
    }, per_task, phases, samples


def plot_timeline(out: Path, traces: list[tuple[str, list[dict], dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(traces), 1, figsize=(11, 5), squeeze=False, layout="constrained")
    for ax, (label, phases, samples) in zip(axes[:, 0], traces, strict=True):
        if not phases:
            ax.set_title(f"{label} · pending")
            continue
        start = min(r["started_utc"] for r in phases)
        for phase, color in (("rollout", "#bdd8ef"), ("teacher_score", "#f3d2bf"),
                             ("learner_update", "#dfd0ec")):
            intervals = union([(r["started_utc"], r["ended_utc"]) for r in phases if r["phase"] == phase])
            for index, (begin, end) in enumerate(intervals):
                ax.axvspan((begin - start) / 60, (end - start) / 60, color=color, alpha=0.4,
                           linewidth=0, label=phase.replace("_", " ") if index == 0 else None)
        for device, rows in sorted(samples.items()):
            ax.plot([(t - start) / 60 for t, _, _ in rows], [util for _, util, _ in rows],
                    linewidth=1.0, label=f"GPU {device}")
        for r in phases:
            if r["phase"] == "weight_reload" and r["acknowledged"]:
                ax.axvline((r["ended_utc"] - start) / 60, color="0.45", linestyle="--", linewidth=0.9)
        ax.set(title=label, ylim=(-2, 102), ylabel="GPU utilization (%)", xlabel="Minutes from trainer start")
        ax.grid(alpha=0.22)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right")
    fig.savefig(out, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm4", type=Path)
    parser.add_argument("arm8", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    arms = {}
    paired: dict[tuple, dict] = defaultdict(dict)
    traces = []
    for label, root in (("4 sessions", args.arm4), ("8 sessions", args.arm8)):
        arm, rows, phases, samples = load_arm(root)
        arms[label] = arm
        traces.append((label, phases, samples))
        for key, row in rows.items():
            paired[key].update({f"{label} {k}": v for k, v in row.items()})
    (args.output_dir / "comparison.json").write_text(json.dumps(arms, indent=2) + "\n")
    with (args.output_dir / "paired-tasks.csv").open("w", newline="") as stream:
        columns = sorted({k for row in paired.values() for k in row})
        writer = csv.writer(stream)
        writer.writerow(["wave", "slot", "task_id", *columns])
        for key, row in sorted(paired.items()):
            writer.writerow([*key, *(row.get(k) for k in columns)])
    def display(value):
        return f"{value:.2f}" if value is not None else "Pending"

    rows = [
        "# Chrome OPD throughput review", "",
        "| Arm | Published episodes | Allocated A100-hours | All-in episodes/A100-hour | Warm episodes/A100-hour |",
        "|---|---:|---:|---:|---:|",
    ]
    warm_rates = []
    for label, arm in arms.items():
        warm = next((w for w in arm["waves"] if w["wave"] == 2), {})
        warm_rates.append(warm.get("episodes_per_a100_hour"))
        rows.append(f"| {label} | {arm['published_episodes']} | {display(arm['allocated_a100_hours'])} | "
                    f"{display(arm['all_in_episodes_per_a100_hour'])} | {display(warm.get('episodes_per_a100_hour'))} |")
    print_status = "The warm comparison awaits both published second waves."
    if warm_rates[0] and warm_rates[1] is not None:
        change = (warm_rates[1] / warm_rates[0] - 1) * 100
        print_status = f"Eight sessions changed the warm episode rate by **{change:+.1f}%**."
    rows.extend(["", print_status, "",
                 "| Arm | Wave | Consumed / attempts | Seconds to publish | Rollout and scoring overlap (s) | Final rollout to publish (s) | Peak teacher queue |",
                 "|---|---:|---:|---:|---:|---:|---:|"])
    for label, arm in arms.items():
        for wave in arm["waves"]:
            rows.append(f"| {label} | {wave['wave']} | {wave['consumed_episodes']} / {wave['attempts']} | "
                        f"{display(wave['seconds_to_publish'])} | {display(wave['rollout_score_overlap_seconds'])} | "
                        f"{display(wave['last_rollout_to_publish_seconds'])} | {wave['peak_teacher_queue_episodes']} |")
    (args.output_dir / "review.md").write_text("\n".join(rows) + "\n")
    if args.plot:
        plot_timeline(args.output_dir / "gpu-timeline.png", traces)


if __name__ == "__main__":
    main()
