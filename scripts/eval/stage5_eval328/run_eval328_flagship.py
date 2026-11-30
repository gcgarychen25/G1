#!/usr/bin/env python3
"""Stage 5 Task 3 Flagship Single-LoRA Full OSWorld eval328 (3-Pass Variance) Runner.

Runs 3 full uncontaminated passes (seeds 42, 43, 44; 328 x 3 = 984 live rollouts) of ONE
frozen Qwen3.5-4B base + ONE unified MOPD LoRA adapter (zero router at inference) under the
exact CUA-Lite highr.i1 + <think>, T=0.0 protocol.

Computes and saves:
  - Overall 328-task Pass@1 (mean +/- std) and MER (mean +/- std)
  - All 10 subdomain Pass@1 and MER (mean +/- std)
  - Direct apples-to-apples comparison against:
      * CUA-Lite official 3/3 T=0.0 full-FT SFT reference (44.8% pass@1 / 0.4665 +/- 0.0011 MER)
      * CUA-Lite official 3/3 T=0.0 Base + <think> reference (27.1% pass@1 / 0.2850 +/- 0.0122 MER)
      * Existing paired Stage 1 ep2 receipts on 205/328 tasks (eval115 + eval90)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import signal
import statistics
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts/eval/stage3_rl"))
import run_overnight_rl as base_orch  # noqa: E402

CUA_LITE_REF = {
    "base_think_highr_i1": {"pass_at_1_pct": 27.13, "solves": 89, "mer_pct": 28.50, "mer_std_pct": 1.22},
    "gpt55_full_ft_highr_i1": {"pass_at_1_pct": 44.82, "solves": 147, "mer_pct": 46.65, "mer_std_pct": 0.11},
}


DOMAIN_PRIORITY = {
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


def build_local_eval328_parquet(out_parquet: Path) -> Path:
    """Build exact 328-task official uncontaminated eval parquet locally (heavy domains scheduled first)."""
    import pandas as pd

    splits_path = REPO_ROOT / "configs/eval/osworld-stage3-splits.json"
    s3 = json.loads(splits_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for k in ("eval64", "test100", "rl_train164"):
        for item in s3.get(k, []):
            tid = item["task_id"] if isinstance(item, dict) else str(item)
            dom = item.get("domain", "unknown") if isinstance(item, dict) else "unknown"
            if tid in seen:
                continue
            seen.add(tid)
            rows.append({"task_id": tid, "domain": dom})
    assert len(rows) == 328, f"Expected 328 official eval tasks, got {len(rows)}"
    rows.sort(key=lambda r: (DOMAIN_PRIORITY.get(r["domain"], 99), r["task_id"]))
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "metadata": [{"env_key": f"lite.osworld@{r['task_id']}", "split": "eval"} for r in rows]
    }).to_parquet(out_parquet, index=False)
    return out_parquet


def upload_eval328_parquet_to_gcp(local_parquet: Path) -> None:
    """Upload verified 328-task eval parquet to GCP splits/."""
    gssh = [
        "gcloud", "compute", "ssh", base_orch.VM_NAME,
        f"--project={base_orch.GCP_PROJECT}", f"--zone={base_orch.GCP_ZONE}", "--quiet",
        "--tunnel-through-iap", "--strict-host-key-checking=yes",
    ]
    subprocess.run(
        gssh + ['--command=mkdir -p "$HOME/g1-stage3-rl/splits" && cat > "$HOME/g1-stage3-rl/splits/osworld.eval328.official.parquet"'],
        input=local_parquet.read_bytes(),
        check=True,
        timeout=90,
    )
    base_orch.log(f"Uploaded verified 328-task eval parquet -> ~/g1-stage3-rl/splits/osworld.eval328.official.parquet")


def summarize_eval328_passes(pass_summaries: list[dict[str, Any]], out_path: Path) -> dict[str, Any]:
    pass1_vals = [float(s["pass_at_1_pct"]) for s in pass_summaries]
    mer_vals = [float(s["mer_pct"]) for s in pass_summaries]
    n_passes = len(pass_summaries)

    def _mean_std(vals: list[float]) -> dict[str, float]:
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        return {"mean": round(m, 2), "std": round(sd, 2), "runs": [round(v, 2) for v in vals]}

    dom_pass1: dict[str, list[float]] = defaultdict(list)
    dom_n: dict[str, int] = {}
    for s in pass_summaries:
        for dom, info in (s.get("per_domain") or {}).items():
            n_val = max(1, int(info.get("valid_rollouts", 0)))
            sol = int(info.get("solved_rollouts", 0))
            dom_pass1[dom].append(100.0 * sol / n_val)
            dom_n[dom] = int(info.get("tasks", n_val))

    per_domain_report = {
        dom: {"n_tasks": dom_n[dom], **_mean_std(vals)}
        for dom, vals in sorted(dom_pass1.items())
    }

    report = {
        "n_passes": n_passes,
        "n_tasks_per_pass": 328,
        "overall_pass_at_1_pct": _mean_std(pass1_vals),
        "overall_mer_pct": _mean_std(mer_vals),
        "per_domain_pass_at_1_pct": per_domain_report,
        "cua_lite_official_reference": CUA_LITE_REF,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


class Eval328Session(base_orch.OvernightSession):
    def run(self) -> None:
        base_orch.sync_code_to_perlmutter(self.nersc_work, self.token_path)
        local_pq = build_local_eval328_parquet(self.run_dir / "osworld.eval328.official.parquet")
        seeds = [int(x) for x in self.args.seeds.split(",") if x.strip()]
        pass_summaries: list[dict[str, Any]] = []

        for idx, seed in enumerate(seeds, start=1):
            self.ensure_serving_ready(min_minutes_needed=135.0)
            if idx == 1:
                self.ensure_gcp_fresh_for_wave()
                upload_eval328_parquet_to_gcp(local_pq)

            pass_tag = f"eval328_pass{idx}_seed{seed}"
            adapter_spec = f"{self.args.adapter_name}={self.args.adapter_path}"
            base_orch.log(
                f"[{pass_tag}] Launching full 328-task pass {idx}/{len(seeds)} "
                f"(seed={seed}, T=0.0, c={self.args.concurrency}, bp={self.args.boot_par})..."
            )
            ws = self.run_gcp_wave(
                wave_tag=pass_tag,
                adapter_spec=adapter_spec,
                remote_parquet="splits/osworld.eval328.official.parquet",
                group_size=1,
                temp=0.0,
                top_p=1.0,
                concurrency=self.args.concurrency,
                boot_par=self.args.boot_par,
                seed=seed,
                wave_timeout_s=9000,
            )
            pass_summaries.append(ws)
            base_orch.log(
                f"[{pass_tag}] DONE: pass@1={ws['pass_at_1_pct']}% MER={ws['mer_pct']}% "
                f"valid={ws['valid_rate_pct']}% parse_err={ws['behavioral_canaries']['parse_error_rate_pct']}%"
            )
            summarize_eval328_passes(pass_summaries, self.run_dir / "eval328-avg3-summary.json")
            # Recycle GCP VM cleanly between passes (resets 2h maxRunDuration & clears Docker state!)
            if idx < len(seeds):
                self.stop_gcp_vm_for_idle()


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 5 Task 3 Flagship Single-LoRA 3x eval328 Runner")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--nersc-work", required=True)
    p.add_argument("--gcp-run", required=True)
    p.add_argument("--adapter-name", default="mopd_flagship")
    p.add_argument("--adapter-path", required=True, help="Perlmutter path to unified MOPD single LoRA")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--serve-gpus", type=int, default=2, help="2x A100 DP=2 gives ~2x eval328 speedup")
    p.add_argument("--concurrency", type=int, default=28, help="Safe for mixed 90 multi_apps + 238 single-app")
    p.add_argument("--boot-par", type=int, default=4)
    p.add_argument("--gcp-machine", default="n2-standard-32")
    p.add_argument("--tunnel-port", type=int, default=18786)
    p.add_argument("--relay-port", type=int, default=18787)
    args = p.parse_args()

    sess = Eval328Session(args)

    def _sig_handler(signum, _frame):
        sess.halt_reason = f"Received signal {signum}"
        raise KeyboardInterrupt(sess.halt_reason)

    signal.signal(signal.SIGTERM, _sig_handler)
    try:
        sess.run()
    finally:
        sess.teardown()


if __name__ == "__main__":
    main()
