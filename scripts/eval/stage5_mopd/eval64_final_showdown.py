#!/usr/bin/env python3
"""Head-to-head 10-domain official eval64 showdown (~38 min end-to-end + guaranteed $0/hr teardown):
  1. mopd_step_8   (Stage 5B 3-teacher consolidated single LoRA, zero router)
  2. lo_rl_step_12 (Stage 3B Office-only RL run unrouted across all 10 domains — forgetting test!)
Compared directly against archived Stage 1 Champion ep2 (28/64 = 43.75%) on identical tasks_eval64.parquet.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys

os.environ.setdefault("G1_GCP_PROJECT", "your-gcp-project-2")

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts/eval/stage3_rl"))

from run_overnight_rl import (  # noqa: E402
    OvernightSession,
    log,
    sync_code_to_perlmutter,
)


def main() -> None:
    ns = argparse.Namespace(
        run_dir="output/stage5-mopd/mopd-3teacher-v2-20261205",
        nersc_work="g1-stage5-mopd/mopd-3teacher-v2-20261205",
        gcp_run="stage5b-eval64-showdown",
        serve_gpus=2,
        gcp_machine="n2-standard-32",
        tunnel_port=18686,
        relay_port=18687,
    )
    sess = OvernightSession(ns)

    def _sig_handler(signum, _frame):
        sess.halt_reason = f"Received signal {signum}"
        raise KeyboardInterrupt(sess.halt_reason)

    signal.signal(signal.SIGTERM, _sig_handler)

    candidates = [
        (
            "eval64_mopd_step_8",
            "mopd_step_8",
            "/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-mopd/mopd-3teacher-v2-20261205/adapters/mopd_step_8",
        ),
        (
            "eval64_lo_rl_step_12",
            "lo_rl_step_12",
            "/pscratch/sd/u/YOUR_NERSC_USER/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12",
        ),
    ]

    results = []
    try:
        sync_code_to_perlmutter(sess.nersc_work, sess.token_path)
        sess.ensure_serving_ready(min_minutes_needed=60.0)

        for idx, (eval_tag, short_name, ad_path) in enumerate(candidates, start=1):
            sess.ensure_serving_ready(min_minutes_needed=35.0)
            log(f"=== EVAL64 SHOWDOWN {idx}/{len(candidates)}: {eval_tag} ({ad_path}) ===")
            eval_sum = sess.run_gcp_wave(
                wave_tag=eval_tag,
                adapter_spec=f"{short_name}={ad_path}",
                remote_parquet="splits/tasks_eval64.parquet",
                group_size=1,
                temp=0.0,
                top_p=1.0,
                concurrency=56,
                boot_par=6,
            )
            solves = round(eval_sum["pass_at_1_pct"] * eval_sum["n_rollouts_valid"] / 100.0)
            rec = {
                "eval_tag": eval_tag,
                "adapter": short_name,
                "adapter_path": ad_path,
                "solves": solves,
                "valid": eval_sum["n_rollouts_valid"],
                "solve_pct": eval_sum["pass_at_1_pct"],
                "mer_pct": eval_sum["mer_pct"],
                "premature_done_pct": eval_sum["behavioral_canaries"]["premature_done_of_failures_pct"],
                "parse_error_pct": eval_sum["behavioral_canaries"]["parse_error_rate_pct"],
                "per_domain": eval_sum["per_domain"],
            }
            results.append(rec)
            sess.eval_history.append(rec)
            log(
                f"[{eval_tag}] RESULT: {solves}/{eval_sum['n_rollouts_valid']} "
                f"({eval_sum['pass_at_1_pct']}% pass@1, {eval_sum['mer_pct']}% MER)"
            )
            (sess.run_dir / "eval64-showdown-summary.json").write_text(
                json.dumps(results, indent=2) + "\n", encoding="utf-8"
            )
            if idx < len(candidates):
                sess.stop_gcp_vm_for_idle()
        sess.halt_reason = "EVAL64_SHOWDOWN_COMPLETE"
    finally:
        sess.teardown()


if __name__ == "__main__":
    main()
