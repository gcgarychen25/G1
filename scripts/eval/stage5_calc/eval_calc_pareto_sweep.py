#!/usr/bin/env python3
"""Evaluate Stage 5 v3 Pareto checkpoints & ep2+rl_step_3 SVD merges on official unhinted eval46.

Reuses OvernightSession (2x A100 vLLM 0.34.0 0s S-LoRA hot-swap + GCP n2-standard-32 + guaranteed
try/finally $0/hr teardown) to evaluate:
  1. rl_step_2           (KL=0.0215 midpoint before rl_step_3 KL=0.0420)
  2. svd_ep2_v3s3_mlp100 (ep2 exact attention/GDN + 100% rl_step_3 MLP)
  3. svd_ep2_v3s3_mlp65  (ep2 exact attention/GDN + 0.35 * ep2 + 0.65 * rl_step_3 MLP QR-SVD)
  4. svd_ep2_v3s3_lin55  (0.45 * ep2 + 0.55 * rl_step_3 full rank-64 SVD reprojection)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts/eval/stage3_rl"))

from run_overnight_rl import (  # noqa: E402
    NERSC_SCRATCH,
    OvernightSession,
    log,
    sync_code_to_perlmutter,
)


def main() -> None:
    ns = argparse.Namespace(
        run_dir="output/stage5-calc-luffy/calc-omp-v3-grpo-20261204",
        nersc_work="g1-stage5-calc/calc-omp-v3-grpo-20261204",
        gcp_run="stage5-calc-omp-v3-pareto",
        serve_gpus=2,
        gcp_machine="n2-standard-32",
        tunnel_port=18586,
        relay_port=18587,
    )
    sess = OvernightSession(ns)

    def _sig_handler(signum, _frame):
        sess.halt_reason = f"Received signal {signum}"
        raise KeyboardInterrupt(sess.halt_reason)

    signal.signal(signal.SIGTERM, _sig_handler)

    adapters_dir = f"{NERSC_SCRATCH}/{ns.nersc_work}/adapters"
    candidates = [
        ("eval46_calc_rl_step_2", "rl_step_2", f"{adapters_dir}/rl_step_2"),
        ("eval46_calc_svd_s3_mlp100", "svd_s3_mlp100", f"{adapters_dir}/svd_ep2_v3s3_mlp100"),
        ("eval46_calc_svd_s3_mlp65", "svd_s3_mlp65", f"{adapters_dir}/svd_ep2_v3s3_mlp65"),
        ("eval46_calc_svd_s3_lin55", "svd_s3_lin55", f"{adapters_dir}/svd_ep2_v3s3_lin55"),
    ]

    results = []
    try:
        sync_code_to_perlmutter(sess.nersc_work, sess.token_path)
        sess.ensure_serving_ready(min_minutes_needed=90.0)

        for idx, (eval_tag, short_name, ad_path) in enumerate(candidates, start=1):
            sess.ensure_serving_ready(min_minutes_needed=45.0)
            log(f"=== PARETO EVAL {idx}/{len(candidates)}: {eval_tag} ({ad_path}) ===")
            eval_sum = sess.run_gcp_wave(
                wave_tag=eval_tag,
                adapter_spec=f"{short_name}={ad_path}",
                remote_parquet="splits/osworld.eval46.calc.parquet",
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
                "premature_done_pct": eval_sum["behavioral_canaries"]["premature_done_of_failures_pct"],
                "mean_think_chars": eval_sum["behavioral_canaries"]["mean_think_chars"],
            }
            results.append(rec)
            sess.eval_history.append(rec)
            log(
                f"[{eval_tag}] RESULT: {solves}/{eval_sum['n_rollouts_valid']} "
                f"({eval_sum['pass_at_1_pct']}%), prem_done={rec['premature_done_pct']}%"
            )
            (sess.run_dir / "pareto-eval46-summary.json").write_text(
                json.dumps(results, indent=2) + "\n", encoding="utf-8"
            )
            if idx < len(candidates):
                sess.stop_gcp_vm_for_idle()
        sess.halt_reason = "PARETO_SWEEP_COMPLETE"
    finally:
        sess.teardown()


if __name__ == "__main__":
    main()
