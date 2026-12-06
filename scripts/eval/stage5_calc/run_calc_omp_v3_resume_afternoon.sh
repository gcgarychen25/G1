#!/usr/bin/env bash
# Seamless afternoon resume of Stage 5 v3 from cleanly saved Wave 4 checkpoint (rl_step_4 + optimizer_step_4.pt):
#   Prerequisites before running:
#     1. Refresh GCP auth:  gcloud auth login
#     2. Refresh NERSC SSH if expired:  sshproxy / ssh perlmutter check
#   Execution:
#     1. Evaluates official unhinted eval46_calc_rl_step_4 (G=1, T=0.0) via --run-init-eval64 (~10 min).
#     2. Continues Waves 5..8 seamlessly from rl_step_4 + optimizer_step_4.pt (--start-step 4 --start-wave 5 --num-waves 4),
#        evaluating eval46_calc_rl_step_6 and eval46_calc_rl_step_8 + guaranteed $0/hr teardown.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

RUN_DIR="output/stage5-calc-luffy/calc-omp-v3-grpo-20261204"
NERSC_WORK="g1-stage5-calc/calc-omp-v3-grpo-20261204"
TEACHER_BANK="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/teacher-bank-ep2clean/teacher_bank_ep2clean.jsonl"
TEACHER_IMGS="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/teacher-bank-ep2clean/images"

pkill -f "127.0.0.1:18586:" || true
pkill -f "relay.py.*18587" || true

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Resuming Stage 5 v3 from rl_step_4 -> eval46_calc_rl_step_4 + Waves 5..8..."

PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval/stage3_rl/run_overnight_rl.py \
    --run-dir "$RUN_DIR" \
    --nersc-work "$NERSC_WORK" \
    --gcp-run stage5-calc-omp-v3-20261204 \
    --init-adapter "/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/rl_step_4" \
    --init-optimizer "/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/optimizer_step_4.pt" \
    --start-step 4 \
    --start-wave 5 \
    --num-waves 4 \
    --run-init-eval64 \
    --wave-prefix splits/bridged_calc_waves/calc_bridged_wave \
    --eval-parquet splits/osworld.eval46.calc.parquet \
    --eval-tag-prefix eval46_calc \
    --eval-every 2 \
    --min-mid-eval-pct 30.0 \
    --serve-gpus 2 \
    --group-size 8 \
    --temp 1.0 \
    --top-p 1.0 \
    --concurrency 56 \
    --boot-par 6 \
    --lr 1.0e-5 \
    --ppo-epochs 1 \
    --tasks-per-step 2 \
    --beta-kl 0.02 \
    --terminal-done-neg-weight 1.5 \
    --advantage-mode grpo_std \
    --loss-norm-mode trajectory_mean \
    --luffy-teacher-bank "$TEACHER_BANK" \
    --luffy-images-dir "$TEACHER_IMGS" \
    --luffy-anneal-solves 1 \
    --offpolicy-shaping-mode one_minus_p \
    --offpolicy-think-weight 0.15 \
    --offpolicy-stop-floor 0.25 \
    --offpolicy-mask-tool-eos \
    --offpolicy-done-turn-weight 0.20 \
    --offpolicy-grad-balance \
    --max-offpolicy-grad-scale 1.5 \
    --neg-delimiter-guard \
    --neg-think-weight 0.25 \
    --max-turns-per-episode 42 \
    --max-gcp-hours 9.0 \
    --tunnel-port 18586 \
    --relay-port 18587
