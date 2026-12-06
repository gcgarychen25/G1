#!/usr/bin/env bash
# Stage 5B Same-Base Multi-Teacher On-Policy Distillation (MOPD) Launcher:
#   - Student init:   ep2 (46/115 = 40.0% verified Step 0, 28/64 = 43.8% eval64, zero static-SVD shock)
#   - teacher_iw:     lo_rl_step_12 (Impress 55.3% + Writer 50.0% = 37/69 = 53.6%)
#   - teacher_calc:   Logit-PoE(0.45 * ep2 + 0.55 * calc_v3_rl_step_3) (22/46 = 47.8% pair union, 4 true dead0 cracked)
#   - teacher_anchor: ep2 (7 general + multi_apps anti-forgetting anchor)
#   - Waves:          8 x 48-task 10-domain balanced waves (16 IW + 16 Bridged Calc + 16 Anchor = 384 rollouts)
#   - Eval gates:     osworld.eval115.libreoffice (G=1, T=0.0) at Wave 4 and Wave 8 + guaranteed $0/hr teardown
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

RUN_DIR="output/stage5-mopd/mopd-3teacher-20261204"
NERSC_WORK="g1-stage5-mopd/mopd-3teacher-20261204"

EP2_ADAPTER="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter"
TEACHER_IW="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12"
TEACHER_CALC="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/calc-omp-v3-grpo-20261204/adapters/rl_step_3"

mkdir -p "$RUN_DIR"
pkill -f "127.0.0.1:18686:" || true
pkill -f "relay.py.*18687" || true

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Launching Stage 5B 3-Teacher MOPD -> $RUN_DIR..."

PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval/stage5_mopd/run_mopd_overnight.py \
    --run-dir "$RUN_DIR" \
    --nersc-work "$NERSC_WORK" \
    --gcp-run stage5b-mopd-20261204 \
    --init-student "$EP2_ADAPTER" \
    --teacher-iw "$TEACHER_IW" \
    --teacher-calc "$TEACHER_CALC" \
    --teacher-anchor "$EP2_ADAPTER" \
    --start-step 0 \
    --start-wave 1 \
    --num-waves 8 \
    --wave-prefix splits/mopd_waves/mopd_wave \
    --eval-parquet splits/osworld.eval115.libreoffice.parquet \
    --eval-tag-prefix eval115_mopd \
    --eval-every 4 \
    --min-mid-eval-pct 39.0 \
    --calc-poe-alpha 0.55 \
    --temp 0.7 \
    --top-p 0.95 \
    --lr 1.5e-5 \
    --episodes-per-step 8 \
    --concurrency 56 \
    --boot-par 6 \
    --serve-gpus 2 \
    --max-gcp-hours 7.5 \
    --tunnel-port 18686 \
    --relay-port 18687
