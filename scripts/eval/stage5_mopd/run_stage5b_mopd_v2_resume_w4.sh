#!/usr/bin/env bash
# Seamless resume of Stage 5B v2 Verifier-Gated MOPD from saved Wave 4 checkpoint (mopd_step_4 + optimizer_step_4.pt):
#   - Skips premature Wave 4 eval115 and trains directly through Waves 5..12 (--start-step 4 --start-wave 5 --num-waves 8),
#   - Evaluates official eval115_mopd_mopd_step_8 (Wave 8) and eval115_mopd_mopd_step_12 (Wave 12),
#   - Ready for adaptive extension to Wave 16 if JSD + eval115 continue improving + guaranteed $0/hr teardown.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

RUN_DIR="output/stage5-mopd/mopd-3teacher-v2-20261205"
NERSC_WORK="g1-stage5-mopd/mopd-3teacher-v2-20261205"

EP2_ADAPTER="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter"
TEACHER_IW="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12"
TEACHER_CALC="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/calc-omp-v3-grpo-20261204/adapters/rl_step_3"

pkill -f "127.0.0.1:18686:" || true
pkill -f "relay.py.*18687" || true

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Resuming Stage 5B v2 from mopd_step_4 -> eval115 + Waves 5..12..."

PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval/stage5_mopd/run_mopd_overnight.py \
    --run-dir "$RUN_DIR" \
    --nersc-work "$NERSC_WORK" \
    --gcp-run stage5b-mopd-v2-20261205 \
    --init-student "/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/mopd_step_4" \
    --init-optimizer "/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/optimizer_step_4.pt" \
    --teacher-iw "$TEACHER_IW" \
    --teacher-calc "$TEACHER_CALC" \
    --teacher-anchor "$EP2_ADAPTER" \
    --start-step 4 \
    --start-wave 5 \
    --num-waves 8 \
    --wave-prefix splits/mopd_waves/mopd_wave \
    --eval-parquet splits/osworld.eval115.libreoffice.parquet \
    --eval-tag-prefix eval115_mopd \
    --eval-every 4 \
    --min-mid-eval-pct 40.5 \
    --calc-poe-alpha 0.30 \
    --calc-verifier-gate \
    --temp 0.7 \
    --top-p 0.95 \
    --lr 2.0e-5 \
    --episodes-per-step 8 \
    --concurrency 56 \
    --boot-par 6 \
    --serve-gpus 2 \
    --max-gcp-hours 8.0 \
    --tunnel-port 18686 \
    --relay-port 18687
