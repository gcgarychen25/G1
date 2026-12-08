#!/usr/bin/env bash
# Seamless resume of Stage 5B v2 Verifier-Gated MOPD from saved Wave 6 checkpoint (mopd_step_6 + optimizer_step_6.pt):
#   - Runs on isolated second GCP project your-gcp-project-2 (full n2-standard-32, 0 quota contention!).
#   - Continues Waves 7..12 seamlessly (--start-step 6 --start-wave 7 --num-waves 6),
#     evaluating eval115_mopd_mopd_step_8 (Wave 8) and eval115_mopd_mopd_step_12 (Wave 12) + guaranteed $0/hr teardown.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

export G1_GCP_PROJECT="${G1_GCP_PROJECT:-your-gcp-project-2}"
SCRATCH_ROOT="${G1_NERSC_SCRATCH:-${SCRATCH:-/pscratch/sd/u/${USER}}}"

RUN_DIR="output/stage5-mopd/mopd-3teacher-v2-20261205"
NERSC_WORK="g1-stage5-mopd/mopd-3teacher-v2-20261205"

EP2_ADAPTER="$SCRATCH_ROOT/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter"
TEACHER_IW="$SCRATCH_ROOT/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12"
TEACHER_CALC="$SCRATCH_ROOT/g1-stage5-calc/calc-omp-v3-grpo-20261204/adapters/rl_step_3"

pkill -f "127.0.0.1:18686:" || true
pkill -f "relay.py.*18687" || true

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Staging cloned VM in project=$G1_GCP_PROJECT & resuming Waves 7..12 from mopd_step_6..."
bash scripts/eval/stage3_rl/prep_gcp_stage3.sh "$RUN_DIR" n2-standard-32

PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval/stage5_mopd/run_mopd_overnight.py \
    --run-dir "$RUN_DIR" \
    --nersc-work "$NERSC_WORK" \
    --gcp-run stage5b-mopd-v2-20261205 \
    --init-student "$SCRATCH_ROOT/$NERSC_WORK/adapters/mopd_step_6" \
    --init-optimizer "$SCRATCH_ROOT/$NERSC_WORK/adapters/optimizer_step_6.pt" \
    --teacher-iw "$TEACHER_IW" \
    --teacher-calc "$TEACHER_CALC" \
    --teacher-anchor "$EP2_ADAPTER" \
    --start-step 6 \
    --start-wave 7 \
    --num-waves 6 \
    --gcp-machine n2-standard-32 \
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
