#!/usr/bin/env bash
# Stage 5 Delimiter-Guarded, Action-Focused (1-p)-Balanced Calc Hybrid GRPO Runner:
#   1. Reuses Wave 1's already-collected ep2 rollouts (128/128 valid, 0% parse error, 0% no_end_think)
#      to compute rl_step_1 + optimizer_step_1.pt on 4x A100 with delimiter symmetry + <think> damping.
#   2. Immediately chains into Waves 2..12 via run_overnight_rl.py (DP=2 serving, eval46 at steps 4, 8, 12).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

RUN_DIR="output/stage5-calc-luffy/calc-omp-v2-grpo-20261204"
NERSC_WORK="g1-stage5-calc/calc-omp-v2-grpo-20261204"
W1_SRC_WORK="g1-stage5-calc/calc-omp-grpo-20261203"
EP2_ADAPTER="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter"
TEACHER_BANK="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/teacher-bank-ep2clean/teacher_bank_ep2clean.jsonl"
TEACHER_IMGS="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/teacher-bank-ep2clean/images"

mkdir -p "$RUN_DIR/waves/wave_01_step0"
cp -f output/stage5-calc-luffy/calc-omp-grpo-20261203/waves/wave_01_step0/wave-summary.json \
      "$RUN_DIR/waves/wave_01_step0/wave-summary.json"
cp -f output/stage5-calc-luffy/calc-omp-grpo-20261203/waves/wave_01_step0/join-summary.json \
      "$RUN_DIR/waves/wave_01_step0/join-summary.json"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 1/2: Running 4x A100 Delimiter-Guarded (1-p) Learner on Wave 1 ep2 rollouts -> rl_step_1..."
ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 perlmutter "
set -euo pipefail
salloc -A YOUR_NERSC_GPU_ACCOUNT -C gpu -q interactive --nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 --time=00:50:00 -J g1-s3-rl-upd \
  bash -lc 'srun --ntasks=1 env \
    LUFFY_TEACHER_BANK=\"$TEACHER_BANK\" \
    LUFFY_IMAGES_DIR=\"$TEACHER_IMGS\" \
    LUFFY_GAMMA=\"0.1\" \
    LUFFY_ANNEAL_SOLVES=\"1\" \
    OFFPOLICY_SHAPING_MODE=\"one_minus_p\" \
    OFFPOLICY_THINK_WEIGHT=\"0.15\" \
    OFFPOLICY_STOP_FLOOR=\"0.25\" \
    OFFPOLICY_GRAD_BALANCE=\"1\" \
    MAX_OFFPOLICY_GRAD_SCALE=\"1.75\" \
    NEG_DELIMITER_GUARD=\"1\" \
    NEG_THINK_WEIGHT=\"0.25\" \
    MAX_TURNS_PER_EPISODE=\"42\" \
    bash /pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1/scripts/nersc/run_stage3_rl_update.sh \
      \"$EP2_ADAPTER\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$W1_SRC_WORK/waves/wave_01_step0/joined-episodes.jsonl\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$W1_SRC_WORK/rl-capture/images\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/rl_step_1\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/waves/wave_01_step0/rl-update-summary.json\" \
      \"1.5e-5\" \"1\" \"0.01\" \"0.28\" \"2.0\" \"grpo_std\" \"1.0\" \"trajectory_mean\" \"2\" \"0.98\" \"0.01\" \"\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/optimizer_step_1.pt\" \"43\"' \
  > /pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/waves/wave_01_step0/learner-burst.log 2>&1
"

ssh -o BatchMode=yes perlmutter "cat /pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/waves/wave_01_step0/rl-update-summary.json" \
    > "$RUN_DIR/waves/wave_01_step0/rl-update-summary.json"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Wave 1 v2 rl_step_1 COMPLETE! Launching Waves 2..12 + eval46 checkpoints..."

PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval/stage3_rl/run_overnight_rl.py \
    --run-dir "$RUN_DIR" \
    --nersc-work "$NERSC_WORK" \
    --gcp-run stage5-calc-omp-v2-20261204 \
    --init-adapter "/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/rl_step_1" \
    --init-optimizer "/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/optimizer_step_1.pt" \
    --start-step 1 \
    --start-wave 2 \
    --num-waves 11 \
    --wave-prefix splits/bridged_calc_waves/calc_bridged_wave \
    --eval-parquet splits/osworld.eval46.calc.parquet \
    --eval-tag-prefix eval46_calc \
    --eval-every 4 \
    --min-mid-eval-pct 28.0 \
    --serve-gpus 2 \
    --group-size 8 \
    --temp 1.0 \
    --top-p 1.0 \
    --concurrency 56 \
    --boot-par 6 \
    --lr 1.5e-5 \
    --ppo-epochs 1 \
    --tasks-per-step 2 \
    --beta-kl 0.01 \
    --advantage-mode grpo_std \
    --loss-norm-mode trajectory_mean \
    --luffy-teacher-bank "$TEACHER_BANK" \
    --luffy-images-dir "$TEACHER_IMGS" \
    --luffy-anneal-solves 1 \
    --offpolicy-shaping-mode one_minus_p \
    --offpolicy-think-weight 0.15 \
    --offpolicy-stop-floor 0.25 \
    --offpolicy-grad-balance \
    --max-offpolicy-grad-scale 1.75 \
    --neg-delimiter-guard \
    --neg-think-weight 0.25 \
    --max-turns-per-episode 42 \
    --max-gcp-hours 13.5 \
    --tunnel-port 18586 \
    --relay-port 18587
