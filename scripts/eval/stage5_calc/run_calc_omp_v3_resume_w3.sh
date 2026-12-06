#!/usr/bin/env bash
# Seamless zero-loss resume of Stage 5 v3 from saved Wave 3 joined episodes:
#   1. Runs 4x A100 OOM-proof learner (rl_step_2 -> rl_step_3 + optimizer_step_3.pt) on
#      the already-joined wave_03_step2 rollouts (pass@1=22.66%, pass@8=56.25%, 100% matched).
#   2. Immediately runs official eval46_calc_rl_step_3 (--run-init-eval64) and continues Waves 4..8
#      (evaluating eval46_calc_rl_step_6 and eval46_calc_rl_step_8 + guaranteed $0/hr teardown).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

RUN_DIR="output/stage5-calc-luffy/calc-omp-v3-grpo-20261204"
NERSC_WORK="g1-stage5-calc/calc-omp-v3-grpo-20261204"
TEACHER_BANK="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/teacher-bank-ep2clean/teacher_bank_ep2clean.jsonl"
TEACHER_IMGS="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-calc/teacher-bank-ep2clean/images"

pkill -f "127.0.0.1:18586:" || true
pkill -f "relay.py.*18587" || true

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Cleaning stale jobs & running 4x A100 OOM-proof learner on saved Wave 3 -> rl_step_3..."
scp g1/training/online_rl/learner.py perlmutter:/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1/g1/training/online_rl/learner.py

ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 perlmutter "
set -euo pipefail
scancel -u YOUR_NERSC_USER -n g1-s3-rl-upd2 2>/dev/null || true
scancel -u YOUR_NERSC_USER -n g1-s3-rl-upd 2>/dev/null || true
scancel -u YOUR_NERSC_USER -n g1-s3-rl-srv 2>/dev/null || true
sleep 3
salloc -A YOUR_NERSC_GPU_ACCOUNT -C gpu -q interactive --nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 --time=00:50:00 -J g1-s3-rl-upd \
  bash -lc 'srun --ntasks=1 env \
    LUFFY_TEACHER_BANK=\"$TEACHER_BANK\" \
    LUFFY_IMAGES_DIR=\"$TEACHER_IMGS\" \
    LUFFY_GAMMA=\"0.1\" \
    LUFFY_ANNEAL_SOLVES=\"1\" \
    OFFPOLICY_SHAPING_MODE=\"one_minus_p\" \
    OFFPOLICY_THINK_WEIGHT=\"0.15\" \
    OFFPOLICY_STOP_FLOOR=\"0.25\" \
    OFFPOLICY_MASK_TOOL_EOS=\"1\" \
    OFFPOLICY_DONE_TURN_WEIGHT=\"0.20\" \
    OFFPOLICY_GRAD_BALANCE=\"1\" \
    MAX_OFFPOLICY_GRAD_SCALE=\"1.5\" \
    NEG_DELIMITER_GUARD=\"1\" \
    NEG_THINK_WEIGHT=\"0.25\" \
    MAX_TURNS_PER_EPISODE=\"42\" \
    bash /pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1/scripts/nersc/run_stage3_rl_update.sh \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/rl_step_2\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/waves/wave_03_step2/joined-episodes.jsonl\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/rl-capture/images\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/rl_step_3\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/waves/wave_03_step2/rl-update-summary.json\" \
      \"1.0e-5\" \"1\" \"0.02\" \"0.28\" \"2.0\" \"grpo_std\" \"1.5\" \"trajectory_mean\" \"2\" \"0.98\" \"0.01\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/optimizer_step_2.pt\" \
      \"/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/optimizer_step_3.pt\" \"45\"' \
  > /pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/waves/wave_03_step2/learner-burst-resume.log 2>&1
"

mkdir -p "$RUN_DIR/waves/wave_03_step2"
ssh -o BatchMode=yes perlmutter "cat /pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/waves/wave_03_step2/rl-update-summary.json" \
    > "$RUN_DIR/waves/wave_03_step2/rl-update-summary.json"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Wave 3 rl_step_3 COMPLETE! Launching eval46_calc_rl_step_3 + Waves 4..8..."

PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval/stage3_rl/run_overnight_rl.py \
    --run-dir "$RUN_DIR" \
    --nersc-work "$NERSC_WORK" \
    --gcp-run stage5-calc-omp-v3-20261204 \
    --init-adapter "/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/rl_step_3" \
    --init-optimizer "/pscratch/sd/u/YOUR_NERSC_USER/$NERSC_WORK/adapters/optimizer_step_3.pt" \
    --start-step 3 \
    --start-wave 4 \
    --num-waves 5 \
    --run-init-eval64 \
    --wave-prefix splits/bridged_calc_waves/calc_bridged_wave \
    --eval-parquet splits/osworld.eval46.calc.parquet \
    --eval-tag-prefix eval46_calc \
    --eval-every 3 \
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
