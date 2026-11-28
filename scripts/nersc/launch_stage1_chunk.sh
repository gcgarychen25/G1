#!/usr/bin/env bash
# Launch one 4-hour interactive chunk of Stage 1 Generalist LoRA SFT with lossless graceful stop.
# Usage: RUN_ID=stage1-gpt55-5k-2ep-r64-p1 [RESUME_FROM=...] [FORCE_NGPU=2|4] [WALL_TIME=04:00:00] [GRACEFUL_STOP_SECONDS=13200] bash launch_stage1_chunk.sh
set -euo pipefail

WORK="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen"
SCRIPT="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1/scripts/nersc/run_stage1_generalist.sbatch"
mkdir -p "$WORK"

export RUN_ID="${RUN_ID:?RUN_ID required}"
export PROFILE="${PROFILE:-safe8}"
export RANK="${RANK:-64}"
export ALPHA="${ALPHA:-128}"
export LR="${LR:-1e-4}"
export WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
export MBS="${MBS:-1}"
export GBS="${GBS:-32}"
export GRAD_CKPT="${GRAD_CKPT:-1}"
export WORKERS="${WORKERS:-4}"
export EPOCHS="${EPOCHS:-2}"
export NUM_TRAJ="${NUM_TRAJ:-5000}"
export SAVE_STEPS="${SAVE_STEPS:-30}"
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-14}"
export MAX_SECONDS="${MAX_SECONDS:-14100}"
export GRACEFUL_STOP_SECONDS="${GRACEFUL_STOP_SECONDS:-13200}"
export RESUME_FROM="${RESUME_FROM:-}"
WALL_TIME="${WALL_TIME:-04:00:00}"
FORCE_NGPU="${FORCE_NGPU:-}"

LOG="$WORK/${RUN_ID}.log"
STAMP="$WORK/.chunk_ran_${RUN_ID}_$$"
rm -f "$STAMP"

try_slot() {
  [ -f "$STAMP" ] && return 0
  echo "[$(date -u +%H:%M:%SZ)] Trying: $*"
  salloc "$@" srun bash -c "touch '$STAMP'; exec bash '$SCRIPT'" 2>&1 | tee "$LOG" || true
}

if [ "$FORCE_NGPU" = "4" ] || [ -z "$FORCE_NGPU" ]; then
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm40g" -q interactive -N 1 -n 1 -c 128 --gpus-per-node=4 -t "$WALL_TIME" --immediate=120
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm80g" -q interactive -N 1 -n 1 -c 128 --gpus-per-node=4 -t "$WALL_TIME" --immediate=60
fi

if [ "$FORCE_NGPU" = "2" ] || [ -z "$FORCE_NGPU" ]; then
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm40g" -q shared_interactive -n 1 -c 64 --gpus=2 --mem=110G -t "$WALL_TIME" --immediate=60
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm80g" -q shared_interactive -n 1 -c 64 --gpus=2 --mem=110G -t "$WALL_TIME" --immediate=60
fi

if [ ! -f "$STAMP" ]; then
  echo "[$(date -u +%H:%M:%SZ)] ERROR: No GPU slot granted for $RUN_ID" >&2
  exit 1
fi
rm -f "$STAMP"
