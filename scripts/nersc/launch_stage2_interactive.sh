#!/usr/bin/env bash
# Fast interactive-pool launcher for Stage 2 GPU jobs (Dual-NLL LR probe, training, soup/router).
# Uses Perlmutter's dedicated interactive / shared_interactive pools so jobs start in <60s
# instead of waiting behind 768-node regular queue jobs.
# Usage:
#   SCRIPT=/path/to/job.sbatch LOG=/path/to/log WALL_TIME=02:00:00 [NGPU=4|2|1] bash launch_stage2_interactive.sh
set -euo pipefail

SCRIPT="${SCRIPT:?SCRIPT required}"
LOG="${LOG:?LOG required}"
WALL_TIME="${WALL_TIME:-02:00:00}"
NGPU="${NGPU:-4}"
STAMP="${LOG}.ran.$$"
rm -f "$STAMP"
mkdir -p "$(dirname "$LOG")"

try_slot() {
  [ -f "$STAMP" ] && return 0
  echo "[$(date -u +%H:%M:%SZ)] Trying: $*" | tee -a "$LOG"
  salloc "$@" srun bash -c "touch '$STAMP'; exec bash '$SCRIPT'" >> "$LOG" 2>&1 || true
}

if [ "$NGPU" = "4" ]; then
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm40g" -q interactive -N 1 -n 1 -c 128 --gpus-per-node=4 -t "$WALL_TIME" --immediate=120
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm80g" -q interactive -N 1 -n 1 -c 128 --gpus-per-node=4 -t "$WALL_TIME" --immediate=60
elif [ "$NGPU" = "2" ]; then
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm40g" -q shared_interactive -n 1 -c 64 --gpus=2 --mem=110G -t "$WALL_TIME" --immediate=120
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm80g" -q shared_interactive -n 1 -c 64 --gpus=2 --mem=110G -t "$WALL_TIME" --immediate=60
elif [ "$NGPU" = "1" ]; then
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm40g" -q shared_interactive -n 1 -c 32 --gpus=1 --mem=55G -t "$WALL_TIME" --immediate=120
  try_slot -A YOUR_NERSC_GPU_ACCOUNT -C "gpu&hbm80g" -q shared_interactive -n 1 -c 32 --gpus=1 --mem=55G -t "$WALL_TIME" --immediate=60
fi

if [ ! -f "$STAMP" ]; then
  echo "[$(date -u +%H:%M:%SZ)] ERROR: No interactive GPU slot granted for $SCRIPT" | tee -a "$LOG" >&2
  exit 1
fi
rm -f "$STAMP"
