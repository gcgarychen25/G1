#!/usr/bin/env bash
set -euo pipefail

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
GA=$((32 / NGPU))
WORK="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen"
REPO="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1"
mkdir -p "$WORK"

echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname) Job=${SLURM_JOB_ID:-unset} NGPU=$NGPU GA=$GA"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

podman-hpc run --rm --gpu --net=host --ipc=host \
  -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
  -w "$REPO" \
  -e PYTHONPATH="$REPO" \
  -e HF_HUB_OFFLINE=1 \
  -e SLURM_JOB_ID="$SLURM_JOB_ID" \
  docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64 \
  /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python scripts/nersc/stage1_lr_probe.py \
    --repo-root "$REPO" \
    --train-python /pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python \
    --model-path /pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B \
    --export-dir /pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/export-gpt55-5k-reasoning \
    --cua-checkout /pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/cua-lite-git \
    --work-dir "$WORK/lr-probe" \
    --profile safe8 --rank 64 \
    --lrs 2e-5 5e-5 1e-4 \
    --ngpu "$NGPU" --mbs 1 --ga "$GA" --grad-ckpt 1 \
    --steps 10 --val-trajectories 64 \
    --output "$WORK/lr-probe-results.json"
