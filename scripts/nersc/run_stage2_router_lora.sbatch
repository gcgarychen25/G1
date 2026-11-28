#!/usr/bin/env bash
#SBATCH --job-name=g1-s2-rtr-lora
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --qos=shared
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=1
#SBATCH --time=00:45:00
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/slurm-router-lora-%j.log
set -euo pipefail

REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
DATA_ROOT="${DATA_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2-data}"
OUT_DIR="${OUT_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/router-lora}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"

mkdir -p "$OUT_DIR"
echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname) Job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

podman-hpc run --rm --gpu --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    "$IMAGE" \
    "$TRAIN_PY" scripts/nersc/train_stage2_router_lora.py \
        --model-path "$MODEL" \
        --data-root "$DATA_ROOT" \
        --output-dir "$OUT_DIR" \
        --epochs 2 \
        --gbs 16 \
        --lr 1e-4

echo "[$(date -u +%H:%M:%SZ)] router_lora training & eval DONE."
