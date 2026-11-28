#!/usr/bin/env bash
#SBATCH --job-name=g1-s2-lrprobe
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --qos=regular
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/slurm-lrprobe-%j.log
set -euo pipefail

REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
DATA_ROOT="${DATA_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2-data}"
WORK="${WORK:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/lr-probe}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
INIT_ADAPTER="${INIT_ADAPTER:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter}"
CUA="${CUA:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/cua-lite-git}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"

mkdir -p "$WORK"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname) Job=$SLURM_JOB_ID NGPU=$NGPU"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

LRS="${LRS:-1e-5 2e-5 5e-5}"
BASELINE_JSON="${BASELINE_JSON:-}"
OUT_JSON="${OUT_JSON:-$WORK/stage2-lr-probe-results.json}"
BASE_ARGS=()
if [ -n "$BASELINE_JSON" ]; then
    BASE_ARGS=(--baseline-json "$BASELINE_JSON")
fi

# shellcheck disable=SC2086
podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS=4 \
    -e SLURM_JOB_ID="$SLURM_JOB_ID" \
    "$IMAGE" \
    "$TRAIN_PY" scripts/nersc/stage2_lr_probe.py \
        --repo-root "$REPO" \
        --train-python "$TRAIN_PY" \
        --model-path "$MODEL" \
        --init-adapter-path "$INIT_ADAPTER" \
        --data-root "$DATA_ROOT" \
        --cua-checkout "$CUA" \
        --work-dir "$WORK" \
        --lrs $LRS \
        --ngpu "$NGPU" \
        --warmup-ratio 0.15 \
        "${BASE_ARGS[@]+"${BASE_ARGS[@]}"}" \
        --output "$OUT_JSON"

echo "[$(date -u +%H:%M:%SZ)] Stage 2 Dual-NLL probe DONE."
