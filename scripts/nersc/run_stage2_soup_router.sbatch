#!/usr/bin/env bash
#SBATCH --job-name=g1-s2-soup-rtr
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --qos=regular
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=1
#SBATCH --time=00:45:00
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/slurm-soup-router-%j.log
set -euo pipefail

# Runs either `soup` (CPU WiSE-FT interpolation + 1-GPU disjoint dual-NLL sweep)
# or `router` (Zero-Shot Step-0 Qwen3.5-4B base router benchmark on router_val_300).
REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"
MODE="${MODE:?Set MODE=soup or MODE=router}"

echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname) Job=$SLURM_JOB_ID MODE=$MODE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

if [ "$MODE" = "router" ]; then
    ROUTER_DIR="${ROUTER_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2-data/router_val_300}"
    OUT="${OUT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/router-val-300-results.json}"
    ADAPTER_ARGS=()
    if [ -n "${ADAPTER_DIR:-}" ]; then
        ADAPTER_ARGS=(--adapter-dir "$ADAPTER_DIR")
    fi
    podman-hpc run --rm --gpu --ipc=host \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -w "$REPO" -e PYTHONPATH="$REPO" -e HF_HUB_OFFLINE=1 \
        "$IMAGE" \
        "$TRAIN_PY" scripts/nersc/stage2_soup_and_router.py router \
            --model-path "$MODEL" \
            --router-dir "$ROUTER_DIR" \
            "${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"}" \
            --output "$OUT"
elif [ "$MODE" = "soup" ]; then
    EP2="${EP2:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter}"
    DATA_ROOT="${DATA_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2-data}"
    OUT_DIR="${OUT_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/soup-sweep}"
    CANDIDATES="${CANDIDATES:?Set space-separated name=/path/to/adapter entries}"
    # shellcheck disable=SC2086
    podman-hpc run --rm --gpu --ipc=host \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -w "$REPO" -e PYTHONPATH="$REPO" -e HF_HUB_OFFLINE=1 \
        "$IMAGE" \
        "$TRAIN_PY" scripts/nersc/stage2_soup_and_router.py soup \
            --model-path "$MODEL" \
            --ep2-adapter "$EP2" \
            --data-root "$DATA_ROOT" \
            --output-dir "$OUT_DIR" \
            --alphas 0.5 0.75 1.0 \
            --candidates $CANDIDATES
else
    echo "Unknown MODE=$MODE" >&2
    exit 2
fi
echo "[$(date -u +%H:%M:%SZ)] MODE=$MODE DONE."
