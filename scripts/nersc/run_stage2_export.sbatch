#!/usr/bin/env bash
#SBATCH --job-name=g1-s2-export
#SBATCH --account=YOUR_NERSC_ACCOUNT
#SBATCH --qos=debug
#SBATCH --constraint=cpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --time=00:30:00
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2-data/slurm-export-%j.log
set -euo pipefail

REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
SHARDS="${SHARDS:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/raw-shards}"
STAGE1_MANIFEST="${STAGE1_MANIFEST:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/export-gpt55-5k-reasoning/selected-trajectories.json}"
OUT_ROOT="${OUT_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2-data}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
CUA="${CUA:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/cua-lite-git}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"
WORKERS="${WORKERS:-96}"
SEED="${SEED:-2026}"
NNODES="${SLURM_JOB_NUM_NODES:-1}"

mkdir -p "$OUT_ROOT"
echo "[$(date -u +%H:%M:%SZ)] Nodes=$NNODES ($SLURM_JOB_NODELIST) Job=$SLURM_JOB_ID WorkersPerNode=$WORKERS Out=$OUT_ROOT"

if [ "$NNODES" -gt 1 ]; then
    echo "[$(date -u +%H:%M:%SZ)] Phase A: Launching $NNODES parallel CPU shards ($((NNODES * WORKERS)) total workers)..."
    srun --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task=128 bash -c "
        set -euo pipefail
        echo \"[\$(date -u +%H:%M:%SZ)] Shard \$SLURM_PROCID/$NNODES starting on \$(hostname)\"
        podman-hpc run --rm --ipc=host \
            -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
            -w '$REPO' \
            -e PYTHONPATH='$REPO' \
            -e HF_HUB_OFFLINE=1 \
            -e TOKENIZERS_PARALLELISM=false \
            '$IMAGE' \
            '$TRAIN_PY' scripts/nersc/export_stage2_splits.py \
                --shard-root '$SHARDS' \
                --stage1-manifest '$STAGE1_MANIFEST' \
                --source-catalog '$REPO/configs/data/scalecua-source.json' \
                --renderer-config '$REPO/configs/data/renderer.paper-reasoning.json' \
                --output-root '$OUT_ROOT' \
                --seed '$SEED' \
                --workers '$WORKERS' \
                --shard-index \"\$SLURM_PROCID\" \
                --shard-count '$NNODES' \
                --cua-checkout '$CUA' \
                --processor-path '$MODEL'
    "
fi

echo "[$(date -u +%H:%M:%SZ)] Phase B: Finalizing all 7 Stage 2 bundles + router_val_300 on $(hostname)..."
podman-hpc run --rm --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    "$IMAGE" \
    "$TRAIN_PY" scripts/nersc/export_stage2_splits.py \
        --shard-root "$SHARDS" \
        --stage1-manifest "$STAGE1_MANIFEST" \
        --source-catalog "$REPO/configs/data/scalecua-source.json" \
        --renderer-config "$REPO/configs/data/renderer.paper-reasoning.json" \
        --output-root "$OUT_ROOT" \
        --seed "$SEED" \
        --workers "$WORKERS" \
        --finalize-only \
        --cua-checkout "$CUA" \
        --processor-path "$MODEL"

echo "[$(date -u +%H:%M:%SZ)] Stage 2 multi-node export DONE."
