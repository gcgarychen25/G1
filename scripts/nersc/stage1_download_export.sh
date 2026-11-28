#!/usr/bin/env bash
# Stage 1 Data Preparation: Download all 745 GPT-5.5 ScaleCUA shards and
# run parallel 32-worker export of 5,000 reasoning trajectories (1920x1080, 1 img).
# Runs on CPU only (login node for download, login or CPU allocation for export).
set -euo pipefail

REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
DATA_ROOT="${DATA_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data}"
export SHARDS_DIR="$DATA_ROOT/raw-shards"
EXPORT_DIR="${EXPORT_DIR:-$DATA_ROOT/export-gpt55-5k-reasoning}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
CUA="${CUA:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/cua-lite-git}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"
DL_PY="${DL_PY:-/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python}"
WORKERS="${WORKERS:-32}"
NUM_TRAJ="${NUM_TRAJ:-5000}"
SEED="${SEED:-42}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"

mkdir -p "$SHARDS_DIR"

if [ "$SKIP_DOWNLOAD" != "1" ]; then
    echo "[$(date -u +%H:%M:%SZ)] Downloading cua-lite/Lite.ScaleCUA gpt5_5 (745 shards, ~64.2 GB)..."
    "$DL_PY" -c '
import os, time
from huggingface_hub import snapshot_download
t0 = time.monotonic()
path = snapshot_download(
    repo_id="cua-lite/Lite.ScaleCUA",
    repo_type="dataset",
    revision="40c2acc496df283f175929313686255b2baa6869",
    allow_patterns=["desktop/use/train/desktop.use.train.gpt5_5/shard-*.parquet"],
    local_dir=os.environ["SHARDS_DIR"],
    max_workers=8,
)
print(f"Downloaded to {path} in {time.monotonic()-t0:.1f}s", flush=True)
'
fi

if [ -f "$EXPORT_DIR/train.jsonl.manifest.json" ]; then
    echo "[$(date -u +%H:%M:%SZ)] Export already exists at $EXPORT_DIR; skipping."
    exit 0
fi

echo "[$(date -u +%H:%M:%SZ)] Running parallel export ($NUM_TRAJ trajs, workers=$WORKERS)..."
podman-hpc run --rm --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    "$IMAGE" \
    "$TRAIN_PY" scripts/nersc/export_stage1_parallel.py \
        --shard-root "$SHARDS_DIR" \
        --source-catalog "$REPO/configs/data/scalecua-source.json" \
        --renderer-config "$REPO/configs/data/renderer.paper-reasoning.json" \
        --output-dir "$EXPORT_DIR" \
        --num-trajectories "$NUM_TRAJ" \
        --seed "$SEED" \
        --workers "$WORKERS" \
        --cua-checkout "$CUA" \
        --processor-path "$MODEL"

echo "[$(date -u +%H:%M:%SZ)] Stage 1 data preparation complete: $EXPORT_DIR"
