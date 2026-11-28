#!/usr/bin/env bash
#SBATCH --job-name=g1-stage0-gates
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/slurm-%j.log
set -euo pipefail

WORK="/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127"
REPO="$WORK/G1"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
MODEL="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B"
EXPORT="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua50-reasoning-20261121/export"
CUA="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/cua-lite"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"
VLLM_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python"
OUT="$WORK/results"
STAGE="$WORK/multilora-stage"
mkdir -p "$OUT" "$STAGE"

export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR="$WORK/triton-cache"
mkdir -p "$TRITON_CACHE_DIR"

echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname) Job=$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

GATE0A_ALREADY_PASS=$(python3 -c '
import json, pathlib
p = pathlib.Path("'"$OUT"'/multilora-vllm-parity.json")
if p.is_file():
    d = json.loads(p.read_text())
    f12 = d.get("profiles", {}).get("full12", {}).get("parity", {})
    s8 = d.get("profiles", {}).get("safe8", {}).get("parity", {})
    has_merged = "within_vllm_unmerged_vs_merged_a" in f12 and "within_vllm_unmerged_vs_merged_a" in s8
    print("1" if d.get("status") == "PASS" and d.get("recommended_profile") and has_merged else "0")
else:
    print("0")
')

if [ "${FORCE_GATE0A:-0}" = "1" ] || [ "$GATE0A_ALREADY_PASS" != "1" ]; then
    echo "=== GATE 0A.1: Create PEFT LoRA adapters & exact refs inside train-venv container ==="
    podman-hpc run --rm --gpu --net=host --ipc=host \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -w "$REPO" \
        -e PYTHONPATH="$REPO" \
        -e CUDA_VISIBLE_DEVICES=0 \
        -e HF_HUB_OFFLINE=1 \
        "$IMAGE" \
        "$TRAIN_PY" scripts/nersc/verify_multilora_vllm.py \
            --mode prepare \
            --model-path "$MODEL" \
            --stage-dir "$STAGE" \
            --profiles full12 safe8 \
            --rank 64 --alpha 128 \
            --output "$OUT/multilora-vllm-parity.json"

    FIRST_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
    FIRST_GPU="${FIRST_GPU:-0}"
    echo "=== GATE 0A.2: Verify concurrent vLLM 0.34.0 --enable-lora on host GPU $FIRST_GPU ==="
    CUDA_VISIBLE_DEVICES="$FIRST_GPU" "$VLLM_PY" "$REPO/scripts/nersc/verify_multilora_vllm.py" \
        --mode serve \
        --model-path "$MODEL" \
        --vllm-python "$VLLM_PY" \
        --stage-dir "$STAGE" \
        --output "$OUT/multilora-vllm-parity.json" || echo "WARN: Gate 0A serve returned nonzero; continuing to Gate 0C"
else
    echo "=== GATE 0A: Already PASS in $OUT/multilora-vllm-parity.json; skipping (set FORCE_GATE0A=1 to rerun) ==="
fi

RECOMMENDED=$(python3 -c '
import json, pathlib
p = pathlib.Path("'"$OUT"'/multilora-vllm-parity.json")
if p.is_file():
    d = json.loads(p.read_text())
    print(d.get("recommended_profile") or "full12")
else:
    print("full12")
')

MAX_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
echo "=== GATE 0C: End-to-End SFT 1x vs ${MAX_GPUS}x A100 DDP Benchmark (profile=$RECOMMENDED) ==="
podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e SLURM_JOB_ID="$SLURM_JOB_ID" \
    "$IMAGE" \
    "$TRAIN_PY" scripts/nersc/bench_sft_stage0.py \
        --repo-root "$REPO" \
        --train-python "$TRAIN_PY" \
        --model-path "$MODEL" \
        --export-dir "$EXPORT" \
        --cua-checkout "$CUA" \
        --work-dir "$WORK/sft-bench-${MAX_GPUS}gpu" \
        --profile "$RECOMMENDED" \
        --rank 64 \
        --max-gpus "$MAX_GPUS" \
        --output "$OUT/sft-ddp-bench-${MAX_GPUS}gpu.json"

echo "[$(date -u +%H:%M:%SZ)] Stage 0 GPU gates finished."
