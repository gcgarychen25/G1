#!/usr/bin/env bash
# Stage 8 Perlmutter-Native 4-Model Held-Out 128-Turn Audit + Edge Export Verification
# Runs inside a single 4x A100-80GB allocation (zero GCP required):
#   1. Greedy (T=0.0) 128-turn held-out audit across BF16 Champion, Arm 1 PTQ, Arm 2 Static QAD, Arm 3 On-Policy QAD
#   2. Structured parity comparison (loop collapse, valid <tool_call>, action/exact match vs BF16, coord L2, tok/s)
#   3. Fail-closed Stage 9B edge_export verification & MLX/llama.cpp bundle generation for all 3 W4A16 checkpoints
set -euo pipefail

REPO_DIR="${REPO_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/G1}"
OUT_DIR="${OUT_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit}"
SOURCE_JSONL="${SOURCE_JSONL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/data/stage8_heldout_128.jsonl}"
IMAGES_DIR="${IMAGES_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/data/heldout_128_images}"
IMAGE="${IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
TRAIN_PY="${TRAIN_PY:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/train-venv/bin/python}"
JOB_TAG="${SLURM_JOB_ID:-local}"
CACHE_DIR="/tmp/qwen4-s8-audit-${JOB_TAG}"
mkdir -p "$OUT_DIR" "$CACHE_DIR/xdg" "$CACHE_DIR/vllm" "$CACHE_DIR/inductor" "$CACHE_DIR/triton"

BF16_MODEL="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B-SFT-ep025-Champion"
PTQ_MODEL="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8_sft_ep025_ptq_g64/export_w4a16_g64"
STATIC_MODEL="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8_sft_ep025_static_qad_g64/export_w4a16_g64"
OPD_MODEL="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8_sft_ep025_onpolicy_qad_g64/export_w4a16_g64"

run_rollout() {
    local name="$1"
    local model_path="$2"
    echo "========================================================================"
    echo "[$(date -u +%H:%M:%SZ)] Held-out 128-turn greedy audit: ${name}"
    echo "  Model: ${model_path}"
    echo "========================================================================"
    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        -v /pscratch:/pscratch \
        -v "$CACHE_DIR:$CACHE_DIR" \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$REPO_DIR" \
        -e HOME="$CACHE_DIR" \
        -e XDG_CACHE_HOME="$CACHE_DIR/xdg" \
        -e VLLM_CACHE_ROOT="$CACHE_DIR/vllm" \
        -e TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/inductor" \
        -e TRITON_CACHE_DIR="$CACHE_DIR/triton" \
        -e HF_HOME="$CACHE_DIR/hf" \
        -e USE_HUB_KERNELS=0 \
        -e HF_HUB_OFFLINE=1 \
        -e TRANSFORMERS_OFFLINE=1 \
        -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
        "$IMAGE" \
        python3 "$REPO_DIR/scripts/eval/qwen4_moe/generate_qad_onpolicy_rollouts.py" \
            --model-path "$model_path" \
            --source-jsonl "$SOURCE_JSONL" \
            --images-dir "$IMAGES_DIR" \
            --out-jsonl "$OUT_DIR/${name}_rollouts.jsonl" \
            --out-audit "$OUT_DIR/${name}_audit.json" \
            --max-turns 128 \
            --chunk-size 64 \
            --tp 4 \
            --mtp-tokens 3 \
            --temperature 0.0 \
            --top-p 1.0 \
            --max-tokens 1024 \
            --seed 42
}

run_rollout "bf16_champion" "$BF16_MODEL"
run_rollout "ptq_w4a16" "$PTQ_MODEL"
run_rollout "static_qad_w4a16" "$STATIC_MODEL"
run_rollout "onpolicy_qad_w4a16" "$OPD_MODEL"

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Computing 4-model held-out comparison table"
echo "========================================================================"
podman-hpc run --rm --net=host --ipc=host --entrypoint "" \
    -v /pscratch:/pscratch \
    -w "$REPO_DIR" \
    -e PYTHONPATH="$REPO_DIR" \
    "$IMAGE" \
    python3 "$REPO_DIR/scripts/eval/qwen4_moe/compare_stage8_heldout.py" \
    --reference-name "bf16_champion" \
    --reference-jsonl "$OUT_DIR/bf16_champion_rollouts.jsonl" \
    --reference-audit "$OUT_DIR/bf16_champion_audit.json" \
    --candidate "ptq_w4a16=$OUT_DIR/ptq_w4a16_rollouts.jsonl:$OUT_DIR/ptq_w4a16_audit.json" \
    --candidate "static_qad_w4a16=$OUT_DIR/static_qad_w4a16_rollouts.jsonl:$OUT_DIR/static_qad_w4a16_audit.json" \
    --candidate "onpolicy_qad_w4a16=$OUT_DIR/onpolicy_qad_w4a16_rollouts.jsonl:$OUT_DIR/onpolicy_qad_w4a16_audit.json" \
    --out-json "$OUT_DIR/stage8-heldout-128-comparison.json"

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Running Stage 9B edge_export verification on all 3 W4A16 exports"
echo "========================================================================"
for spec in \
    "ptq_w4a16:$PTQ_MODEL" \
    "static_qad_w4a16:$STATIC_MODEL" \
    "onpolicy_qad_w4a16:$OPD_MODEL"; do
    name="${spec%%:*}"
    mdir="${spec#*:}"
    eb_dir="$OUT_DIR/edge_bundles/${name}"
    mkdir -p "$eb_dir"
    echo "[$(date -u +%H:%M:%SZ)] Verifying edge_export for ${name}: ${mdir}"
    podman-hpc run --rm --net=host --ipc=host --entrypoint "" \
        -v /pscratch:/pscratch \
        -v "$CACHE_DIR:$CACHE_DIR" \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$REPO_DIR" \
        -e HOME="$CACHE_DIR" \
        -e USE_HUB_KERNELS=0 \
        -e HF_HUB_OFFLINE=1 \
        "$IMAGE" \
        "$TRAIN_PY" -m g1.training.qad.edge_export \
            --export-dir "$mdir" \
            --out-dir "$eb_dir" \
            --model-id "Qwen/Qwen4-35B-A3B"
done

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Stage 8 Held-Out 128-Turn Audit + Edge Verification COMPLETE!"
echo "========================================================================"
