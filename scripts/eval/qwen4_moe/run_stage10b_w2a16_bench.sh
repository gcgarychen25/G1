#!/usr/bin/env bash
# Stage 10B Extreme 2-Bit (W2A16) Single-GPU Edge Serving & Kernel Profiling Benchmark ($0 GCP)
# Benchmarks our Stage 10 2-Bit Hadamard On-Policy QAD champion across consumer VRAM tiers:
#   1. 1x24 GiB consumer GPU cap (RTX 4090 class! 4-bit W4A16 BOOT_FAILED here -> tests 2-bit breakthrough!)
#   2. 1x32 GiB consumer GPU cap (RTX 5090 / 32GB workstation, MTP k=0 vs MTP k=3 — exact apples-to-apples vs 4-bit!)
#   3. Micro-kernel roofline & Humming W2A16 vs Marlin W4A16 vs BF16 MoE bandwidth/latency comparison
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4}"
REPO_DIR="${REPO_DIR:-$WORK_ROOT/G1}"
W2_MODEL="${W2_MODEL:-$WORK_ROOT/w2a16_exp/stage10_w2a16_opd_qad_g64_h64/export_w2a16_humming_g64_h64}"
OUT_DIR="${OUT_DIR:-$WORK_ROOT/w2a16_exp/stage10b_edge_bench}"
SOURCE_JSONL="${SOURCE_JSONL:-$WORK_ROOT/qad/data/stage8_heldout_128.jsonl}"
IMAGES_DIR="${IMAGES_DIR:-$WORK_ROOT/qad/data/heldout_128_images}"
IMAGE="${IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
JOB_TAG="${SLURM_JOB_ID:-local}"
CACHE_DIR="/tmp/qwen4-s10b-${JOB_TAG}"
mkdir -p "$OUT_DIR" "$CACHE_DIR/xdg" "$CACHE_DIR/vllm" "$CACHE_DIR/inductor" "$CACHE_DIR/triton" "$CACHE_DIR/hf" "$CACHE_DIR/tmp"
trap 'rm -rf "$CACHE_DIR"' EXIT

# 1-second GPU telemetry to monitor VRAM, GPU utilization, and memory-bandwidth utilization
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw \
    --format=csv,nounits -l 1 > "$OUT_DIR/stage10b-gpu-${JOB_TAG}.csv" &
SMI_PID=$!
trap 'kill "$SMI_PID" 2>/dev/null || true; rm -rf "$CACHE_DIR"' EXIT

run_bench() {
    local profile="$1"
    local mtp="$2"
    local util="$3"
    local maxlen="$4"
    local maxseqs="$5"
    local bsizes="$6"
    echo "========================================================================"
    echo "[$(date -u +%H:%M:%SZ)] Stage 10B Single-GPU Bench: ${profile} (mtp=${mtp}, util=${util}, maxlen=${maxlen}, maxseqs=${maxseqs})"
    echo "========================================================================"
    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -v "$CACHE_DIR:$CACHE_DIR" \
        -w "$REPO_DIR" \
        -e CUDA_VISIBLE_DEVICES=0 \
        -e PYTHONPATH="$REPO_DIR/scripts/eval/qwen4_moe/vllm_patch:$REPO_DIR" \
        -e HOME="$CACHE_DIR" \
        -e XDG_CACHE_HOME="$CACHE_DIR/xdg" \
        -e VLLM_CACHE_ROOT="$CACHE_DIR/vllm" \
        -e TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/inductor" \
        -e TRITON_CACHE_DIR="$CACHE_DIR/triton" \
        -e HF_HOME="$CACHE_DIR/hf" \
        -e TMPDIR="$CACHE_DIR/tmp" \
        -e USE_HUB_KERNELS=0 \
        -e HF_HUB_OFFLINE=1 \
        -e TRANSFORMERS_OFFLINE=1 \
        -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
        "$IMAGE" \
        python3 "$REPO_DIR/scripts/eval/qwen4_moe/stage9b_single_gpu_bench.py" \
            --profile-name "$profile" \
            --model-path "$W2_MODEL" \
            --source-jsonl "$SOURCE_JSONL" \
            --images-dir "$IMAGES_DIR" \
            --out-json "$OUT_DIR/${profile}.json" \
            --tp 1 \
            --mtp-tokens "$mtp" \
            --gpu-memory-utilization "$util" \
            --max-model-len "$maxlen" \
            --max-num-seqs "$maxseqs" \
            --max-tokens 256 \
            --b1-turns 12 \
            --batch-sizes "$bsizes"
}

# 1. Consumer 24 GiB VRAM profiles (RTX 4090 class — 4-bit BOOT_FAILED here! 2-bit fits with 6K-8K 1920x1080 context!)
run_bench "w2a16_1x24gb_mtp3" 3 0.30 6144 8 "1,4"
run_bench "w2a16_1x24gb_mtp0" 0 0.30 8192 8 "1,4,8"

# 2. Consumer 32 GiB VRAM profile (exact apples-to-apples vs 4-bit W4A16 & BF16!)
run_bench "w2a16_1x32gb_mtp0" 0 0.40 16384 32 "1,4,8,16"
run_bench "w2a16_1x32gb_mtp3" 3 0.40 16384 32 "1,4,8,16"

# 3. Micro-kernel roofline (Humming W2A16 vs BF16), real 2-bit PLE audit, & decode HBM traffic breakdown
echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Stage 10B Micro-Kernel Roofline & 2-Bit PLE Audit"
echo "========================================================================"
podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -v "$CACHE_DIR:$CACHE_DIR" \
    -w "$REPO_DIR" \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTHONPATH="$REPO_DIR/scripts/eval/qwen4_moe/vllm_patch:$REPO_DIR" \
    -e HOME="$CACHE_DIR" \
    -e HF_HOME="$CACHE_DIR/hf" \
    -e TMPDIR="$CACHE_DIR/tmp" \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    "$IMAGE" \
    python3 "$REPO_DIR/scripts/eval/qwen4_moe/stage10_kernel_and_ple_audit.py" \
        --export-dir "$W2_MODEL" \
        --bf16-model-path "$WORK_ROOT/models/Qwen4-35B-A3B-SFT-ep025-Champion" \
        --out-json "$OUT_DIR/stage10b_kernel_and_ple_audit.json"

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] STAGE 10B SINGLE-GPU BENCHMARK COMPLETE!"
echo "========================================================================"
