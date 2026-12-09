#!/usr/bin/env bash
# Stage 9B Edge Deployment Optimization & Single-GPU Verification ($0 GCP)
# Runs inside ONE 4x A100-80GB interactive node (~20-25 min total):
#   1. Single-GPU (TP=1) consumer VRAM serving benchmarks (1x32 GiB MTP=0, 1x32 GiB MTP=3, 1x24 GiB RTX 4090 probe, 1x80 GiB BF16 ref)
#   2. Bit-exact Apple Silicon MLX 4-bit + Packed 4-Bit PLE Edge Release export & parity verification
set -euo pipefail

REPO_DIR="${REPO_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/G1}"
OUT_DIR="${OUT_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/stage9b-edge-bench}"
MLX_RELEASE_DIR="${MLX_RELEASE_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/edge-release/Qwen4-35B-A3B-G1-OPD-QAD-W4A16-MLX}"
SOURCE_JSONL="${SOURCE_JSONL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/data/stage8_heldout_128.jsonl}"
IMAGES_DIR="${IMAGES_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/data/heldout_128_images}"
IMAGE="${IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
TRAIN_PY="${TRAIN_PY:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/train-venv/bin/python}"
JOB_TAG="${SLURM_JOB_ID:-local}"
CACHE_DIR="/tmp/qwen4-s9b-${JOB_TAG}"
mkdir -p "$OUT_DIR" "$CACHE_DIR/xdg" "$CACHE_DIR/vllm" "$CACHE_DIR/inductor" "$CACHE_DIR/triton" "$CACHE_DIR/hf"

BF16_MODEL="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B-SFT-ep025-Champion"
CHAMP_W4A16="/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8_sft_ep025_onpolicy_qad_g64/export_w4a16_g64"

run_bench() {
    local profile="$1"
    local model="$2"
    local mtp="$3"
    local util="$4"
    local maxlen="$5"
    local maxseqs="$6"
    local bsizes="$7"
    echo "========================================================================"
    echo "[$(date -u +%H:%M:%SZ)] Stage 9B Single-GPU Bench: ${profile} (mtp=${mtp}, util=${util}, maxlen=${maxlen}, maxseqs=${maxseqs})"
    echo "========================================================================"
    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        -v /pscratch:/pscratch \
        -v "$CACHE_DIR:$CACHE_DIR" \
        -w "$REPO_DIR" \
        -e CUDA_VISIBLE_DEVICES=0 \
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
        python3 "$REPO_DIR/scripts/eval/qwen4_moe/stage9b_single_gpu_bench.py" \
            --profile-name "$profile" \
            --model-path "$model" \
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

# 1. Consumer 32 GiB VRAM profile (RTX 5090 / 32GB workstation): W4A16 On-Policy QAD with MTP k=0 vs MTP k=3
run_bench "w4a16_1x32gb_mtp0" "$CHAMP_W4A16" 0 0.40 16384 32 "1,4,8,16"
run_bench "w4a16_1x32gb_mtp3" "$CHAMP_W4A16" 3 0.40 16384 32 "1,4,8,16"

# 2. Extreme 24 GiB consumer VRAM probe (RTX 4090 class, 8K GUI context, max_num_seqs=8, MTP k=3)
run_bench "w4a16_1x24gb_mtp3" "$CHAMP_W4A16" 3 0.30 8192 8 "1,4"

# 3. Single-GPU BF16 Reference (1x 80 GiB A100, MTP k=3 -> proves BF16 exceeds 64 GiB single-GPU!)
run_bench "bf16_1x80gb_mtp3" "$BF16_MODEL" 3 0.96 16384 32 "1,4,8"

# 4. Bit-Exact Apple Silicon MLX 4-Bit + Packed 4-Bit PLE Edge Release Export & 0-ULP Parity Audit
echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Stage 9B Bit-Exact MLX 4-Bit + 4-Bit PLE Edge Export"
echo "========================================================================"
podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
    -v /pscratch:/pscratch \
    -v "$CACHE_DIR:$CACHE_DIR" \
    -w "$REPO_DIR" \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTHONPATH="$REPO_DIR" \
    -e HOME="$CACHE_DIR" \
    -e USE_HUB_KERNELS=0 \
    -e HF_HUB_OFFLINE=1 \
    "$IMAGE" \
    "$TRAIN_PY" "$REPO_DIR/scripts/eval/qwen4_moe/stage9b_export_mlx_4bit_edge.py" \
        --src-export-dir "$CHAMP_W4A16" \
        --out-dir "$MLX_RELEASE_DIR" \
        --report-json "$OUT_DIR/mlx_edge_release_report.json" \
        --group-size 64

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] STAGE 9B EDGE OPTIMIZATION & BENCHMARK COMPLETE!"
echo "========================================================================"
