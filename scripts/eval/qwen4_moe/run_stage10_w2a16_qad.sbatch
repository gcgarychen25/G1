#!/usr/bin/env bash
#SBATCH --job-name=g1-stage10-w2a16
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/w2a16_exp/slurm-stage10-w2a16-%j.log
#
# Stage 10 Extreme 2-Bit (W2A16) Hadamard + Lloyd-Max + 2-Phase End-to-End On-Policy QAD Pipeline
# Runs inside ONE 4x A100-80GB allocation (~1h20m total):
#   Phase 1 (~30m): Warm-start 2-bit Hadamard+Lloyd-Max QAD (200 steps on 1,360 pre-cached turns:
#                   720 BF16 Champion + 640 W4A16 On-Policy, ZERO teacher forward cost!)
#                   Trains: 32.2B routed expert W_rot (BF16 SR-Lion STE) + 1.0B scales/zeros (FP32 AdamW)
#                   + ~2.5B BF16 recovery backbone (Shared Expert, DeltaNet, QSA, Norms; Vision/Router/lm_head/PLE frozen).
#   Phase 1.5 (~8m): Generate 640 fresh 2-bit student on-policy rollouts on real 1920x1080 OSWorld states
#                   via native vLLM Humming W2A16 CUDA MoE kernels + audit Phase-1 on held-out 128 turns.
#   Phase 2 (~35m): True 2-bit On-Policy QAD (Pass 0 frozen BF16 Teacher Top-64 scoring on 640 2-bit rollouts
#                   -> 160 steps hybrid 0.7 RKL + 0.3 JSD resuming continuous Phase-1 latent weights!).
#   Phase 3 (~5m):  Export final Stage 10 Extreme 2-Bit Champion (`export_w2a16_humming_g64_h64`),
#                   run held-out 128-turn comparison vs BF16 & 4-bit QAD, and clean up temporary latent dir.
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4}"
REPO_DIR="${REPO_DIR:-$WORK_ROOT/G1}"
EXP_DIR="${EXP_DIR:-$WORK_ROOT/w2a16_exp/stage10_w2a16_opd_qad_g64_h64}"
IMAGE="${IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
TRAIN_PY="${TRAIN_PY:-$WORK_ROOT/train-venv/bin/python}"
BF16_MODEL="${BF16_MODEL:-$WORK_ROOT/models/Qwen4-35B-A3B-SFT-ep025-Champion}"
PLE_CACHE="${PLE_CACHE:-$WORK_ROOT/models/ple-cache-bf16.bin}"

# Pre-cached Stage 8 teacher Top-64 logits & 1920x1080 trajectories
STATIC_JSONL="$WORK_ROOT/qad/data/stage8_sft_ep025_static_720.jsonl"
STATIC_CACHE="$WORK_ROOT/qad/stage8_sft_ep025_static_qad_g64/teacher_cache/teacher_topk_cache.pt"
W4_OPD_JSONL="$WORK_ROOT/qad/data/stage8_w4a16_onpolicy_640.jsonl"
W4_OPD_CACHE="$WORK_ROOT/qad/stage8_sft_ep025_onpolicy_qad_g64/teacher_cache/teacher_topk_cache.pt"
TRAIN_IMAGES="$WORK_ROOT/qad/data/static_bf16_images"
HELDOUT_JSONL="$WORK_ROOT/qad/data/stage8_heldout_128.jsonl"
HELDOUT_IMAGES="$WORK_ROOT/qad/data/heldout_128_images"
S8_AUDIT_DIR="$WORK_ROOT/qad/stage8-heldout-128-audit"

GROUP_SIZE="${GROUP_SIZE:-64}"
HAD_BLK="${HAD_BLK:-64}"
PHASE1_STEPS="${PHASE1_STEPS:-100}"
PHASE2_STEPS="${PHASE2_STEPS:-80}"
JOB_TAG="${SLURM_JOB_ID:-interactive-$(date -u +%Y%m%dT%H%M%SZ)}"

mkdir -p "$EXP_DIR" "$EXP_DIR/phase1" "$EXP_DIR/phase2" "$EXP_DIR/audit"
CACHE_DIR="/tmp/qwen4-s10-w2-${JOB_TAG}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/inductor" "$CACHE_DIR/triton" "$CACHE_DIR/flashinfer" "$CACHE_DIR/xdg" "$CACHE_DIR/hf" "$CACHE_DIR/tmp"

GPU_CSV="$EXP_DIR/stage10-gpu-${JOB_TAG}.csv"
RAM_CSV="$EXP_DIR/stage10-ram-${JOB_TAG}.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw \
    --format=csv,nounits -l 1 > "$GPU_CSV" &
SMI_PID=$!
(
    echo "timestamp_utc,mem_total_mib,mem_used_mib,mem_available_mib"
    while true; do
        ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        read -r tot used avail < <(free -m | awk '/^Mem:/ {print $2, $3, $7}')
        echo "${ts},${tot},${used},${avail}"
        sleep 5
    done
) > "$RAM_CSV" &
RAM_PID=$!

cleanup() {
    local rc=$?
    set +e
    kill "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    wait "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    if [[ -s "$GPU_CSV" ]]; then
        awk -F',' 'NR>1 {gsub(/^[ \t]+|[ \t]+$/, "", $5); if ($5+0 > m) m = $5+0} END {printf "[Telemetry] Peak GPU HBM: %.0f MiB (%.2f GiB / 80.00 GiB)\n", m, m/1024.0}' "$GPU_CSV" || true
    fi
    if [[ -s "$RAM_CSV" ]]; then
        awk -F',' 'NR>1 {if ($3+0 > m) m = $3+0} END {printf "[Telemetry] Peak Host RAM: %.2f GB\n", m/1024.0}' "$RAM_CSV" || true
    fi
    rm -rf "$CACHE_DIR" 2>/dev/null || true
    echo "[$(date -u +%H:%M:%SZ)] Stage 10 W2A16 pipeline exit (rc=${rc})."
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

COMMON_ENV=(
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER
    -v "$CACHE_DIR:$CACHE_DIR"
    -w "$REPO_DIR"
    -e PYTHONPATH="$REPO_DIR/scripts/eval/qwen4_moe/vllm_patch:$REPO_DIR"
    -e HOME="$CACHE_DIR"
    -e XDG_CACHE_HOME="$CACHE_DIR/xdg"
    -e VLLM_CACHE_ROOT="$CACHE_DIR/vllm"
    -e TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/inductor"
    -e TRITON_CACHE_DIR="$CACHE_DIR/triton"
    -e FLASHINFER_WORKSPACE_BASE="$CACHE_DIR/flashinfer"
    -e HF_HOME="$CACHE_DIR/hf"
    -e TMPDIR="$CACHE_DIR/tmp"
    -e HF_HUB_OFFLINE=1
    -e TRANSFORMERS_OFFLINE=1
    -e USE_HUB_KERNELS=0
    -e VLLM_NO_USAGE_STATS=1
    -e TOKENIZERS_PARALLELISM=false
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    -e OMP_NUM_THREADS=4
    -e PYTHONUNBUFFERED=1
    -e SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-}"
)

PHASE1_EXPORT="$EXP_DIR/phase1/export_w2a16_p1"
PHASE1_LATENT="$EXP_DIR/phase1/latent_state"
PHASE2_ROLLOUTS="$EXP_DIR/phase2/w2a16_onpolicy_640.jsonl"
PHASE2_AUDIT="$EXP_DIR/phase2/w2a16_onpolicy_640_audit.json"
PHASE2_TEACHER_CACHE="$EXP_DIR/phase2/teacher_topk_cache.pt"
FINAL_EXPORT="$EXP_DIR/export_w2a16_humming_g${GROUP_SIZE}_h${HAD_BLK}"

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] PHASE 1: Warm-Start 2-Bit Hadamard+Lloyd-Max Recovery QAD (${PHASE1_STEPS} steps, 1,360 cached turns)"
echo "========================================================================"
if [[ ! -s "$EXP_DIR/phase1/qad-p1-summary.json" ]]; then
    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        "${COMMON_ENV[@]}" \
        "$IMAGE" \
        "$TRAIN_PY" -m torch.distributed.run --standalone --nproc_per_node=4 \
            -m g1.training.qad.w2a16_humming \
            --mode train_qad \
            --model-path "$BF16_MODEL" \
            --ple-cache-path "$PLE_CACHE" \
            --trajectories-jsonl "$STATIC_JSONL" --images-dir "$TRAIN_IMAGES" --teacher-cache "$STATIC_CACHE" --max-turns 640 \
            --trajectories-jsonl "$W4_OPD_JSONL" --images-dir "$TRAIN_IMAGES" --teacher-cache "$W4_OPD_CACHE" --max-turns 640 \
            --export-dir "$PHASE1_EXPORT" \
            --save-latent-dir "$PHASE1_LATENT" \
            --checkpoint-dir "$EXP_DIR/phase1/rolling_ckpt" \
            --save-every-steps 40 \
            --out-summary "$EXP_DIR/phase1/qad-p1-summary.json" \
            --group-size "$GROUP_SIZE" \
            --hadamard-block-size "$HAD_BLK" \
            --lloyd-max-iters 10 \
            --distill-loss jsd_0.5 \
            --rkl-weight 0.5 \
            --num-steps "$PHASE1_STEPS" \
            --batch-turns-per-rank 1 \
            --expert-lr 5e-6 \
            --scale-lr 5e-6 \
            --zero-lr 2e-5 \
            --backbone-lr 5e-6 \
            --max-grad-norm 0.5 \
            --warmup-ratio 0.08 \
            --min-lr-ratio 0.15 \
            --seed 42
fi

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] PHASE 1.5A: Held-Out 128-Turn Audit of Phase-1 2-Bit Student"
echo "========================================================================"
if [[ ! -s "$EXP_DIR/audit/heldout128_p1_audit.json" ]]; then
    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        "${COMMON_ENV[@]}" -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
        "$IMAGE" \
        python3 "$REPO_DIR/scripts/eval/qwen4_moe/generate_qad_onpolicy_rollouts.py" \
            --model-path "$PHASE1_EXPORT" \
            --source-jsonl "$HELDOUT_JSONL" \
            --images-dir "$HELDOUT_IMAGES" \
            --out-jsonl "$EXP_DIR/audit/heldout128_p1_rollouts.jsonl" \
            --out-audit "$EXP_DIR/audit/heldout128_p1_audit.json" \
            --max-turns 128 --chunk-size 64 --tp 4 --mtp-tokens 3 \
            --temperature 0.0 --top-p 1.0 --max-tokens 1024 --max-model-len 16384 --seed 42
fi

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] PHASE 1.5B: Generate 640 Fresh 2-Bit Student On-Policy Rollouts (vLLM Humming W2A16)"
echo "========================================================================"
if [[ ! -s "$PHASE2_ROLLOUTS" ]]; then
    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        "${COMMON_ENV[@]}" -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
        "$IMAGE" \
        python3 "$REPO_DIR/scripts/eval/qwen4_moe/generate_qad_onpolicy_rollouts.py" \
            --model-path "$PHASE1_EXPORT" \
            --source-jsonl "$STATIC_JSONL" \
            --images-dir "$TRAIN_IMAGES" \
            --out-jsonl "$PHASE2_ROLLOUTS" \
            --out-audit "$PHASE2_AUDIT" \
            --max-turns 640 --chunk-size 64 --tp 4 --mtp-tokens 3 \
            --temperature 0.6 --top-p 0.95 --max-tokens 1024 --max-model-len 16384 --seed 101
fi

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] PHASE 2: True 2-Bit On-Policy QAD (${PHASE2_STEPS} steps, 0.7 RKL + 0.3 JSD, Resuming Latent Weights)"
echo "========================================================================"
if [[ ! -s "$EXP_DIR/phase2/qad-p2-summary.json" ]]; then
    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        "${COMMON_ENV[@]}" \
        "$IMAGE" \
        "$TRAIN_PY" -m torch.distributed.run --standalone --nproc_per_node=4 \
            -m g1.training.qad.w2a16_humming \
            --mode train_qad \
            --model-path "$BF16_MODEL" \
            --teacher-model-path "$BF16_MODEL" \
            --ple-cache-path "$PLE_CACHE" \
            --trajectories-jsonl "$PHASE2_ROLLOUTS" --images-dir "$TRAIN_IMAGES" --teacher-cache "$PHASE2_TEACHER_CACHE" \
            --resume-latent-dir "$PHASE1_LATENT" \
            --checkpoint-dir "$EXP_DIR/phase2/rolling_ckpt" \
            --save-every-steps 40 \
            --export-dir "$FINAL_EXPORT" \
            --out-summary "$EXP_DIR/phase2/qad-p2-summary.json" \
            --group-size "$GROUP_SIZE" \
            --hadamard-block-size "$HAD_BLK" \
            --lloyd-max-iters 10 \
            --distill-loss hybrid_rkl_jsd \
            --rkl-weight 0.7 \
            --num-steps "$PHASE2_STEPS" \
            --batch-turns-per-rank 1 \
            --expert-lr 2e-6 \
            --scale-lr 2e-6 \
            --zero-lr 1e-5 \
            --backbone-lr 2e-6 \
            --max-grad-norm 0.5 \
            --warmup-ratio 0.10 \
            --min-lr-ratio 0.10 \
            --seed 102
fi

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] PHASE 3: Final Held-Out 128-Turn Comparison (BF16 vs 4-Bit OPD-QAD vs 2-Bit PTQ / P1 / P2)"
echo "========================================================================"
podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
    "${COMMON_ENV[@]}" -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    "$IMAGE" \
    python3 "$REPO_DIR/scripts/eval/qwen4_moe/generate_qad_onpolicy_rollouts.py" \
        --model-path "$FINAL_EXPORT" \
        --source-jsonl "$HELDOUT_JSONL" \
        --images-dir "$HELDOUT_IMAGES" \
        --out-jsonl "$EXP_DIR/audit/heldout128_p2_rollouts.jsonl" \
        --out-audit "$EXP_DIR/audit/heldout128_p2_audit.json" \
        --max-turns 128 --chunk-size 64 --tp 4 --mtp-tokens 3 \
        --temperature 0.0 --top-p 1.0 --max-tokens 1024 --max-model-len 16384 --seed 42

podman-hpc run --rm --net=host --ipc=host --entrypoint "" \
    "${COMMON_ENV[@]}" \
    "$IMAGE" \
    python3 "$REPO_DIR/scripts/eval/qwen4_moe/compare_stage8_heldout.py" \
        --reference-name "bf16_champion" \
        --reference-jsonl "$S8_AUDIT_DIR/bf16_champion_rollouts.jsonl" \
        --reference-audit "$S8_AUDIT_DIR/bf16_champion_audit.json" \
        --candidate "onpolicy_qad_w4a16=$S8_AUDIT_DIR/onpolicy_qad_w4a16_rollouts.jsonl:$S8_AUDIT_DIR/onpolicy_qad_w4a16_audit.json" \
        --candidate "w2a16_p1_warm=$EXP_DIR/audit/heldout128_p1_rollouts.jsonl:$EXP_DIR/audit/heldout128_p1_audit.json" \
        --candidate "w2a16_p2_opd=$EXP_DIR/audit/heldout128_p2_rollouts.jsonl:$EXP_DIR/audit/heldout128_p2_audit.json" \
        --out-json "$EXP_DIR/audit/stage10-heldout-128-comparison.json"

# Clean up heavy temporary latent shards once Phase 2 final export succeeds
rm -rf "$PHASE1_LATENT" "$PHASE1_EXPORT" "$EXP_DIR/phase1/rolling_ckpt" "$EXP_DIR/phase2/rolling_ckpt" 2>/dev/null || true

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] STAGE 10 EXTREME 2-BIT ON-POLICY QAD PIPELINE COMPLETE!"
echo "  Final Export: $FINAL_EXPORT"
echo "========================================================================"
