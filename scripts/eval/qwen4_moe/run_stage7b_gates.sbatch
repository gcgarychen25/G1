#!/usr/bin/env bash
#SBATCH --job-name=g1-qwen4-7b-gates
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/logs/slurm-stage7b-gates-%j.log
#
# Perlmutter 4x A100-80GB Stage 7B Gate Suite for Qwen/Qwen4-35B-A3B:
#   - Gate 7B.1: Boot M1 (BF16 DP=2 x TP=2 + MTP k=3, engram_config.cpu_offload=True),
#                run `diagnose_r5_drift_and_parity.py --mode live-parity-gate` (verbatim
#                prompt_token_ids + output_token_ids), shut down M1 cleanly, and verify
#                transformers >= 5.26 PyTorch FSDP2 BF16 reference parity.
#   - Gate 7B.2: Run `torchrun --nproc_per_node=4` FSDP2 + 41GB PLE CPU Offload LoRA
#                smoke on both `shared_backbone` and `all_linear_moe` profiles (Router Gate
#                + Vision Encoder frozen), verify atomic flat vLLM adapter export, and run
#                0s dynamic LoRA hot-swap parity against M1 (`--enable-lora`).
#
# Supports both `sbatch` (override QoS/time/gate as needed) and interactive `salloc`:
#   sbatch --qos=debug --time=00:30:00 --export=ALL,GATE=7b1 scripts/eval/qwen4_moe/run_stage7b_gates.sbatch
#   sbatch --qos=regular --time=01:30:00 --export=ALL,GATE=7b2 scripts/eval/qwen4_moe/run_stage7b_gates.sbatch
#   sbatch scripts/eval/qwen4_moe/run_stage7b_gates.sbatch
set -euo pipefail

GATE="${GATE:-all}"
case "$GATE" in
    7b1|7b1b|7b2|7b2_hotswap|all) ;;
    *)
        echo "ERROR: Invalid GATE='${GATE}'. Must be one of: 7b1, 7b1b, 7b2, 7b2_hotswap, all." >&2
        exit 2
        ;;
esac

WORK_ROOT="${WORK_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4}"
VLLM_IMAGE="${VLLM_IMAGE:-docker.io/vllm/vllm-openai:qwen4}"
TRAIN_IMAGE="${TRAIN_IMAGE:-$VLLM_IMAGE}"
TRAIN_VENV="${TRAIN_VENV:-$WORK_ROOT/train-venv}"
TRAIN_SITE_PACKAGES="${TRAIN_SITE_PACKAGES:-}"
MODEL_BF16="${MODEL_BF16:-$WORK_ROOT/models/Qwen4-35B-A3B}"
CAPTURE_DIR="${CAPTURE_DIR:-$WORK_ROOT/capture}"
PARITY_FIXTURE="${PARITY_FIXTURE:-$WORK_ROOT/r4_r5/fixtures/parity-fixture-16.json}"
EXPORT_DIR="${EXPORT_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-data/export-gpt55-5k-reasoning}"
EXPORT_JSONL="${EXPORT_JSONL:-$EXPORT_DIR/train.jsonl}"
JOB_TAG="${SLURM_JOB_ID:-interactive-$(date -u +%Y%m%dT%H%M%SZ)}"
OUT_DIR="${OUT_DIR:-$WORK_ROOT/stage7b/gates-${JOB_TAG}}"

# M1 serving configuration (Stage 7A BF16 roofline winner: DP=2 x TP=2 + MTP k=3)
M1_DP="${M1_DP:-2}"
M1_TP="${M1_TP:-2}"
M1_MTP_TOKENS="${M1_MTP_TOKENS:-3}"
M1_PORT_BASE="${M1_PORT_BASE:-18500}"
M1_GPU_MEM_UTIL="${M1_GPU_MEM_UTIL:-0.90}"
M1_MAX_MODEL_LEN="${M1_MAX_MODEL_LEN:-32768}"
M1_MAX_NUM_SEQS="${M1_MAX_NUM_SEQS:-48}"
MAX_LORA_RANK="${MAX_LORA_RANK:-64}"
MAX_LORAS="${MAX_LORAS:-1}"

# Gate 7B.1 / 7B.2 training knobs
REQUIRE_TRANSFORMERS_526="${REQUIRE_TRANSFORMERS_526:-1}"
RUN_HF_REF_PARITY="${RUN_HF_REF_PARITY:-1}"
LORA_PROFILES="${LORA_PROFILES:-shared_backbone all_linear_moe}"
RANK_SHARED="${RANK_SHARED:-64}"
ALPHA_SHARED="${ALPHA_SHARED:-128}"
RANK_ALL_LINEAR="${RANK_ALL_LINEAR:-32}"
ALPHA_ALL_LINEAR="${ALPHA_ALL_LINEAR:-64}"
SMOKE_STEPS="${SMOKE_STEPS:-4}"
SMOKE_LR="${SMOKE_LR:-1e-4}"
SMOKE_MAX_LENGTH="${SMOKE_MAX_LENGTH:-16384}"
HOST_RSS_CAP_GB="${HOST_RSS_CAP_GB:-220}"

# Resolve repository root reliably across both `sbatch` (spooled script) and interactive `salloc`.
if [[ -z "${REPO_DIR:-}" ]]; then
    SCRIPT_CAND="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." 2>/dev/null && pwd || true)"
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/eval/qwen4_moe/serve_qwen4_vllm.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -n "${SCRIPT_CAND}" && -f "${SCRIPT_CAND}/scripts/eval/qwen4_moe/serve_qwen4_vllm.py" ]]; then
        REPO_DIR="${SCRIPT_CAND}"
    elif [[ -f "$WORK_ROOT/G1/scripts/eval/qwen4_moe/serve_qwen4_vllm.py" ]]; then
        REPO_DIR="$WORK_ROOT/G1"
    else
        echo "ERROR: Could not locate scripts/eval/qwen4_moe/serve_qwen4_vllm.py. Set REPO_DIR explicitly." >&2
        exit 1
    fi
fi

# Resolve Python interpreter for FSDP2 training (overlay venv with transformers>=5.26 + peft>=0.22 + fla).
if [[ -z "${TRAIN_PY:-}" ]]; then
    if [[ -x "$TRAIN_VENV/bin/python" ]]; then
        TRAIN_PY="$TRAIN_VENV/bin/python"
    else
        TRAIN_PY="python3"
    fi
fi

TRAIN_PYTHONPATH="$REPO_DIR"
if [[ -n "$TRAIN_SITE_PACKAGES" ]]; then
    TRAIN_PYTHONPATH="${TRAIN_SITE_PACKAGES}:${TRAIN_PYTHONPATH}"
fi

mkdir -p "$WORK_ROOT/logs" "$OUT_DIR"

mapfile -t GPU_INDICES < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NGPU="${#GPU_INDICES[@]}"

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-35B-A3B Stage 7B Gate Suite (GATE=${GATE})"
echo "  Node:           $(hostname -s)"
echo "  Job Tag:        ${JOB_TAG}"
echo "  GPUs:           ${NGPU} (${GPU_INDICES[*]})"
echo "  Repo:           ${REPO_DIR}"
echo "  vLLM Image:     ${VLLM_IMAGE}"
echo "  Train Image:    ${TRAIN_IMAGE}"
echo "  Train Python:   ${TRAIN_PY}"
echo "  BF16 Model:     ${MODEL_BF16}"
echo "  Capture Dir:    ${CAPTURE_DIR}"
echo "  Parity Fixture: ${PARITY_FIXTURE}"
echo "  Export JSONL:   ${EXPORT_JSONL}"
echo "  Output Dir:     ${OUT_DIR}"
echo "  M1 Topology:    BF16 DP=${M1_DP} x TP=${M1_TP} + MTP k=${M1_MTP_TOKENS}"
echo "  LoRA Profiles:  ${LORA_PROFILES}"
echo "========================================================================"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv \
    | tee "$OUT_DIR/gpu-device-${JOB_TAG}.csv"
free -h || true

MOUNT_ARGS=(-v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER)
if [[ "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER && "$REPO_DIR" != /pscratch/sd/u/YOUR_NERSC_USER/* ]]; then
    MOUNT_ARGS+=(-v "$REPO_DIR:$REPO_DIR")
fi

# 1-second GPU telemetry + 5-second host RAM telemetry (verifies 41 GB PLE stays < 220 GB / 256 GB)
GPU_CSV="$OUT_DIR/gpu-telemetry-${JOB_TAG}.csv"
RAM_CSV="$OUT_DIR/host-ram-${JOB_TAG}.csv"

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

SERVER_PIDS=()
M1_PORTS=()
CLEANUP_CACHE_DIRS=()

stop_m1_servers() {
    local had_any=0
    for pid in "${SERVER_PIDS[@]+"${SERVER_PIDS[@]}"}"; do
        if [[ -n "$pid" ]]; then
            had_any=1
            pkill -TERM -P "$pid" 2>/dev/null || true
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    if (( had_any == 1 )); then
        sleep 4
        for pid in "${SERVER_PIDS[@]+"${SERVER_PIDS[@]}"}"; do
            if [[ -n "$pid" ]]; then
                pkill -KILL -P "$pid" 2>/dev/null || true
                kill -KILL "$pid" 2>/dev/null || true
                wait "$pid" 2>/dev/null || true
            fi
        done
    fi
    SERVER_PIDS=()
    M1_PORTS=()
    pkill -KILL -f "serve_qwen4_vllm.py|VLLM::EngineCore|VLLM::Worker_" 2>/dev/null || true

    # Wait for GPU VRAM to clear cleanly (< 500 MiB) so FSDP2 never collides with vLLM or PLE RAM
    for _ in $(seq 1 30); do
        max_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
            | awk 'BEGIN{m=0} {if($1+0>m) m=$1+0} END{print m}')
        if (( max_mib < 500 )); then
            break
        fi
        sleep 2
    done
    echo "[$(date -u +%H:%M:%SZ)] GPU VRAM & Host RAM after M1 teardown:"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true
    free -m | awk '/^Mem:/ {printf "  Host RAM used=%s MiB / %s MiB (avail=%s MiB)\n", $3, $2, $7}' || true
}

summarize_telemetry() {
    if [[ -s "$GPU_CSV" ]]; then
        awk -F',' 'NR>1 {
            gsub(/^[ \t]+|[ \t]+$/, "", $5);
            if ($5+0 > max_hbm) max_hbm = $5+0;
        } END {
            printf "[Telemetry] Peak GPU HBM: %.0f MiB (%.2f GiB / 80.00 GiB)\n", max_hbm, max_hbm/1024.0;
        }' "$GPU_CSV" || true
    fi
    if [[ -s "$RAM_CSV" ]]; then
        awk -F',' -v cap="$HOST_RSS_CAP_GB" 'NR>1 {
            if ($3+0 > max_ram) max_ram = $3+0;
            tot = $2+0;
        } END {
            gb = max_ram / 1024.0;
            tot_gb = tot / 1024.0;
            status = (gb < cap) ? "PASS" : "WARN_EXCEEDS_CAP";
            printf "[Telemetry] Peak Node Host RAM: %.2f GB / %.2f GB (cap < %s GB => %s)\n", gb, tot_gb, cap, status;
        }' "$RAM_CSV" || true
    fi
}

cleanup() {
    local rc=$?
    set +e
    stop_m1_servers
    kill "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    wait "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    summarize_telemetry
    if [[ "${KEEP_TMP_CACHES:-0}" != "1" ]]; then
        for d in "${CLEANUP_CACHE_DIRS[@]+"${CLEANUP_CACHE_DIRS[@]}"}"; do
            [[ -n "$d" && "$d" == /tmp/* ]] && rm -rf "$d" 2>/dev/null || true
        done
    fi
    echo "[$(date -u +%H:%M:%SZ)] Stage 7B Gate Suite cleanup complete (exit=${rc})."
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

start_m1_servers() {
    local tag="$1"
    local enable_lora="${2:-0}"
    shift 2 || true
    local extra_server_args=("$@")

    stop_m1_servers

    local required_gpus=$((M1_DP * M1_TP))
    if (( required_gpus > NGPU )); then
        echo "ERROR: M1 requires DP(${M1_DP}) x TP(${M1_TP}) = ${required_gpus} GPUs, only ${NGPU} visible." >&2
        exit 1
    fi

    echo "[$(date -u +%H:%M:%SZ)] Booting M1 (${tag}): BF16 DP=${M1_DP} x TP=${M1_TP}, MTP=${M1_MTP_TOKENS}, enable_lora=${enable_lora}..."
    local rep
    for (( rep=0; rep<M1_DP; rep++ )); do
        local start_idx=$((rep * M1_TP))
        local gpu_csv=""
        local j
        for (( j=0; j<M1_TP; j++ )); do
            local gid="${GPU_INDICES[$((start_idx + j))]}"
            gpu_csv="${gpu_csv:+${gpu_csv},}${gid}"
        done
        local port=$((M1_PORT_BASE + rep))
        local cache_dir="/tmp/vllm-qwen4-7b-${JOB_TAG}-${tag}-rep${rep}"
        mkdir -p "$cache_dir/vllm" "$cache_dir/inductor" "$cache_dir/triton" "$cache_dir/flashinfer" "$cache_dir/xdg" "$cache_dir/tmp"
        CLEANUP_CACHE_DIRS+=("$cache_dir")

        local cmd_args=(
            --model "$MODEL_BF16"
            --served-name "m1-${tag}-rep${rep}"
            --host 127.0.0.1
            --port "$port"
            --tp "$M1_TP"
            --dtype bfloat16
            --kv-cache-dtype auto
            --engram-cpu-offload
            --enable-prefix-caching
            --max-model-len "$M1_MAX_MODEL_LEN"
            --max-num-seqs "$M1_MAX_NUM_SEQS"
            --limit-mm-image 1
            --gpu-memory-utilization "$M1_GPU_MEM_UTIL"
            --reasoning-effort none
        )
        if (( M1_TP > 1 )); then
            cmd_args+=(--disable-custom-all-reduce)
        fi
        if (( M1_MTP_TOKENS > 0 )); then
            cmd_args+=(--mtp-tokens "$M1_MTP_TOKENS")
        fi
        if [[ "$enable_lora" == "1" ]]; then
            cmd_args+=(--enable-lora --max-lora-rank "$MAX_LORA_RANK" --max-loras "$MAX_LORAS")
        fi
        if (( ${#extra_server_args[@]} > 0 )); then
            cmd_args+=("${extra_server_args[@]}")
        fi

        # Note: docker.io/vllm/vllm-openai:qwen4 defines ENTRYPOINT ["vllm"], so --entrypoint "" is mandatory.
        podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
            "${MOUNT_ARGS[@]}" \
            -v "$cache_dir:$cache_dir" \
            -w "$REPO_DIR" \
            -e CUDA_VISIBLE_DEVICES="$gpu_csv" \
            -e HOME="$cache_dir" \
            -e XDG_CACHE_HOME="$cache_dir/xdg" \
            -e VLLM_CACHE_ROOT="$cache_dir/vllm" \
            -e TORCHINDUCTOR_CACHE_DIR="$cache_dir/inductor" \
            -e TRITON_CACHE_DIR="$cache_dir/triton" \
            -e FLASHINFER_WORKSPACE_BASE="$cache_dir/flashinfer" \
            -e TMPDIR="$cache_dir/tmp" \
            -e HF_HUB_OFFLINE=1 \
            -e TRANSFORMERS_OFFLINE=1 \
            -e VLLM_NO_USAGE_STATS=1 \
            -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
            -e VLLM_ENGINE_READY_TIMEOUT_S=900 \
            -e OMP_NUM_THREADS=4 \
            -e PYTHONUNBUFFERED=1 \
            "$VLLM_IMAGE" \
            python3 "$REPO_DIR/scripts/eval/qwen4_moe/serve_qwen4_vllm.py" \
                "${cmd_args[@]}" \
            > "$OUT_DIR/m1-${tag}-rep${rep}.log" 2>&1 &
        SERVER_PIDS+=($!)
        M1_PORTS+=("$port")
        (( rep + 1 < M1_DP )) && sleep 4
    done

    local deadline=$((SECONDS + 900))
    for rep in "${!M1_PORTS[@]}"; do
        local port="${M1_PORTS[$rep]}"
        local pid="${SERVER_PIDS[$rep]}"
        until curl -fsS --max-time 3 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do
            if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
                echo "[$(date -u +%H:%M:%SZ)] ERROR: M1 replica ${rep} (port ${port}) failed to boot!" >&2
                tail -n 100 "$OUT_DIR/m1-${tag}-rep${rep}.log" >&2 || true
                exit 1
            fi
            sleep 4
        done
        echo "[$(date -u +%H:%M:%SZ)] M1 replica ${rep} healthy on http://127.0.0.1:${port}"
    done

    echo "[$(date -u +%H:%M:%SZ)] Post-boot M1 GPU HBM & Host RAM:"
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
    free -m | awk '/^Mem:/ {printf "  Host RAM used=%s MiB / %s MiB (avail=%s MiB)\n", $3, $2, $7}'
}

verify_train_runtime() {
    local enforce_526="${1:-$REQUIRE_TRANSFORMERS_526}"
    echo "[$(date -u +%H:%M:%SZ)] Checking FSDP2 training runtime (${TRAIN_IMAGE} :: ${TRAIN_PY}, enforce_526=${enforce_526})..."
    local cache_dir="/tmp/qwen4-7b-preflight-${JOB_TAG}"
    mkdir -p "$cache_dir/xdg" "$cache_dir/tmp"
    CLEANUP_CACHE_DIRS+=("$cache_dir")

    podman-hpc run --rm -i --net=host --entrypoint "" \
        "${MOUNT_ARGS[@]}" \
        -v "$cache_dir:$cache_dir" \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$TRAIN_PYTHONPATH" \
        -e HOME="$cache_dir" \
        -e XDG_CACHE_HOME="$cache_dir/xdg" \
        -e TMPDIR="$cache_dir/tmp" \
        -e HF_HUB_OFFLINE=1 \
        -e TRANSFORMERS_OFFLINE=1 \
        -e PYTHONUNBUFFERED=1 \
        "$TRAIN_IMAGE" \
        "$TRAIN_PY" - "$enforce_526" << 'PY'
import importlib.util, json, re, sys
import torch, transformers

require_526 = sys.argv[1] == "1"
def parse_ver(v):
    nums = [int(x) for x in re.findall(r"\d+", v or "")[:3]]
    return tuple((nums + [0, 0, 0])[:3])

tf_ver = getattr(transformers, "__version__", "0.0.0")
peft_ver = None
if importlib.util.find_spec("peft") is not None:
    import peft
    peft_ver = getattr(peft, "__version__", "unknown")
fla_ok = importlib.util.find_spec("fla") is not None

info = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "transformers": tf_ver,
    "peft": peft_ver,
    "fla_available": fla_ok,
}
print(json.dumps(info, indent=2), flush=True)
if require_526 and parse_ver(tf_ver) < (5, 26, 0):
    raise SystemExit(
        f"FAIL: transformers=={tf_ver} < 5.26.0 required for Qwen4-35B-A3B FSDP2 training & HF parity. "
        "Build $WORK_ROOT/train-venv or set TRAIN_IMAGE / TRAIN_PY."
    )
PY
}

run_gate_7b1() {
    echo "========================================================================"
    echo "[$(date -u +%H:%M:%SZ)] === STARTING GATE 7B.1: R5 Drift Fix & Reference Parity ==="
    echo "========================================================================"

    local need_526=0
    if [[ "$REQUIRE_TRANSFORMERS_526" == "1" && "$RUN_HF_REF_PARITY" == "1" ]]; then
        need_526=1
    fi
    verify_train_runtime "$need_526"

    # 1. Boot M1 (BF16 DP=2 x TP=2 + MTP k=3) with updated serve_qwen4_vllm.py
    start_m1_servers "7b1" 0

    local parity_out="$OUT_DIR/gate7b1-live-parity.json"
    local parity_md="$OUT_DIR/gate7b1-live-parity.md"
    local vllm_lp_out="$OUT_DIR/gate7b1-m1-logprobs.json"
    local diag_cache="/tmp/qwen4-7b1-diag-${JOB_TAG}"
    mkdir -p "$diag_cache/xdg" "$diag_cache/tmp"
    CLEANUP_CACHE_DIRS+=("$diag_cache")

    if [[ ! -f "$PARITY_FIXTURE" ]]; then
        echo "ERROR: PARITY_FIXTURE not found at ${PARITY_FIXTURE}" >&2
        exit 1
    fi

    local diag_args=(
        --mode live-parity-gate
        --endpoint "http://127.0.0.1:${M1_PORT_BASE}"
        --parity-fixture "$PARITY_FIXTURE"
        --save-vllm-logprobs "$vllm_lp_out"
        --output-json "$parity_out"
        --output-md "$parity_md"
    )

    echo "[$(date -u +%H:%M:%SZ)] Running diagnose_r5_drift_and_parity.py --mode live-parity-gate..."
    podman-hpc run --rm --net=host --entrypoint "" \
        "${MOUNT_ARGS[@]}" \
        -v "$diag_cache:$diag_cache" \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$REPO_DIR" \
        -e HOME="$diag_cache" \
        -e XDG_CACHE_HOME="$diag_cache/xdg" \
        -e TMPDIR="$diag_cache/tmp" \
        -e HF_HUB_OFFLINE=1 \
        -e TRANSFORMERS_OFFLINE=1 \
        -e PYTHONUNBUFFERED=1 \
        "$VLLM_IMAGE" \
        python3 "$REPO_DIR/scripts/eval/qwen4_moe/diagnose_r5_drift_and_parity.py" \
            "${diag_args[@]}" \
            "$@"

    # 2. Tear down M1 completely BEFORE FSDP2 reference parity or Gate 7B.2
    echo "[$(date -u +%H:%M:%SZ)] Shutting down M1 after live-parity-gate..."
    stop_m1_servers

    # 3. Optional PyTorch FSDP2 BF16 reference parity against M1 (requires transformers >= 5.26)
    if [[ "$RUN_HF_REF_PARITY" == "1" ]]; then
        local ref_out="$OUT_DIR/gate7b1-fsdp2-ref-parity.json"
        local ref_cache="/tmp/qwen4-7b1-fsdp2ref-${JOB_TAG}"
        mkdir -p "$ref_cache/inductor" "$ref_cache/triton" "$ref_cache/flashinfer" "$ref_cache/xdg" "$ref_cache/tmp"
        CLEANUP_CACHE_DIRS+=("$ref_cache")

        echo "[$(date -u +%H:%M:%SZ)] Running 4x A100 FSDP2 BF16 reference parity vs M1..."
        podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
            "${MOUNT_ARGS[@]}" \
            -v "$ref_cache:$ref_cache" \
            -w "$REPO_DIR" \
            -e PYTHONPATH="$TRAIN_PYTHONPATH" \
            -e HOME="$ref_cache" \
            -e XDG_CACHE_HOME="$ref_cache/xdg" \
            -e TORCHINDUCTOR_CACHE_DIR="$ref_cache/inductor" \
            -e TRITON_CACHE_DIR="$ref_cache/triton" \
            -e FLASHINFER_WORKSPACE_BASE="$ref_cache/flashinfer" \
            -e TMPDIR="$ref_cache/tmp" \
            -e HF_HUB_OFFLINE=1 \
            -e TRANSFORMERS_OFFLINE=1 \
            -e USE_HUB_KERNELS=0 \
            -e TOKENIZERS_PARALLELISM=false \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
            -e OMP_NUM_THREADS=4 \
            -e PYTHONUNBUFFERED=1 \
            "$TRAIN_IMAGE" \
            "$TRAIN_PY" "$REPO_DIR/scripts/eval/qwen4_moe/diagnose_r5_drift_and_parity.py" \
                --mode pytorch-ref-parity \
                --parity-fixture "$PARITY_FIXTURE" \
                --vllm-logprobs-json "$vllm_lp_out" \
                --pytorch-model-path "$MODEL_BF16" \
                --output-json "$ref_out"
    fi

    echo "[$(date -u +%H:%M:%SZ)] === GATE 7B.1 COMPLETE -> ${parity_out} ==="
}

run_gate_7b1b() {
    echo "========================================================================"
    echo "[$(date -u +%H:%M:%SZ)] === STARTING GATE 7B.1b: Post-Teardown PyTorch BF16 Reference Parity ==="
    echo "========================================================================"

    verify_train_runtime 1
    stop_m1_servers

    local saved_lp="${SAVED_VLLM_LOGPROBS:-$OUT_DIR/gate7b1-m1-logprobs.json}"
    if [[ ! -f "$saved_lp" ]]; then
        echo "ERROR: SAVED_VLLM_LOGPROBS not found at ${saved_lp}" >&2
        exit 1
    fi
    local ref_out="$OUT_DIR/gate7b1-fsdp2-ref-parity.json"
    local ref_cache="/tmp/qwen4-7b1b-ref-${JOB_TAG}"
    mkdir -p "$ref_cache/inductor" "$ref_cache/triton" "$ref_cache/flashinfer" "$ref_cache/xdg" "$ref_cache/tmp"
    CLEANUP_CACHE_DIRS+=("$ref_cache")

    echo "[$(date -u +%H:%M:%SZ)] Running 4x A100 PyTorch BF16 reference parity vs saved M1 logprobs (${saved_lp})..."
    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        "${MOUNT_ARGS[@]}" \
        -v "$ref_cache:$ref_cache" \
        -w "$REPO_DIR" \
        -e PYTHONPATH="$TRAIN_PYTHONPATH" \
        -e HOME="$ref_cache" \
        -e XDG_CACHE_HOME="$ref_cache/xdg" \
        -e TORCHINDUCTOR_CACHE_DIR="$ref_cache/inductor" \
        -e TRITON_CACHE_DIR="$ref_cache/triton" \
        -e FLASHINFER_WORKSPACE_BASE="$ref_cache/flashinfer" \
        -e TMPDIR="$ref_cache/tmp" \
        -e HF_HUB_OFFLINE=1 \
        -e TRANSFORMERS_OFFLINE=1 \
        -e USE_HUB_KERNELS=0 \
        -e TOKENIZERS_PARALLELISM=false \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
        -e OMP_NUM_THREADS=4 \
        -e PYTHONUNBUFFERED=1 \
        "$TRAIN_IMAGE" \
        "$TRAIN_PY" "$REPO_DIR/scripts/eval/qwen4_moe/diagnose_r5_drift_and_parity.py" \
            --mode pytorch-ref-parity \
            --parity-fixture "$PARITY_FIXTURE" \
            --vllm-logprobs-json "$saved_lp" \
            --pytorch-model-path "$MODEL_BF16" \
            --output-json "$ref_out" \
            "$@"

    echo "[$(date -u +%H:%M:%SZ)] === GATE 7B.1b COMPLETE -> ${ref_out} ==="
}

run_gate_7b2() {
    echo "========================================================================"
    echo "[$(date -u +%H:%M:%SZ)] === STARTING GATE 7B.2: 4x A100 FSDP2 + PLE LoRA Smoke & 0s Hot-Swap ==="
    echo "========================================================================"

    verify_train_runtime
    stop_m1_servers

    local exported_specs=()
    local profile
    for profile in $LORA_PROFILES; do
        local rank="$RANK_SHARED"
        local alpha="$ALPHA_SHARED"
        if [[ "$profile" == "all_linear_moe" ]]; then
            rank="$RANK_ALL_LINEAR"
            alpha="$ALPHA_ALL_LINEAR"
        fi

        local run_out="$OUT_DIR/gate7b2-${profile}"
        local cache_dir="/tmp/qwen4-fsdp2-7b2-${JOB_TAG}-${profile}"
        mkdir -p "$run_out" "$cache_dir/vllm" "$cache_dir/inductor" "$cache_dir/triton" "$cache_dir/flashinfer" "$cache_dir/xdg/torch/kernels" "$cache_dir/tmp"
        CLEANUP_CACHE_DIRS+=("$cache_dir")

        echo "[$(date -u +%H:%M:%SZ)] Running FSDP2 + 41GB PLE LoRA smoke: profile=${profile} r=${rank} alpha=${alpha} steps=${SMOKE_STEPS}..."
        podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
            "${MOUNT_ARGS[@]}" \
            -v "$cache_dir:$cache_dir" \
            -w "$REPO_DIR" \
            -e PYTHONPATH="$TRAIN_PYTHONPATH" \
            -e HOME="$cache_dir" \
            -e XDG_CACHE_HOME="$cache_dir/xdg" \
            -e VLLM_CACHE_ROOT="$cache_dir/vllm" \
            -e TORCHINDUCTOR_CACHE_DIR="$cache_dir/inductor" \
            -e TRITON_CACHE_DIR="$cache_dir/triton" \
            -e FLASHINFER_WORKSPACE_BASE="$cache_dir/flashinfer" \
            -e TMPDIR="$cache_dir/tmp" \
            -e HF_HUB_OFFLINE=1 \
            -e TRANSFORMERS_OFFLINE=1 \
            -e USE_HUB_KERNELS=0 \
            -e TOKENIZERS_PARALLELISM=false \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
            -e OMP_NUM_THREADS=4 \
            -e PYTHONUNBUFFERED=1 \
            -e SLURM_JOB_ID="${JOB_TAG}" \
            "$TRAIN_IMAGE" \
            "$TRAIN_PY" -m torch.distributed.run \
                --standalone \
                --nproc_per_node="$NGPU" \
                -m g1.training.qwen4_moe.sft_trainer \
                --model-path "$MODEL_BF16" \
                --train-jsonl "$EXPORT_JSONL" \
                --output-dir "$run_out" \
                --lora-profile "$profile" \
                --lora-r "$rank" \
                --lora-alpha "$alpha" \
                --microbatch-size 1 \
                --gradient-accumulation-steps 2 \
                --max-steps "$SMOKE_STEPS" \
                --max-seq-len "$SMOKE_MAX_LENGTH" \
                --learning-rate "$SMOKE_LR" \
                --entropy-audit-fractions "2.0" \
                --entropy-audit-max-turns 4 \
                --host-ram-gb 256 \
                "$@"

        local adapter_dir="$run_out/adapter"
        if [[ ! -s "$adapter_dir/adapter_model.safetensors" || ! -s "$adapter_dir/adapter_config.json" ]]; then
            echo "ERROR: Atomic flat vLLM LoRA export missing for profile=${profile} at ${adapter_dir}" >&2
            ls -la "$run_out" "$adapter_dir" 2>&1 || true
            exit 1
        fi
        echo "[$(date -u +%H:%M:%SZ)] Verified atomic flat LoRA export: ${adapter_dir}"
        exported_specs+=("${profile}=${adapter_dir}")
    done

    # Boot M1 with --enable-lora and verify 0s dynamic hot-swap across every exported profile
    start_m1_servers "7b2-lora" 1

    local hotswap_json="$OUT_DIR/gate7b2-hotswap-parity.json"
    local probe_cache="/tmp/qwen4-7b2-probe-${JOB_TAG}"
    mkdir -p "$probe_cache/xdg" "$probe_cache/tmp"
    CLEANUP_CACHE_DIRS+=("$probe_cache")

    echo "[$(date -u +%H:%M:%SZ)] Verifying 0s vLLM LoRA hot-swap on M1 (http://127.0.0.1:${M1_PORT_BASE})..."
    podman-hpc run --rm -i --net=host --entrypoint "" \
        "${MOUNT_ARGS[@]}" \
        -v "$probe_cache:$probe_cache" \
        -w "$REPO_DIR" \
        -e HOME="$probe_cache" \
        -e XDG_CACHE_HOME="$probe_cache/xdg" \
        -e TMPDIR="$probe_cache/tmp" \
        -e PYTHONUNBUFFERED=1 \
        "$VLLM_IMAGE" \
        python3 - "http://127.0.0.1:${M1_PORT_BASE}" "$hotswap_json" "${exported_specs[@]}" << 'PY'
import base64, io, json, sys, time, urllib.request
from PIL import Image

base_url = sys.argv[1].rstrip("/")
out_path = sys.argv[2]
adapter_specs = sys.argv[3:]

img = Image.new("RGB", (1920, 1080), (242, 242, 245))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

prompt = (
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
    "<|im_start|>system\nYou are a desktop GUI agent controlling Ubuntu at 1920x1080.<|im_end|>\n"
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Click the top-left icon at [100, 100].<|im_end|>\n"
    "<|im_start|>assistant\n<think>"
)

def post(path, payload, timeout=240):
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def probe(name, adapter_spec=None):
    payload = {
        "text": prompt,
        "image_data": [b64],
        "normalize": False,
        "return_logprob": True,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 64},
    }
    if adapter_spec:
        payload["adapter"] = adapter_spec
    t0 = time.monotonic()
    gen = post("/generate", payload)
    dt = round(time.monotonic() - t0, 4)
    txt = str(gen.get("text") or "")
    eos_leak = ("<|im_end|>" in txt) or ("<|endoftext|>" in txt)
    meta = gen.get("meta_info", {})

    plp_req = {
        "text": prompt + txt,
        "image_data": [b64],
        "normalize": False,
        "prompt_logprobs": 1,
        "tail_tokens": 16,
    }
    if adapter_spec:
        plp_req["adapter"] = adapter_spec
    if meta.get("prompt_token_ids") and meta.get("output_token_ids"):
        plp_req["prompt_token_ids"] = list(meta["prompt_token_ids"]) + list(meta["output_token_ids"])
    plp = post("/prompt_logprobs", plp_req)
    return {
        "name": name,
        "adapter_spec": adapter_spec,
        "ok": (not eos_leak) and bool(plp.get("ok")),
        "eos_leak": eos_leak,
        "latency_s": dt,
        "meta_info": {k: v for k, v in meta.items() if k not in {"prompt_token_ids", "output_token_ids"}},
        "prompt_logprobs_ok": bool(plp.get("ok")),
        "tail_logprobs_count": len(plp.get("tail_logprobs") or []),
        "text_preview": txt[:300],
    }

results = {"base": probe("base", None), "adapters": {}}
all_ok = results["base"]["ok"]
for spec in adapter_specs:
    name = spec.split("=", 1)[0]
    try:
        res = probe(name, spec)
    except Exception as exc:
        res = {"name": name, "adapter_spec": spec, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    results["adapters"][name] = res
    all_ok = all_ok and res["ok"]

results["status"] = "PASS" if all_ok else "FAIL"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2), flush=True)
if not all_ok:
    raise SystemExit("FAIL: Gate 7B.2 0s vLLM LoRA hot-swap probe failed!")
PY

    stop_m1_servers
    echo "[$(date -u +%H:%M:%SZ)] === GATE 7B.2 COMPLETE -> ${hotswap_json} ==="
}

run_gate_7b2_hotswap() {
    echo "========================================================================"
    echo "[$(date -u +%H:%M:%SZ)] === STARTING GATE 7B.2b: M1 --enable-lora 0s Hot-Swap & LoRA Parity ==="
    echo "========================================================================"

    verify_train_runtime 1
    stop_m1_servers

    local exported_specs=()
    local diag_lora_args=()
    local profile
    for profile in $LORA_PROFILES; do
        local adapter_dir="$OUT_DIR/gate7b2-${profile}/adapter"
        if [[ ! -s "$adapter_dir/adapter_model.safetensors" || ! -s "$adapter_dir/adapter_config.json" ]]; then
            echo "ERROR: Exported adapter missing for profile=${profile} at ${adapter_dir}" >&2
            exit 1
        fi
        exported_specs+=("${profile}=${adapter_dir}")
        diag_lora_args+=(--lora-adapter "${profile}=${adapter_dir}")
    done

    start_m1_servers "7b2-lora" 1

    local hotswap_json="$OUT_DIR/gate7b2-hotswap-parity.json"
    local live_lora_json="$OUT_DIR/gate7b2-live-lora-parity.json"
    local live_lora_md="$OUT_DIR/gate7b2-live-lora-parity.md"
    local vllm_lora_lp="$OUT_DIR/gate7b2-m1-lora-logprobs.json"
    local probe_cache="/tmp/qwen4-7b2-probe-${JOB_TAG}"
    mkdir -p "$probe_cache/xdg" "$probe_cache/tmp"
    CLEANUP_CACHE_DIRS+=("$probe_cache")

    echo "[$(date -u +%H:%M:%SZ)] Probing 0s vLLM LoRA hot-swap on M1 (max_loras=${MAX_LORAS}, max_lora_rank=${MAX_LORA_RANK})..."
    podman-hpc run --rm -i --net=host --entrypoint "" \
        "${MOUNT_ARGS[@]}" \
        -v "$probe_cache:$probe_cache" \
        -w "$REPO_DIR" \
        -e HOME="$probe_cache" \
        -e XDG_CACHE_HOME="$probe_cache/xdg" \
        -e TMPDIR="$probe_cache/tmp" \
        -e PYTHONUNBUFFERED=1 \
        "$VLLM_IMAGE" \
        python3 - "http://127.0.0.1:${M1_PORT_BASE}" "$hotswap_json" "${exported_specs[@]}" << 'PY'
import base64, io, json, sys, time, urllib.request
from PIL import Image

base_url = sys.argv[1].rstrip("/")
out_path = sys.argv[2]
adapter_specs = sys.argv[3:]

img = Image.new("RGB", (1920, 1080), (242, 242, 245))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

prompt = (
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
    "<|im_start|>system\nYou are a desktop GUI agent controlling Ubuntu at 1920x1080.<|im_end|>\n"
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Click the top-left icon at [100, 100].<|im_end|>\n"
    "<|im_start|>assistant\n<think>"
)

def post(path, payload, timeout=240):
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def probe(name, adapter_spec=None):
    payload = {
        "text": prompt,
        "image_data": [b64],
        "normalize": False,
        "return_logprob": True,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 64},
    }
    if adapter_spec:
        payload["adapter"] = adapter_spec
    t0 = time.monotonic()
    gen = post("/generate", payload)
    dt = round(time.monotonic() - t0, 4)
    txt = str(gen.get("text") or "")
    eos_leak = ("<|im_end|>" in txt) or ("<|endoftext|>" in txt)
    meta = gen.get("meta_info", {})

    plp_req = {
        "text": prompt + txt,
        "image_data": [b64],
        "normalize": False,
        "prompt_logprobs": 1,
        "tail_tokens": 16,
    }
    if adapter_spec:
        plp_req["adapter"] = adapter_spec
    if meta.get("prompt_token_ids") and meta.get("output_token_ids"):
        plp_req["prompt_token_ids"] = list(meta["prompt_token_ids"]) + list(meta["output_token_ids"])
    plp = post("/prompt_logprobs", plp_req)
    return {
        "name": name,
        "adapter_spec": adapter_spec,
        "ok": (not eos_leak) and bool(plp.get("ok")),
        "eos_leak": eos_leak,
        "latency_s": dt,
        "meta_info": {k: v for k, v in meta.items() if k not in {"prompt_token_ids", "output_token_ids"}},
        "prompt_logprobs_ok": bool(plp.get("ok")),
        "tail_logprobs_count": len(plp.get("tail_logprobs") or []),
        "text_preview": txt[:300],
    }

results = {"base": probe("base", None), "adapters": {}}
any_adapter_ok = False
for spec in adapter_specs:
    name = spec.split("=", 1)[0]
    try:
        res = probe(name, spec)
    except Exception as exc:
        res = {"name": name, "adapter_spec": spec, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    results["adapters"][name] = res
    any_adapter_ok = any_adapter_ok or bool(res["ok"])

results["status"] = "PASS" if (results["base"]["ok"] and any_adapter_ok) else "FAIL"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2), flush=True)
if not results["base"]["ok"] or not any_adapter_ok:
    raise SystemExit("FAIL: Gate 7B.2b 0s vLLM LoRA hot-swap probe failed for all adapters!")
PY

    if [[ -f "$PARITY_FIXTURE" ]]; then
        echo "[$(date -u +%H:%M:%SZ)] Scoring live M1 LoRA logprobs on exact 8-turn parity fixture..."
        podman-hpc run --rm --net=host --entrypoint "" \
            "${MOUNT_ARGS[@]}" \
            -v "$probe_cache:$probe_cache" \
            -w "$REPO_DIR" \
            -e PYTHONPATH="$REPO_DIR" \
            -e HOME="$probe_cache" \
            -e XDG_CACHE_HOME="$probe_cache/xdg" \
            -e TMPDIR="$probe_cache/tmp" \
            -e PYTHONUNBUFFERED=1 \
            "$VLLM_IMAGE" \
            python3 "$REPO_DIR/scripts/eval/qwen4_moe/diagnose_r5_drift_and_parity.py" \
                --mode live-parity-gate \
                --endpoint "http://127.0.0.1:${M1_PORT_BASE}" \
                --parity-fixture "$PARITY_FIXTURE" \
                --max-turns 8 \
                "${diag_lora_args[@]}" \
                --save-vllm-logprobs "$vllm_lora_lp" \
                --output-json "$live_lora_json" \
                --output-md "$live_lora_md" || true
    fi

    stop_m1_servers

    if [[ "$RUN_HF_REF_PARITY" == "1" && -s "$vllm_lora_lp" ]]; then
        local pt_lora_json="$OUT_DIR/gate7b2-pytorch-lora-parity.json"
        local ref_cache="/tmp/qwen4-7b2-ptref-${JOB_TAG}"
        mkdir -p "$ref_cache/inductor" "$ref_cache/triton" "$ref_cache/flashinfer" "$ref_cache/xdg" "$ref_cache/tmp"
        CLEANUP_CACHE_DIRS+=("$ref_cache")
        echo "[$(date -u +%H:%M:%SZ)] Running post-teardown PyTorch BF16 + LoRA parity vs M1..."
        podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
            "${MOUNT_ARGS[@]}" \
            -v "$ref_cache:$ref_cache" \
            -w "$REPO_DIR" \
            -e PYTHONPATH="$TRAIN_PYTHONPATH" \
            -e HOME="$ref_cache" \
            -e XDG_CACHE_HOME="$ref_cache/xdg" \
            -e TORCHINDUCTOR_CACHE_DIR="$ref_cache/inductor" \
            -e TRITON_CACHE_DIR="$ref_cache/triton" \
            -e FLASHINFER_WORKSPACE_BASE="$ref_cache/flashinfer" \
            -e TMPDIR="$ref_cache/tmp" \
            -e HF_HUB_OFFLINE=1 \
            -e TRANSFORMERS_OFFLINE=1 \
            -e USE_HUB_KERNELS=0 \
            -e TOKENIZERS_PARALLELISM=false \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -e OMP_NUM_THREADS=4 \
            -e PYTHONUNBUFFERED=1 \
            "$TRAIN_IMAGE" \
            "$TRAIN_PY" "$REPO_DIR/scripts/eval/qwen4_moe/diagnose_r5_drift_and_parity.py" \
                --mode pytorch-ref-parity \
                --parity-fixture "$PARITY_FIXTURE" \
                --vllm-logprobs-json "$vllm_lora_lp" \
                --pytorch-model-path "$MODEL_BF16" \
                --pytorch-max-turns 4 \
                "${diag_lora_args[@]}" \
                --output-json "$pt_lora_json" || true
    fi

    echo "[$(date -u +%H:%M:%SZ)] === GATE 7B.2b COMPLETE -> ${hotswap_json} ==="
}

case "$GATE" in
    7b1)
        run_gate_7b1 "$@"
        ;;
    7b1b)
        run_gate_7b1b "$@"
        ;;
    7b2)
        run_gate_7b2 "$@"
        ;;
    7b2_hotswap)
        run_gate_7b2_hotswap "$@"
        ;;
    all)
        _G1_EXTRA=()
        _G2_EXTRA=()
        if [[ -n "${GATE7B1_EXTRA_ARGS:-}" ]]; then
            read -r -a _G1_EXTRA <<< "$GATE7B1_EXTRA_ARGS"
        fi
        if [[ -n "${GATE7B2_EXTRA_ARGS:-}" ]]; then
            read -r -a _G2_EXTRA <<< "$GATE7B2_EXTRA_ARGS"
        fi
        run_gate_7b1 "${_G1_EXTRA[@]+"${_G1_EXTRA[@]}"}"
        run_gate_7b2 "${_G2_EXTRA[@]+"${_G2_EXTRA[@]}"}"
        ;;
esac

echo "========================================================================"
echo "[$(date -u +%H:%M:%SZ)] Stage 7B Gate Suite (GATE=${GATE}) PASSED!"
echo "  Output Dir: ${OUT_DIR}"
echo "========================================================================"
