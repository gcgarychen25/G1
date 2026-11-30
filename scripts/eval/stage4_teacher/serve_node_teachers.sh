#!/usr/bin/env bash
# Perlmutter 4x A100-80GB compute-node server for Stage 4 Calc Teacher Bake-Off.
# Runs two teacher phases sequentially inside ONE 4x A100-80GB allocation:
#   Phase 1: Qwen/Qwen3.8-27B           (DP=4, 4 independent 1x A100-80GB vLLM 0.34.0 replicas -> dp_router)
#   Phase 2: Qwen/Qwen3.8-Flash-Next-FP8 (TP=4 + EP=4 + Marlin + CPU Engram offload, single vLLM 0.34.0 server)
# Both phases run built-in multimodal XML + prompt_logprobs OPD smoke checks before signaling ready-<arm>.
set -euo pipefail

WORK="${1:?work dir}"
cd "$WORK"

PORT=18186
BASE_PORT=18190
VLLM_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/env-034/bin/python"
MODEL_27B="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/Qwen3.8-27B"
MODEL_FN="/pscratch/sd/u/YOUR_NERSC_USER/sysml_parallel_tvcache/hf-cache/hub/models--Qwen--Qwen3.8-Flash-Next-FP8/snapshots/236dfdf285828023ca3bcd3f37366c58a3469b13"
PROC_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_READY_TIMEOUT_S=720
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

IFS= read -r TOKEN < endpoint-token

mapfile -t GPU_INDICES < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NGPU="${#GPU_INDICES[@]}"
echo "[$(date -u +%H:%M:%SZ)] Stage4 Teacher Bake-Off Node=$(hostname -s) Job=${SLURM_JOB_ID} NGPU=${NGPU}"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv | tee "gpu-device-${SLURM_JOB_ID}.csv"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
    --format=csv,nounits -l 5 > "gpu-telemetry-${SLURM_JOB_ID}.csv" &
SMI_PID=$!

PIDS=()
stop_phase_procs() {
    for p in "${PIDS[@]:-}"; do
        pkill -TERM -P "$p" 2>/dev/null || true
        kill -TERM "$p" 2>/dev/null || true
    done
    sleep 3
    for p in "${PIDS[@]:-}"; do
        pkill -KILL -P "$p" 2>/dev/null || true
        kill -KILL "$p" 2>/dev/null || true
    done
    pkill -KILL -f "VLLM::EngineCore|VLLM::Worker_|serve_teacher_vllm.py|dp_router.py" 2>/dev/null || true
    wait "${PIDS[@]:-}" 2>/dev/null || true
    PIDS=()
}

cleanup() {
    stop_phase_procs
    kill "$SMI_PID" 2>/dev/null || true
    wait "$SMI_PID" 2>/dev/null || true
    rm -f ready-*
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

printf '%s %s %s %s\n' "$(hostname -s)" "$PORT" "$SLURM_JOB_ID" "$NGPU" > "node-${SLURM_JOB_ID}"

run_smoke_and_opd_probe() {
    local arm="$1"
    local enable_think="$2"
    local plp_url="$3"
    "$VLLM_PY" - "$PORT" "$TOKEN" "$PROC_DIR" "$arm" "$enable_think" "$plp_url" "$WORK/smoke-${arm}.json" << 'PY'
import base64, io, json, re, sys, time, urllib.request
from PIL import Image
from transformers import AutoProcessor

port, token, proc_dir, arm, enable_think_s, plp_url, out_path = sys.argv[1:]
enable_think = enable_think_s.lower() == "true"
proc = AutoProcessor.from_pretrained(proc_dir, local_files_only=True)

img = Image.new("RGB", (1920, 1080), (240, 240, 240))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

sys_msg = (
    "You are a desktop GUI agent controlling Ubuntu LibreOffice Calc at 1920x1080. "
    "Emit a single tool call inside <tool_call><function=computer_use>"
    "<parameter=action>left_click</parameter><parameter=coordinate>[100, 100]</parameter>"
    "</function></tool_call>."
)
msgs = [
    {"role": "system", "content": [{"type": "text", "text": sys_msg}]},
    {"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": "Click cell A1 at coordinate [100, 100] to start."},
    ]},
]
prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_think)

def post(url, payload, timeout=180):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

t0 = time.monotonic()
gen = post(f"http://127.0.0.1:{port}/generate", {
    "text": prompt,
    "image_data": [b64],
    "sampling_params": {"temperature": 0.0, "max_new_tokens": 256},
})
gen_dt = round(time.monotonic() - t0, 3)
txt = gen.get("text", "")
has_tool_call = ("<tool_call>" in txt and "</tool_call>" in txt)
has_think_close = ("</think>" in txt) if enable_think else True

# White-box OPD prompt_logprobs prefill probe directly against a backend URL
opd_probe = {}
try:
    opd_probe = post(f"{plp_url}/prompt_logprobs", {
        "text": prompt + txt,
        "image_data": [b64],
        "prompt_logprobs": 20,
    }, timeout=180)
except Exception as exc:
    opd_probe = {"ok": False, "error": str(exc)}

res = {
    "arm": arm,
    "enable_thinking": enable_think,
    "gen_latency_s": gen_dt,
    "meta_info": gen.get("meta_info", {}),
    "has_tool_call": has_tool_call,
    "has_think_close": has_think_close,
    "text_preview": txt[:400],
    "opd_prompt_logprobs_probe": opd_probe,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
PY
}

wait_for_done() {
    local arm="$1"
    echo "[$(date -u +%H:%M:%SZ)] Waiting for $WORK/done-${arm}..."
    while [[ ! -f "$WORK/done-${arm}" ]]; do
        for p in "${PIDS[@]}"; do
            if ! kill -0 "$p" 2>/dev/null; then
                echo "[$(date -u +%H:%M:%SZ)] ERROR: Process $p died during arm=${arm}!" >&2
                exit 1
            fi
        done
        sleep 2
    done
    echo "[$(date -u +%H:%M:%SZ)] Received done-${arm}."
}

# =====================================================================
# PHASE 1: Qwen3.8-27B (auto DP=4 x TP=1 on 80GB, or DP=2 x TP=2 on 40GB)
# =====================================================================
if [[ ! -f "$WORK/skip-qwen38_27b" ]]; then
    GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR==1{m=$1} END{print m}')
    if (( GPU_MEM_MIB >= 70000 )); then
        TP_27B=1
        GPU_GROUPS=("0" "1" "2" "3")
    else
        TP_27B=2
        GPU_GROUPS=("0,1" "2,3")
    fi
    echo "[$(date -u +%H:%M:%SZ)] === PHASE 1: Starting Qwen3.8-27B (mem=${GPU_MEM_MIB}MiB -> DP=${#GPU_GROUPS[@]} x TP=${TP_27B}, BF16) ==="
    BACKENDS=()
    for i in "${!GPU_GROUPS[@]}"; do
        gset="${GPU_GROUPS[$i]}"
        rport=$((BASE_PORT + i))
        BACKENDS+=("http://127.0.0.1:${rport}")
        rcache="/tmp/vllm-s4-27b-${USER}-rep${i}"
        mkdir -p "$rcache/vllm" "$rcache/inductor" "$rcache/triton" "$rcache/flashinfer" "$rcache/xdg"
        EXTRA_27B=()
        if (( TP_27B > 1 )); then
            EXTRA_27B+=(--disable-custom-all-reduce)
        fi
        CUDA_VISIBLE_DEVICES="$gset" \
            HOME="$rcache" \
            XDG_CACHE_HOME="$rcache/xdg" \
            VLLM_CACHE_ROOT="$rcache/vllm" \
            TORCHINDUCTOR_CACHE_DIR="$rcache/inductor" \
            TRITON_CACHE_DIR="$rcache/triton" \
            FLASHINFER_WORKSPACE_BASE="$rcache/flashinfer" \
            TMPDIR="$rcache" \
            "$VLLM_PY" "$WORK/serve_teacher_vllm.py" \
            --model "$MODEL_27B" \
            --served-name "qwen38_27b" \
            --host 127.0.0.1 \
            --port "$rport" \
            --tp "$TP_27B" \
            --dtype bfloat16 \
            --max-model-len 32768 \
            --gpu-memory-utilization 0.90 \
            --max-num-seqs 16 \
            --limit-mm-image 1 \
            --enable-prefix-caching \
            ${EXTRA_27B[@]+"${EXTRA_27B[@]}"} \
            --token-file "$WORK/endpoint-token" \
            --capture-dir "$WORK/capture/qwen38_27b" \
            --capture-logprobs \
            > "replica-27b-${i}-${SLURM_JOB_ID}.log" 2>&1 &
        PIDS+=($!)
    done

    deadline=$((SECONDS + 480))
    for i in "${!BACKENDS[@]}"; do
        url="${BACKENDS[$i]}/health"
        until curl -fsS --max-time 3 "$url" >/dev/null 2>&1; do
            if ! kill -0 "${PIDS[$i]}" 2>/dev/null || ((SECONDS >= deadline)); then
                echo "ERROR: 27B replica $i failed to start!" >&2
                tail -n 60 "replica-27b-${i}-${SLURM_JOB_ID}.log" >&2 || true
                exit 1
            fi
            sleep 3
        done
        echo "[$(date -u +%H:%M:%SZ)] 27B replica $i healthy ($url)"
    done

    BACKENDS_CSV="$(IFS=,; echo "${BACKENDS[*]}")"
    "$VLLM_PY" "$WORK/dp_router.py" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --backends "$BACKENDS_CSV" \
        --token-file "$WORK/endpoint-token" \
        --stats-log "$WORK/router-27b-${SLURM_JOB_ID}.tsv" \
        > "router-27b-${SLURM_JOB_ID}.log" 2>&1 &
    PIDS+=($!)

    until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
        sleep 1
    done

    run_smoke_and_opd_probe "qwen38_27b" "false" "${BACKENDS[0]}"
    printf 'READY qwen38_27b %s %s\n' "$(hostname -s)" "$PORT" > "$WORK/ready-qwen38_27b"
    wait_for_done "qwen38_27b"
    rm -f "$WORK/ready-qwen38_27b"
    stop_phase_procs
    echo "[$(date -u +%H:%M:%SZ)] Phase 1 (Qwen3.8-27B) stopped cleanly. Checking GPU memory clear:"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
    sleep 4
fi

# =====================================================================
# PHASE 2: Qwen3.8-Flash-Next-FP8 (TP=4 + EP=4 + Marlin + Engram CPU offload)
# =====================================================================
if [[ ! -f "$WORK/skip-flash_next_fp8" ]]; then
    echo "[$(date -u +%H:%M:%SZ)] === PHASE 2: Starting Qwen3.8-Flash-Next-FP8 (TP=4, EP=4, Marlin) ==="
    fcache="/tmp/vllm-s4-fn-${USER}"
    mkdir -p "$fcache/vllm" "$fcache/inductor" "$fcache/flashinfer" "$fcache/xdg"
    VLLM_USE_FLASHINFER_SAMPLER=0 \
        HOME="$fcache" \
        XDG_CACHE_HOME="$fcache/xdg" \
        VLLM_CACHE_ROOT="$fcache/vllm" \
        TORCHINDUCTOR_CACHE_DIR="$fcache/inductor" \
        TRITON_CACHE_DIR="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/flash-next-smoke/triton-cache" \
        FLASHINFER_WORKSPACE_BASE="$fcache/flashinfer" \
        TMPDIR="$fcache" \
        "$VLLM_PY" "$WORK/serve_teacher_vllm.py" \
        --model "$MODEL_FN" \
        --served-name "flash_next_fp8" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --tp 4 \
        --dtype auto \
        --enable-expert-parallel \
        --moe-backend marlin \
        --engram-cpu-offload \
        --max-model-len 32768 \
        --max-num-seqs 16 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.90 \
        --disable-custom-all-reduce \
        --enforce-eager \
        --limit-mm-image 1 \
        --enable-prefix-caching \
        --token-file "$WORK/endpoint-token" \
        --capture-dir "$WORK/capture/flash_next_fp8" \
        --capture-logprobs \
        > "server-flash-next-${SLURM_JOB_ID}.log" 2>&1 &
    PIDS+=($!)

    deadline=$((SECONDS + 720))
    until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
        if ! kill -0 "${PIDS[0]}" 2>/dev/null || ((SECONDS >= deadline)); then
            echo "ERROR: Flash-Next-FP8 server failed to start!" >&2
            tail -n 80 "server-flash-next-${SLURM_JOB_ID}.log" >&2 || true
            exit 1
        fi
        sleep 4
    done
    echo "[$(date -u +%H:%M:%SZ)] Flash-Next-FP8 server healthy!"

    run_smoke_and_opd_probe "flash_next_fp8" "true" "http://127.0.0.1:${PORT}"
    printf 'READY flash_next_fp8 %s %s\n' "$(hostname -s)" "$PORT" > "$WORK/ready-flash_next_fp8"
    wait_for_done "flash_next_fp8"
    rm -f "$WORK/ready-flash_next_fp8"
    stop_phase_procs
fi

echo "[$(date -u +%H:%M:%SZ)] Stage 4 Teacher Bake-Off node script complete."
