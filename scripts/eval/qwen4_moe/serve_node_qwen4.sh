#!/usr/bin/env bash
# Perlmutter 4x A100-80GB compute-node server for Qwen4-35B-A3B Live OSWorld R1-R3.
# Runs three sequential phases inside ONE 4x A100-80GB allocation using podman-hpc +
# docker.io/vllm/vllm-openai:qwen4 (with --entrypoint "" because image ENTRYPOINT is ["vllm"]):
#   Phase 1 (r1_bf16_half_a):     BF16 TP=4 + EP=4, MTP=off  (eval64 Half A, 32 tasks)
#   Phase 2 (r2_bf16_mtp_half_b): BF16 TP=4 + EP=4, MTP=k3   (eval64 Half B, 32 tasks)
#   Phase 3 (r3_fp8_half_a):      FP8  TP=4 + EP=4, MTP=off  (paired Half A, 32 tasks)
# Captures 1s GPU telemetry + 5s host-RAM telemetry + full multimodal turns & logprobs on $PSCRATCH.
set -euo pipefail

WORK="${1:?work dir}"
cd "$WORK"

PORT=18186
IMAGE="docker.io/vllm/vllm-openai:qwen4"
MODEL_BF16="${MODEL_BF16:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B}"
MODEL_FP8="${MODEL_FP8:-/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/models/Qwen4-35B-A3B-FP8}"
FP8_MOE_BACKEND="${FP8_MOE_BACKEND:-auto}"
BF16_MOE_BACKEND="${BF16_MOE_BACKEND:-auto}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"

IFS= read -r TOKEN < endpoint-token

mapfile -t GPU_INDICES < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NGPU="${#GPU_INDICES[@]}"
echo "[$(date -u +%H:%M:%SZ)] Qwen4-Live-Eval64 Node=$(hostname -s) Job=${SLURM_JOB_ID:-local} NGPU=${NGPU}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv | tee "gpu-device-${SLURM_JOB_ID:-local}.csv"

# 1-second GPU telemetry + 5-second host RAM telemetry (verifies PLE host-RAM usage)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw \
    --format=csv,nounits -l 1 > "gpu-telemetry-${SLURM_JOB_ID:-local}.csv" &
SMI_PID=$!

(
    echo "timestamp_utc,mem_total_mib,mem_used_mib,mem_available_mib"
    while true; do
        ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        read -r tot used avail < <(free -m | awk '/^Mem:/ {print $2, $3, $7}')
        echo "${ts},${tot},${used},${avail}"
        sleep 5
    done
) > "host-ram-${SLURM_JOB_ID:-local}.csv" &
RAM_PID=$!

SERVER_PID=""
stop_phase_server() {
    if [[ -n "$SERVER_PID" ]]; then
        pkill -TERM -P "$SERVER_PID" 2>/dev/null || true
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        sleep 4
        pkill -KILL -P "$SERVER_PID" 2>/dev/null || true
        kill -KILL "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
    pkill -KILL -f "serve_qwen4_vllm.py|VLLM::EngineCore|VLLM::Worker_" 2>/dev/null || true
    # Wait for GPU VRAM to clear cleanly
    for _ in $(seq 1 30); do
        max_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'BEGIN{m=0} {if($1+0>m) m=$1+0} END{print m}')
        if (( max_mib < 500 )); then
            break
        fi
        sleep 2
    done
    echo "[$(date -u +%H:%M:%SZ)] GPU VRAM after teardown:"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}

cleanup() {
    stop_phase_server
    kill "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    wait "$SMI_PID" "$RAM_PID" 2>/dev/null || true
    rm -f ready-*
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

printf '%s %s %s %s\n' "$(hostname -s)" "$PORT" "${SLURM_JOB_ID:-local}" "$NGPU" > "node-${SLURM_JOB_ID:-local}"

run_smoke_check() {
    local arm="$1"
    local out_json="$WORK/smoke-${arm}.json"
    podman-hpc run --rm --net=host --entrypoint "" \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        "$IMAGE" \
        python3 - "$PORT" "$TOKEN" "$arm" "$out_json" << 'PY'
import base64, io, json, sys, time, urllib.request
from PIL import Image

port, token, arm, out_path = sys.argv[1:]
img = Image.new("RGB", (1920, 1080), (242, 242, 245))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

prompt = (
    "<|im_start|>system\n"
    "You are a desktop GUI agent controlling Ubuntu at 1920x1080.\n"
    "Output format:\n"
    "1) Action: one short sentence.\n"
    "2) A single <tool_call>\n<function=computer_use>\n<parameter=action>\nleft_click\n</parameter>\n"
    "<parameter=coordinate>\n[100, 100]\n</parameter>\n</function>\n</tool_call> block.<|im_end|>\n"
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Click the top-left icon at [100, 100].<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)

def post(path, payload, timeout=240):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

t0 = time.monotonic()
gen = post("/generate", {
    "text": prompt,
    "image_data": [b64],
    "sampling_params": {"temperature": 0.0, "max_new_tokens": 512},
})
dt = round(time.monotonic() - t0, 3)
txt = str(gen.get("text") or "")
has_think_close = "</think>" in txt
has_tool_call = ("<tool_call>" in txt and "</tool_call>" in txt)
has_eos_leak = ("<|im_end|>" in txt or "<|endoftext|>" in txt)

plp = {}
try:
    plp = post("/prompt_logprobs", {
        "text": prompt + txt,
        "image_data": [b64],
        "prompt_logprobs": 1,
        "tail_tokens": 8,
    }, timeout=180)
except Exception as exc:
    plp = {"ok": False, "error": str(exc)}

res = {
    "arm": arm,
    "gen_latency_s": dt,
    "meta_info": gen.get("meta_info", {}),
    "has_think_close": has_think_close,
    "has_tool_call": has_tool_call,
    "has_eos_leak": has_eos_leak,
    "text_preview": txt[:500],
    "prompt_logprobs_probe": {k: v for k, v in plp.items() if k != "tail_logprobs"},
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2), flush=True)
if has_eos_leak:
    raise SystemExit("SMOKE FAILED: EOS token leaked into decoded text")
if not has_tool_call:
    print("WARN: smoke response did not contain <tool_call>; inspect text_preview!", flush=True)
PY
}

wait_for_done() {
    local arm="$1"
    echo "[$(date -u +%H:%M:%SZ)] Waiting for $WORK/done-${arm}..."
    while [[ ! -f "$WORK/done-${arm}" ]]; do
        if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[$(date -u +%H:%M:%SZ)] ERROR: Server died during arm=${arm}!" >&2
            tail -n 80 "server-${arm}-${SLURM_JOB_ID:-local}.log" >&2 || true
            exit 1
        fi
        sleep 2
    done
    echo "[$(date -u +%H:%M:%SZ)] Received done-${arm}."
}

launch_phase() {
    local arm="$1"
    local model_dir="$2"
    local dtype="$3"
    local mtp_tokens="$4"
    local moe_backend="$5"

    if [[ -f "$WORK/skip-${arm}" ]]; then
        echo "[$(date -u +%H:%M:%SZ)] Skipping ${arm} (skip-${arm} exists)."
        return 0
    fi

    echo "[$(date -u +%H:%M:%SZ)] === STARTING ${arm} (model=$(basename "$model_dir") dtype=${dtype} tp=4 ep=true mtp=${mtp_tokens} moe=${moe_backend}) ==="
    local cache_dir="/tmp/vllm-qwen4-${USER}-${arm}"
    mkdir -p "$cache_dir/vllm" "$cache_dir/inductor" "$cache_dir/triton" "$cache_dir/flashinfer" "$cache_dir/xdg" "$cache_dir/tmp"

    local extra_args=()
    if (( mtp_tokens > 0 )); then
        extra_args+=(--mtp-tokens "$mtp_tokens")
    fi
    if [[ -n "$moe_backend" && "$moe_backend" != "auto" ]]; then
        extra_args+=(--moe-backend "$moe_backend")
    fi
    if [[ "$ENFORCE_EAGER" == "1" ]]; then
        extra_args+=(--enforce-eager)
    fi

    podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint "" \
        -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
        -v "$cache_dir:$cache_dir" \
        -w "$WORK" \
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
        "$IMAGE" \
        python3 "$WORK/serve_qwen4_vllm.py" \
            --model "$model_dir" \
            --served-name "$arm" \
            --host 0.0.0.0 \
            --port "$PORT" \
            --tp 4 \
            --dtype "$dtype" \
            --kv-cache-dtype auto \
            --enable-expert-parallel \
            --engram-cpu-offload \
            --disable-custom-all-reduce \
            --enable-prefix-caching \
            --max-model-len 32768 \
            --max-num-seqs 48 \
            --limit-mm-image 1 \
            --gpu-memory-utilization 0.90 \
            --reasoning-effort "$REASONING_EFFORT" \
            --token-file "$WORK/endpoint-token" \
            --capture-dir "$WORK/capture/${arm}" \
            --capture-logprobs \
            "${extra_args[@]+"${extra_args[@]}"}" \
        > "server-${arm}-${SLURM_JOB_ID:-local}.log" 2>&1 &
    SERVER_PID=$!

    local deadline=$((SECONDS + 900))
    until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null || (( SECONDS >= deadline )); then
            echo "[$(date -u +%H:%M:%SZ)] ERROR: ${arm} server failed to boot!" >&2
            tail -n 100 "server-${arm}-${SLURM_JOB_ID:-local}.log" >&2 || true
            exit 1
        fi
        sleep 4
    done
    echo "[$(date -u +%H:%M:%SZ)] ${arm} server healthy! Post-load GPU & Host RAM:"
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
    free -m | awk '/^Mem:/ {printf "  Host RAM used=%s MiB / %s MiB (avail=%s MiB)\n", $3, $2, $7}'

    run_smoke_check "$arm"
    printf 'READY %s %s %s\n' "$arm" "$(hostname -s)" "$PORT" > "$WORK/ready-${arm}"
    wait_for_done "$arm"
    # Save /stats snapshot before shutdown
    curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/stats" > "$WORK/stats-${arm}.json" 2>/dev/null || true
    rm -f "$WORK/ready-${arm}"
    stop_phase_server
    sleep 3
}

# Phase 1 (R1): BF16 TP=4 + EP=4, MTP=off -> eval64 Half A (32 tasks)
launch_phase "r1_bf16_half_a" "$MODEL_BF16" "bfloat16" 0 "$BF16_MOE_BACKEND"

# Phase 2 (R2): BF16 TP=4 + EP=4, MTP=k3  -> eval64 Half B (32 tasks)
launch_phase "r2_bf16_mtp_half_b" "$MODEL_BF16" "bfloat16" 3 "$BF16_MOE_BACKEND"

# Phase 3 (R3): FP8  TP=4 + EP=4, MTP=off -> paired Half A (32 tasks)
launch_phase "r3_fp8_half_a" "$MODEL_FP8" "auto" 0 "$FP8_MOE_BACKEND"

echo "[$(date -u +%H:%M:%SZ)] Qwen4 R1-R3 compute-node script complete."
