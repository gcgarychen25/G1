#!/usr/bin/env bash
#SBATCH --job-name=g1-s2-soup4
#SBATCH --account=YOUR_NERSC_GPU_ACCOUNT
#SBATCH --qos=interactive
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/slurm-multiapp-soup-%j.log
set -euo pipefail

REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
DATA_ROOT="${DATA_ROOT:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2-data}"
EP2="${EP2:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter}"
RUN_DIR="${RUN_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/runs/stage2-multiapp-1280-2ep-r64-lr2e5}"
BASE_JSON="${BASE_JSON:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/lr-probe/ep2-baseline.json}"
OUT_DIR="${OUT_DIR:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/multiapp-soup}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"

mkdir -p "$OUT_DIR"
echo "[$(date -u +%H:%M:%SZ)] Node=$(hostname) Job=$SLURM_JOB_ID Launching single-container 4-GPU WiSE-FT sweep..."

podman-hpc run --rm --gpu --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e MODEL="$MODEL" \
    -e DATA_ROOT="$DATA_ROOT" \
    -e EP2="$EP2" \
    -e RUN_DIR="$RUN_DIR" \
    -e BASE_JSON="$BASE_JSON" \
    -e OUT_DIR="$OUT_DIR" \
    -e TRAIN_PY="$TRAIN_PY" \
    "$IMAGE" \
    bash -c '
set -euo pipefail
run_one() {
    local gpu="$1"
    local name="$2"
    local ckpt="$3"
    local alpha="$4"
    local out_json="$OUT_DIR/res-${name}-a${alpha}.json"
    if [ -f "$out_json" ]; then
        echo "[$(date -u +%H:%M:%SZ)] GPU=$gpu SKIP (already computed): $out_json"
        return 0
    fi
    echo "[$(date -u +%H:%M:%SZ)] GPU=$gpu starting ${name} alpha=${alpha} -> ${out_json}"
    CUDA_VISIBLE_DEVICES="$gpu" "$TRAIN_PY" scripts/nersc/stage2_soup_and_router.py soup \
        --model-path "$MODEL" \
        --ep2-adapter "$EP2" \
        --data-root "$DATA_ROOT" \
        --output-dir "$OUT_DIR" \
        --alphas "$alpha" \
        --candidates "${name}=${ckpt}" \
        --skip-baseline \
        --baseline-json "$BASE_JSON" \
        --output-json "$out_json" \
        > "$OUT_DIR/gpu${gpu}.log" 2>&1
}

run_one 0 "multiapp_ep1" "$RUN_DIR/checkpoints/checkpoint-40" "1.0" &
P0=$!
run_one 1 "multiapp_ep2" "$RUN_DIR/adapter" "0.5" &
P1=$!
run_one 2 "multiapp_ep2" "$RUN_DIR/adapter" "0.75" &
P2=$!
run_one 3 "multiapp_ep2" "$RUN_DIR/adapter" "1.0" &
P3=$!

wait "$P0" "$P1" "$P2" "$P3"

"$TRAIN_PY" - <<PY
import glob, json, pathlib
base = json.loads(pathlib.Path("$BASE_JSON").read_text())
merged = []
for f in sorted(glob.glob("$OUT_DIR/res-*.json")):
    d = json.loads(pathlib.Path(f).read_text())
    merged.extend(d["results"])
summary = {"schema_version": 1, "ep2_baseline": base, "results": merged}
out = pathlib.Path("$OUT_DIR/multiapp-soup-summary.json")
out.write_text(json.dumps(summary, indent=2) + "\n")
print("=== 4-GPU PARALLEL WiSE-FT SOUP SUMMARY ===")
print(json.dumps(summary, indent=2))
PY
'
echo "[$(date -u +%H:%M:%SZ)] 4-GPU WiSE-FT soup sweep DONE."
