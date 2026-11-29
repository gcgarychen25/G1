#!/usr/bin/env bash
# Stage 3 Online RL 4x A100 (or 2x A100) DDP burst learner entrypoint on Perlmutter compute node.
# Runs one RLOO-N + TIS + frozen-ep2 KL wave update inside the verified sglang+train-venv container.
set -euo pipefail

REPO="${REPO:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage0-20261127/G1}"
MODEL="${MODEL:-/pscratch/sd/u/YOUR_NERSC_USER/g1-scalecua211/Qwen3.5-4B}"
REF_ADAPTER="${REF_ADAPTER:-/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter}"
IMAGE="docker.io/lmsysorg/sglang:v0.5.9-cu129-amd64"
TRAIN_PY="/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/train-venv/bin/python"

INIT_ADAPTER="${1:?init_adapter_dir}"
JOINED_JSONL="${2:?joined_episodes_jsonl}"
IMAGES_DIR="${3:?images_dir}"
OUT_ADAPTER_DIR="${4:?output_adapter_dir}"
OUT_SUMMARY="${5:?output_summary_json}"
LR="${6:-1e-5}"
PPO_EPOCHS="${7:-2}"
BETA_KL="${8:-0.015}"
EPS_HIGH="${9:-0.28}"
TIS_CAP="${10:-2.0}"
ADV_MODE="${11:-rloo}"
TERM_DONE_W="${12:-1.0}"

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
mkdir -p "$(dirname "$OUT_ADAPTER_DIR")" "$(dirname "$OUT_SUMMARY")"
TELEM="$(dirname "$OUT_SUMMARY")/learner-gpu-${SLURM_JOB_ID:-local}.csv"

echo "[$(date -u +%H:%M:%SZ)] Stage3 RL Learner Burst: Node=$(hostname -s) Job=${SLURM_JOB_ID:-local} NGPU=${NGPU}"
echo "  init=$INIT_ADAPTER -> out=$OUT_ADAPTER_DIR"
echo "  joined=$JOINED_JSONL lr=$LR ppo_epochs=$PPO_EPOCHS beta_kl=$BETA_KL eps_high=$EPS_HIGH tis_cap=$TIS_CAP adv=$ADV_MODE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
    --format=csv,nounits -l 1 > "$TELEM" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

podman-hpc run --rm --gpu --net=host --ipc=host \
    -v /pscratch/sd/u/YOUR_NERSC_USER:/pscratch/sd/u/YOUR_NERSC_USER \
    -w "$REPO" \
    -e PYTHONPATH="$REPO" \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS=4 \
    -e SLURM_JOB_ID="${SLURM_JOB_ID:-0}" \
    "$IMAGE" \
    "$TRAIN_PY" -m torch.distributed.run --standalone --nproc_per_node "$NGPU" \
        -m g1.training.online_rl.learner \
        --model-path "$MODEL" \
        --init-adapter "$INIT_ADAPTER" \
        --ref-adapter "$REF_ADAPTER" \
        --joined-jsonl "$JOINED_JSONL" \
        --images-dir "$IMAGES_DIR" \
        --output-adapter-dir "$OUT_ADAPTER_DIR" \
        --out-summary "$OUT_SUMMARY" \
        --lr "$LR" \
        --ppo-epochs "$PPO_EPOCHS" \
        --beta-kl "$BETA_KL" \
        --eps-high "$EPS_HIGH" \
        --tis-cap "$TIS_CAP" \
        --advantage-mode "$ADV_MODE" \
        --terminal-done-neg-weight "$TERM_DONE_W" \
        --max-grad-norm 0.5 \
        --max-engine-logp-drift 0.25

echo "[$(date -u +%H:%M:%SZ)] Stage3 RL Learner Burst COMPLETE -> $OUT_ADAPTER_DIR"
