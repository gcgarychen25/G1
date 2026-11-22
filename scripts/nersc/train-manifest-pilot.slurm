#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --time=02:00:00

set -euo pipefail
if [[ $# -ne 8 && $# -ne 10 ]]; then
    echo "Usage: sbatch --account ACCOUNT $0 STAGE BUNDLE_SHA CONFIG CONFIG_SHA IMAGE_ID MODEL_DIR CUA_DIR fresh|resume [CHECKPOINT SHA256]" >&2
    exit 2
fi

stage=$(cd "$1" && pwd -P)
model=$(cd "$6" && pwd -P)
cua=$(cd "$7" && pwd -P)
image=$5
if [[ ! $image =~ ^sha256:[a-f0-9]{64}$ ]]; then
    echo "Use the local Podman image ID (sha256 digest)." >&2
    exit 2
fi
if [[ ( $8 == fresh && $# -ne 8 ) || ( $8 == resume && $# -ne 10 ) || ( $8 != fresh && $8 != resume ) ]]; then
    echo "Resume requires a bundle-relative checkpoint and its SHA-256. Fresh takes neither." >&2
    exit 2
fi

args=("$2" "$3" "$4" "${@:8}")
# Create bind targets in the shared bundle before entering the container.
mkdir -p "$stage/Qwen3.5-4B" "$stage/.upstream/cua-lite"
srun --ntasks=1 --gpus=1 podman-hpc run --rm --gpu --env SLURM_JOB_ID --env CUDA_VISIBLE_DEVICES \
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env GIT_OPTIONAL_LOCKS=0 \
    --env "G1_PILOT_IMAGE_ID=$image" \
    -v "$stage:/work/g1" -v "$model:/work/g1/Qwen3.5-4B:ro" -v "$cua:/work/g1/.upstream/cua-lite:ro" \
    -w /work/g1 "$image" python -u scripts/nersc/manifest_pilot.py run "${args[@]}"
