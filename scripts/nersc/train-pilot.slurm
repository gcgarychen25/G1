#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared

set -euo pipefail
if [[ $# -ne 5 ]]; then
    echo "Usage: sbatch --account ACCOUNT --time WALLTIME $0 REPO CONFIG CHECKPOINT SHA256 IMAGE" >&2
    exit 2
fi
repo=$(cd "$1" && pwd -P)
cd "$repo"
config=$2
checkpoint=$3
digest=$4
image=$5
srun --ntasks=1 --gpus=1 podman-hpc run --rm --gpu --env SLURM_JOB_ID --env CUDA_VISIBLE_DEVICES \
    -v "$repo:/work/g1" -w /work/g1 "$image" bash -euc '
    python - "$1" "$2" "$3" <<'"'"'PY'"'"'
import sys
from pathlib import Path
import torch
from g1.contracts import hash_file, load_config
from g1.training.config import resume_identity, validate_config
from g1.training.runner import directory_hash

config = validate_config(load_config(sys.argv[1]))
state = Path(sys.argv[2])
expected = sys.argv[3]
if expected.startswith("@"):
    expected = Path(expected[1:]).read_text().strip()
if directory_hash(state) != expected:
    raise SystemExit("Checkpoint hash mismatch")
sidecar = load_config(config["export_metadata_path"])
if load_config(state / "g1-resume.json") != resume_identity(config, sidecar["export_hash"]):
    raise SystemExit("Checkpoint and resumed recipe differ")
archive = load_config("artifacts/osworld-baseline-modal/heldout10/configs/baseline.json")
for name, digest in archive["checkpoint_hashes"].items():
    if hash_file(Path(config["model_path"]) / name) != digest:
        raise SystemExit(f"Pinned base file differs: {name}")
if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
    raise SystemExit("Exactly one BF16 CUDA device is required")
PY
    nvidia-smi
    python -m pip freeze
    python -u scripts/train_sft.py --config "$1" --check-processor
    python -u scripts/train_sft.py --config "$1" --execute --resume-from "$2"
    python - "$1" <<'"'"'PY'"'"'
import sys
from pathlib import Path
from g1.contracts import load_config
from g1.training.runner import directory_hash

config = load_config(sys.argv[1])
run = Path(config["output_dir"]) / config["run_id"]
step = config["stop_after_step"]
checkpoint = run / "checkpoints" / f"checkpoint-{step}"
if load_config(checkpoint / "trainer_state.json")["global_step"] != step:
    raise SystemExit("Saved step does not match target")
proof = run / f"checkpoint-{step}.sha256"
proof.write_text(directory_hash(checkpoint) + "\n")
print(f"Verified resumable checkpoint: {checkpoint}")
PY
    ' g1 "$config" "$checkpoint" "$digest"
