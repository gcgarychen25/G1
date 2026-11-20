#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: $0 REPO GPU_ACCOUNT IMAGE" >&2
    exit 2
fi
repo=$(cd "$1" && pwd -P)
account=$2
image=$3
cd "$repo"
pilot=artifacts/scalecua211-modal/pilot-20261114-01
stage=artifacts/scalecua211-modal/nersc-stage
base_config="$pilot/data/training-config.json"
early="$pilot/early-export"
resume_path="$stage/preflight/results/preflight"
test "$(find "$stage/native/images" -type f -name '*.png' | wc -l)" -eq 1391
test "$(cat Qwen3.5-4B/revision.txt)" = 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
test -s "$early/checkpoint-3/optimizer.pt"
mkdir -p "$stage/slurm"
for spec in 'preflight 4 4200' 'step9 9 19800'; do
    read -r phase target limit <<< "$spec"
    if [[ ! -s "$stage/$phase/config.json" ]]; then
        podman-hpc run --rm -v "$repo:/work/g1" -w /work/g1 "$image" \
            python scripts/nersc/prepare-pilot-config.py "$base_config" "$stage/native" "$stage/$phase" \
            --target "$target" --seconds "$limit"
    fi
done
if [[ ! -s "$stage/slurm/step4.id" ]]; then
    sbatch --parsable --account "$account" --time 01:30:00 --job-name g1-scale211-step4 \
        --output "$repo/$stage/slurm/%x-%j.log" scripts/nersc/train-pilot.slurm "$repo" \
        "$stage/preflight/config.json" "$early/checkpoint-3" "$(cat "$early/checkpoint-3.sha256")" "$image" \
        | tee "$stage/slurm/step4.id"
fi
step4=$(cut -d';' -f1 "$stage/slurm/step4.id")
if [[ ! -s "$stage/slurm/step9.id" ]]; then
    sbatch --parsable --account "$account" --time 06:00:00 --job-name g1-scale211-step9 \
        --dependency "afterok:$step4" --kill-on-invalid-dep=yes \
        --output "$repo/$stage/slurm/%x-%j.log" scripts/nersc/train-pilot.slurm "$repo" \
        "$stage/step9/config.json" "$resume_path/checkpoints/checkpoint-4" "@$resume_path/checkpoint-4.sha256" "$image" \
        | tee "$stage/slurm/step9.id"
fi
