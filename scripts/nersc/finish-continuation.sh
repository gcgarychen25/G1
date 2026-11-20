#!/usr/bin/env bash
# Follow the submitted jobs and evaluate only the verified step-9 adapter.
set -euo pipefail
cd "$(dirname "$0")/../.."
pilot=artifacts/scalecua211-modal
stage="$pilot/nersc-stage"
root=$(cat "$stage/remote-path.txt")
job=${1:?step-9 Slurm job ID required}
[[ "$job" =~ ^[0-9]+$ && "$root" =~ ^/pscratch/[A-Za-z0-9_./-]+/g1-scalecua211$ ]]
while :; do
    state=$(ssh -n -o BatchMode=yes perlmutter "sacct -X -n -P -j $job -o State" | head -n 1)
    printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$job" "${state:-UNKNOWN}"
    case "$state" in
        COMPLETED) break ;;
        FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|PREEMPTED*) exit 1 ;;
    esac
    sleep 300
done
run="$stage/step9/results/step9"
export_path="$stage/step9-export"
mkdir -p "$export_path/checkpoints"
rsync -a --exclude=checkpoints/ "perlmutter:$root/$run/" "$export_path/"
rsync -a "perlmutter:$root/$run/checkpoints/checkpoint-9" "$export_path/checkpoints/"
python3 - "$export_path" <<'PY'
import sys
from pathlib import Path
from g1.training.runner import directory_hash
p = Path(sys.argv[1])
assert directory_hash(p / "checkpoints/checkpoint-9") == (p / "checkpoint-9.sha256").read_text().strip()
print("Verified exported step-9 optimizer checkpoint.")
PY
modal=modal
label="nersc-scale211-step9-$job"
"$modal" volume put --force g1-scalecua211-pilot "$export_path/adapter" "/$label/adapter"
bash "$pilot/evaluate-adapter.sh" "$label" "$label/adapter" "$export_path/adapter"
