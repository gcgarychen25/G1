#!/usr/bin/env bash
# Export the complete one-epoch run after Slurm and the trainer both pass.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=artifacts/scalecua211-modal/nersc-stage
root=$(cat "$stage/remote-path.txt")
job=${1:?Slurm job ID required}
phase=${2:-epoch1-20261119}
[[ "$phase" =~ ^[A-Za-z0-9_-]+$ ]]
[[ "$job" =~ ^[0-9]+$ && "$root" =~ ^/pscratch/[A-Za-z0-9_./-]+/g1-scalecua211$ ]]
while :; do
    state=$(ssh -n -o BatchMode=yes -o ConnectTimeout=15 perlmutter \
        "sacct -X -n -P -j $job -o State" | head -n 1)
    printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$job" "${state:-UNKNOWN}"
    case "$state" in
        COMPLETED) break ;;
        FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|PREEMPTED*) exit 1 ;;
    esac
    sleep 300
done
run="$stage/$phase/results/$phase"
dest="$stage/$phase-export"
mkdir -p "$dest/checkpoints"
rsync -a --exclude=checkpoints/ "perlmutter:$root/$run/" "$dest/"
rsync -a "perlmutter:$root/$run/checkpoints/checkpoint-27" "$dest/checkpoints/"
ssh -n -o BatchMode=yes perlmutter \
    "sacct -X -n -P -j $job -o JobID,Account,State,Elapsed,AllocTRES,ExitCode" > "$dest/slurm-accounting.txt"
python3 - "$dest" <<'PY'
import json
import sys
from pathlib import Path
from g1.training.runner import directory_hash

root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_text())
evidence = json.loads((root / "compatibility.json").read_text())
assert run["status"] == "PASS" and run["optimizer_steps"] == 27
assert evidence["total_epoch_trajectories"] == 211
assert evidence["frozen_base_unchanged"] and evidence["adapter_reload_equal"]
assert directory_hash(root / "adapter") == run["checkpoint_hash"]
digest = directory_hash(root / "checkpoints/checkpoint-27")
assert digest == (root / "checkpoint-27.sha256").read_text().strip()
print("Verified and exported one full epoch over all 211 trajectories.")
PY
