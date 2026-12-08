#!/usr/bin/env bash
# Prepare g1-harbor-cpu for Stage 3 RL waves:
#   1. Resize & start VM (default n2-standard-32: measured 43/126 GiB RAM at concurrency=64)
#   2. Stage prepare_stage3_splits.py, hardened rollout runner, highr.i1 reasoning YAML
#   3. Freeze exact zero-leakage 3-way splits (eval64 / rl_train164 / test100 + waves 00..09)
#      and verify exact eval64 match against archived selection64.json
#   4. Pull stage3-splits.json back locally into configs/eval/osworld-stage3-splits.json
set -euo pipefail
umask 077

run_dir="${1:?run_dir}"
machine_type="${2:-n2-standard-32}"
stage="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$stage/../../.." && pwd)"
ref_scripts="$repo_root/output/cua-lite-step1-eval64/scripts"
stage1_dir="$repo_root/scripts/eval/stage1_slora"
archived_sel64="$repo_root/output/stage2-specialists/eval64-multiapp-scout-20261128/selection64.json"
local_splits_out="$repo_root/configs/eval/osworld-stage3-splits.json"
pinned_desktop_data="$repo_root/artifacts/lite-scalecua-overfit-five-preflight/pinned-cua/devs/exps/train/desktop/data"
local_lo_manifest_out="$repo_root/configs/eval/osworld-stage3-libreoffice-waves.json"

vm="${G1_GCP_VM:-g1-harbor-cpu}"
gcp_project="${G1_GCP_PROJECT:-your-gcp-project-1}"
cloud=("--project=${gcp_project}" --zone="${G1_GCP_ZONE:-us-central1-a}" --quiet)
gssh=(gcloud compute ssh "$vm" "${cloud[@]}" --tunnel-through-iap --strict-host-key-checking=yes --ssh-flag='-o ConnectTimeout=25')

gssh_retry() {
    local attempt=1
    local max_attempts=4
    while true; do
        if "${gssh[@]}" "$@"; then
            return 0
        fi
        if (( attempt >= max_attempts )); then
            echo "ERROR: gssh command failed after ${max_attempts} attempts" >&2
            return 1
        fi
        echo "Transient IAP SSH failure (attempt ${attempt}/${max_attempts}); retrying in 5s..." >&2
        sleep 5
        attempt=$((attempt + 1))
    done
}

tar_gssh_retry() {
    local src_dir="$1"
    local dst_dir="$2"
    shift 2
    local attempt=1
    local max_attempts=4
    while true; do
        if tar -czf - -C "$src_dir" "$@" | "${gssh[@]}" --command="tar -xzf - -C $dst_dir"; then
            return 0
        fi
        if (( attempt >= max_attempts )); then
            echo "ERROR: tar+gssh upload of $* failed after ${max_attempts} attempts" >&2
            return 1
        fi
        echo "Transient IAP SSH tar upload failure for $* (attempt ${attempt}/${max_attempts}); retrying in 5s..." >&2
        sleep 5
        attempt=$((attempt + 1))
    done
}

mkdir -p "$run_dir"
prep_stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
prep_dir="$run_dir/gcp-prep/$prep_stamp"
mkdir -p "$prep_dir"

status="$(gcloud compute instances describe "$vm" "${cloud[@]}" --format='value(status)')"
if [[ "$status" == "TERMINATED" ]]; then
    echo "Resizing $vm to $machine_type..."
    gcloud compute instances set-machine-type "$vm" "${cloud[@]}" --machine-type="$machine_type" > "$prep_dir/gcp-resize.log" 2>&1
    echo "Starting $vm..."
    gcloud compute instances start "$vm" "${cloud[@]}" > "$prep_dir/gcp-start.log" 2>&1
elif [[ "$status" == "RUNNING" ]]; then
    echo "$vm is already RUNNING"
else
    echo "Unexpected VM status: $status" >&2
    exit 1
fi

ready=0
for _ in {1..24}; do
    if "${gssh[@]}" --command='sudo -n docker info >/dev/null && test -x ~/g1-public-five-20261126/cua/.venv/bin/python' > "$prep_dir/gcp-ready.log" 2>&1; then
        ready=1
        break
    fi
    sleep 4
done
if (( ready == 0 )); then
    echo "ERROR: $vm did not become SSH+Docker ready after 24 probes" >&2
    cat "$prep_dir/gcp-ready.log" >&2 || true
    exit 1
fi

echo "Raising kernel limits and staging Stage 3 RL scripts on $vm..."
gssh_retry --command='
set -euo pipefail
sudo -n sysctl -w fs.inotify.max_user_instances=8192 fs.inotify.max_user_watches=1048576 vm.max_map_count=262144
nproc
free -h
df -h / /var/lib/docker
mkdir -p ~/g1-stage3-rl
' > "$prep_dir/gcp-host-info.log" 2>&1

tar_gssh_retry "$ref_scripts" '~/g1-stage3-rl' run_rollout_hardened.py vm-sampler.py
if [[ -f "$repo_root/scripts/eval/stage4_multiapp/run_rollout_stage4.py" ]]; then
    tar_gssh_retry "$repo_root/scripts/eval/stage4_multiapp" '~/g1-stage3-rl' run_rollout_stage4.py
fi
tar_gssh_retry "$stage1_dir" '~/g1-stage3-rl' desktop.use.highr.i1.reasoning.yaml
tar_gssh_retry "$stage" '~/g1-stage3-rl' prepare_stage3_splits.py prepare_libreoffice_waves.py
tar_gssh_retry "$(dirname "$archived_sel64")" '~/g1-stage3-rl' "$(basename "$archived_sel64")"
if [[ -f "$pinned_desktop_data/libreoffice.synth814.parquet" && -f "$pinned_desktop_data/osworld.eval115.libreoffice.parquet" ]]; then
    tar_gssh_retry "$pinned_desktop_data" '~/g1-stage3-rl' libreoffice.synth814.parquet osworld.eval115.libreoffice.parquet
fi
if [[ -d "$repo_root/output/stage5-calc-luffy/splits/calc_waves" ]]; then
    gssh_retry --command='mkdir -p ~/g1-stage3-rl/splits'
    tar_gssh_retry "$repo_root/output/stage5-calc-luffy/splits" '~/g1-stage3-rl/splits' calc_waves
fi
if [[ -d "$repo_root/output/stage5-calc-luffy/calc_bridge/bridged_calc_waves" && -f "$repo_root/output/stage5-calc-luffy/calc_bridge/g1_calc_bridge_96.jsonl" ]]; then
    gssh_retry --command='mkdir -p ~/g1-stage3-rl/splits'
    tar_gssh_retry "$repo_root/output/stage5-calc-luffy/calc_bridge" '~/g1-stage3-rl/splits' bridged_calc_waves
    tar_gssh_retry "$repo_root/output/stage5-calc-luffy/calc_bridge" '~/g1-stage3-rl' g1_calc_bridge_96.jsonl
    gssh_retry --command='cp -f ~/g1-stage3-rl/g1_calc_bridge_96.jsonl ~/g1-stage3-rl/g1_extra_tasks.jsonl'
fi
if [[ -d "$repo_root/output/stage5-mopd/splits/mopd_waves" ]]; then
    gssh_retry --command='mkdir -p ~/g1-stage3-rl/splits'
    tar_gssh_retry "$repo_root/output/stage5-mopd/splits" '~/g1-stage3-rl/splits' mopd_waves
fi

echo "Generating & verifying zero-leakage Stage 3 splits (eval64 / rl_train164 / test100 + LibreOffice synth814 waves)..."
gssh_retry --command='
set -euo pipefail
cd ~/g1-stage3-rl
~/g1-public-five-20261126/cua/.venv/bin/python prepare_stage3_splits.py \
    --cua-root ~/g1-public-five-20261126/cua \
    --out-dir ~/g1-stage3-rl/splits \
    --verify-selection64 ~/g1-stage3-rl/selection64.json
if [[ -f ~/g1-stage3-rl/libreoffice.synth814.parquet && -f ~/g1-stage3-rl/osworld.eval115.libreoffice.parquet ]]; then
    ~/g1-public-five-20261126/cua/.venv/bin/python prepare_libreoffice_waves.py \
        --synth-parquet ~/g1-stage3-rl/libreoffice.synth814.parquet \
        --eval115-parquet ~/g1-stage3-rl/osworld.eval115.libreoffice.parquet \
        --out-dir ~/g1-stage3-rl/splits \
        --verify-eval-splits ~/g1-stage3-rl/splits/stage3-splits.json
    ~/g1-public-five-20261126/cua/.venv/bin/python - << "PY"
import json, pandas as pd
df = pd.read_parquet("osworld.eval115.libreoffice.parquet")
def is_calc(m):
    if isinstance(m, str): m = json.loads(m)
    elif hasattr(m, "as_py"): m = m.as_py()
    return "libreoffice_calc" in str(m.get("env_key", ""))
calc = df[df["metadata"].apply(is_calc)].reset_index(drop=True)
assert len(calc) == 46, f"Expected 46 Calc eval tasks, got {len(calc)}"
calc.to_parquet("splits/osworld.eval46.calc.parquet", index=False)
print("STAGED_EVAL46_CALC rows=46")
PY
fi
sudo -n rm -rf ~/g1-stage3-rl/stage5-calc-harvest-* 2>/dev/null || true
~/g1-public-five-20261126/cua/.venv/bin/python -c "import run_rollout_hardened; print(\"HARDENED_IMPORT_OK\")"
' > "$prep_dir/stage3-splits-prep.log" 2>&1

grep -q "HARDENED_IMPORT_OK" "$prep_dir/stage3-splits-prep.log"
gssh_retry --command='cat ~/g1-stage3-rl/splits/stage3-splits.json' > "$prep_dir/stage3-splits.json"
if [[ ! -f "$run_dir/stage3-splits.json" ]]; then
    cp "$prep_dir/stage3-splits.json" "$run_dir/stage3-splits.json" 2>/dev/null || true
fi
if [[ ! -f "$local_splits_out" ]]; then
    cp "$prep_dir/stage3-splits.json" "$local_splits_out" 2>/dev/null || true
fi
if grep -q "LIBREOFFICE_WAVES_OK" "$prep_dir/stage3-splits-prep.log"; then
    gssh_retry --command='cat ~/g1-stage3-rl/splits/libreoffice-waves-manifest.json' > "$prep_dir/libreoffice-waves-manifest.json"
    if [[ ! -f "$local_lo_manifest_out" ]]; then
        cp "$prep_dir/libreoffice-waves-manifest.json" "$local_lo_manifest_out" 2>/dev/null || true
    fi
fi

python3 - "$prep_dir/stage3-splits.json" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
s = d["split_sizes"]
print(f"GCP STAGE 3 READY: total={d['eligible_total']}, eval64={s['eval64']}, rl_train164={s['rl_train164']}, test100={s['test100']}, waves={s['num_full_waves']}x{s['wave_size']}")
print("wave_00 domains:", d["waves"][0]["domain_counts"])
PY
