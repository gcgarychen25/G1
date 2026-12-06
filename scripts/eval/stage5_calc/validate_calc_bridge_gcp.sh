#!/usr/bin/env bash
# Live Docker container validation of the 96 Stage 5 Calc bridge tasks on GCP
# using CUA-Lite's official `validate.py` (`noop == 0.0` and `oracle == 1.0`).
#
# Invariant: ALWAYS stops `g1-harbor-cpu` and resizes back to `n2-standard-4`
# on EXIT (including errors or Ctrl+C).
# Prerequisite: `gcloud auth login` active.
set -euo pipefail

PROJECT="${GCP_PROJECT:-your-gcp-project-1}"
ZONE="${GCP_ZONE:-us-central1-a}"
VM="${GCP_VM:-g1-harbor-cpu}"
RUN_MACHINE="${GCP_RUN_MACHINE:-n2-standard-32}"
PARK_MACHINE="n2-standard-4"

LOCAL_JSONL="output/stage5-calc-luffy/calc_bridge/g1_calc_bridge_96.jsonl"
LOCAL_REPORT="output/stage5-calc-luffy/calc_bridge/gcp_docker_validate_report.jsonl"
REMOTE_DIR="/tmp/g1_calc_bridge_validate"

cleanup_vm() {
  echo "[GCP-TEARDOWN] Stopping ${VM} and parking at ${PARK_MACHINE}..."
  gcloud compute instances stop "${VM}" --project="${PROJECT}" --zone="${ZONE}" --quiet || true
  gcloud compute instances set-machine-type "${VM}" \
    --project="${PROJECT}" --zone="${ZONE}" --machine-type="${PARK_MACHINE}" --quiet || true
  gcloud compute instances describe "${VM}" \
    --project="${PROJECT}" --zone="${ZONE}" \
    --format="value(status,machineType.basename())" || true
}
trap cleanup_vm EXIT

if [[ ! -f "${LOCAL_JSONL}" ]]; then
  echo "Missing ${LOCAL_JSONL}; run python3 -m g1.data.calc_bridge.generate first." >&2
  exit 1
fi

echo "[1/4] Resizing ${VM} to ${RUN_MACHINE} and booting..."
gcloud compute instances stop "${VM}" --project="${PROJECT}" --zone="${ZONE}" --quiet || true
gcloud compute instances set-machine-type "${VM}" \
  --project="${PROJECT}" --zone="${ZONE}" --machine-type="${RUN_MACHINE}" --quiet
gcloud compute instances start "${VM}" --project="${PROJECT}" --zone="${ZONE}" --quiet

echo "[2/4] Uploading ${LOCAL_JSONL}..."
gcloud compute ssh "${VM}" --project="${PROJECT}" --zone="${ZONE}" --command="mkdir -p ${REMOTE_DIR}"
gcloud compute scp "${LOCAL_JSONL}" "${VM}:${REMOTE_DIR}/g1_calc_bridge_96.jsonl" \
  --project="${PROJECT}" --zone="${ZONE}"

echo "[3/4] Running CUA-Lite Docker oracle validator (parallel=12)..."
gcloud compute ssh "${VM}" --project="${PROJECT}" --zone="${ZONE}" --command="
  set -euo pipefail
  cd ~/cua-lite || cd /opt/cua-lite
  uv run --no-sync python devs/envs/lite.osworld/validate/oracle/validate.py \
    --tasks ${REMOTE_DIR}/g1_calc_bridge_96.jsonl \
    --parallel 12 \
    --report ${REMOTE_DIR}/gcp_docker_validate_report.jsonl
"

echo "[4/4] Fetching report to ${LOCAL_REPORT}..."
gcloud compute scp "${VM}:${REMOTE_DIR}/gcp_docker_validate_report.jsonl" "${LOCAL_REPORT}" \
  --project="${PROJECT}" --zone="${ZONE}"
echo "Done. Report saved to ${LOCAL_REPORT}."
