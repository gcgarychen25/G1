#!/usr/bin/env bash
# Run in authenticated Cloud Shell after uploading the sanitized bundle.
set -euo pipefail
PROJECT="${G1_GCP_PROJECT:?Set G1_GCP_PROJECT}"
BUCKET="${G1_GCP_BUCKET:?Set G1_GCP_BUCKET}"
SERVICE_ACCOUNT="${G1_GCP_SERVICE_ACCOUNT:?Set G1_GCP_SERVICE_ACCOUNT}"
VM=g1-smoke-two-20261102
ZONE=us-central1-a
IMAGE=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261029
mkdir -p launch-evidence
gcloud compute project-info describe --project="$PROJECT" --format=json > launch-evidence/project.json
gcloud compute regions describe us-central1 --project="$PROJECT" --format=json > launch-evidence/region.json
gcloud compute instances list --project="$PROJECT" --format=json > launch-evidence/instances-before.json
python3 - <<'PY'
import json
from pathlib import Path
p = json.loads(Path('launch-evidence/project.json').read_text())
r = json.loads(Path('launch-evidence/region.json').read_text())
assert any(q['metric'] == 'GPUS_ALL_REGIONS' and q['limit'] >= 1 and q['usage'] == 0 for q in p['quotas'])
assert any(q['metric'] == 'NVIDIA_L4_GPUS' and q['limit'] >= 1 and q['usage'] == 0 for q in r['quotas'])
assert not json.loads(Path('launch-evidence/instances-before.json').read_text()), 'Unexpected existing VM; inspect before spending'
PY
gcloud compute images describe "$IMAGE" --project=deeplearning-platform-release --format=json > launch-evidence/image.json
gcloud compute machine-types describe g2-standard-8 --zone="$ZONE" --project="$PROJECT" --format=json > launch-evidence/machine.json
gcloud storage buckets describe "gs://$BUCKET" --format=json > launch-evidence/bucket.json
printf '%s\n' '{"rule":[{"action":{"type":"Delete"},"condition":{"age":1}}]}' > launch-evidence/lifecycle.json
gcloud storage buckets update "gs://$BUCKET" --lifecycle-file=launch-evidence/lifecycle.json --quiet
gcloud storage cp g1-bundle.tar.gz "gs://$BUCKET/input/g1-bundle.tar.gz" --quiet
SHA=$(sha256sum g1-bundle.tar.gz | cut -d' ' -f1)
gcloud compute instances create "$VM" --project="$PROJECT" --zone="$ZONE" \
  --machine-type=g2-standard-8 --image="$IMAGE" --image-project=deeplearning-platform-release \
  --network=g1-smoke --subnet=g1-smoke-central \
  --boot-disk-size=100GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
  --maintenance-policy=TERMINATE --provisioning-model=STANDARD --no-restart-on-failure \
  --max-run-duration=3600s --instance-termination-action=DELETE \
  --service-account="$SERVICE_ACCOUNT" --scopes=storage-rw \
  --metadata="g1-bucket=$BUCKET,g1-bundle-sha256=$SHA,block-project-ssh-keys=true,enable-oslogin=true" \
  --metadata-from-file=startup-script=scripts/cloud/gcp-startup.sh --quiet --format=json > launch-evidence/created.json
gcloud storage cp --recursive launch-evidence "gs://$BUCKET/control/" --quiet
cat launch-evidence/created.json
