#!/usr/bin/env bash
# Runs inside the official GPU image; no credentials are copied into this bundle.
set -euo pipefail
cd /opt/g1
mkdir -p results/cloud
exec > >(tee -a results/cloud/worker.log) 2>&1
date -u --iso-8601=seconds
nvidia-smi | tee results/cloud/nvidia-smi.txt
PYTHON=/opt/conda/bin/python
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi
"$PYTHON" -m venv --system-site-packages /opt/g1-venv
PYTHON=/opt/g1-venv/bin/python
"$PYTHON" -m pip install --disable-pip-version-check 'torch==2.9.1' 'torchvision==0.24.1' 'transformers==5.3.0' 'peft==0.18.1' 'accelerate==1.12.0' 'Pillow==12.0.0' 'safetensors==0.8.0' 'requests==2.32.5' 'pydantic==2.12.3' 'jsonschema==4.25.1' 'fastapi==0.119.1' 'docker==7.1.0'
"$PYTHON" -m pip freeze > results/cloud/pip-freeze.txt
mkdir -p .upstream
git clone --filter=blob:none https://github.com/cua-lite/cua-lite.git .upstream/cua-lite
git -C .upstream/cua-lite checkout 2af69268c0573f4c12aac391cc03125e6d5c7974
"$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
revision = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
snapshot_download('Qwen/Qwen3.5-4B', revision=revision, local_dir='Qwen3.5-4B')
Path('Qwen3.5-4B/revision.txt').write_text(revision + '\n')
PY
"$PYTHON" scripts/train_sft.py --config configs/sft/gcp_smoke_two.json --check-processor --report results/cloud/preflight.json
"$PYTHON" scripts/train_sft.py --config configs/sft/gcp_smoke_two.json --execute --report results/cloud/train-report.json
date -u --iso-8601=seconds
