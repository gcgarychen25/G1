#!/usr/bin/env python3
"""Run the paired Muse pilot with temporary single-replica deployments."""

import argparse
import base64
import json
import os
import shlex
import signal
import time
import uuid
from pathlib import Path

import modal
from dotenv import dotenv_values
from fireworks import APIStatusError, Fireworks

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "artifacts/osworld-baseline-modal/heldout10"
ACCOUNT = os.environ.get("G1_MODAL_WORKSPACE", "your-modal-workspace")
SHAPE = "accounts/fireworks/deploymentShapes/dkuwotf7/versions/q1eghhe9"
MODELS = {
    "base": "accounts/fireworks/models/muse-glimmer-30b",
    "tuned": f"accounts/{ACCOUNT}/models/g1-muse-scalecua-211",
}
SETUP = """
set -euo pipefail
cd /work
for i in {1..45}; do
    if docker info >/dev/null 2>&1; then break; fi
    sleep 2
done
docker info >/dev/null
git clone --filter=blob:none --no-checkout https://github.com/cua-lite/cua-lite.git cua
git -C cua checkout --detach 2af69268c0573f4c12aac391cc03125e6d5c7974
cd cua
uv sync --locked --python 3.12 --extra quick-start --extra gym --extra data
uv run --no-sync bash lite/gym/envs/lite/osworld/scripts/install.sh pull
uv run --no-sync bash lite/gym/envs/lite/osworld/scripts/utils/tasks.sh check
PYTHONPATH=/work/cua:/work .venv/bin/python - <<'REMOTE'
import subprocess
from pathlib import Path
import baseline

baseline.verify_catalog(Path('/work/cua'),baseline.read(Path('/work/configs/tasks.json')))
image = baseline.read(Path('/work/identity.json'))['docker_images'][0]
actual = subprocess.check_output(
    ['docker', 'image', 'inspect', '--format', '{{.Id}}', 'cua-lite/lite.osworld:latest'],
    text=True,
).strip()
assert actual == image['id'], (actual, image['id'])
print('Archived catalog and Docker image verified')
REMOTE
"""


def remote(sandbox, command, timeout, *, env=None):
    proc = sandbox.exec("bash", "-lc", "exec 2>&1\n" + command, timeout=timeout, env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def delete_deployment(client, name):
    for _ in range(12):
        try:
            deployment = client.deployments.get(name)
            if deployment.state != "DELETING":
                client.deployments.delete(name, hard=True, ignore_checks=True)
        except APIStatusError as exc:
            if exc.status_code == 404:
                print(f"Verified removed: {name}", flush=True)
                return
            print(f"Cleanup HTTP {exc.status_code}: {name}", flush=True)
        time.sleep(5)
    raise RuntimeError(f"Could not verify deletion of {name}")


def evaluate(sandbox, client, api_key, model, label, run_id, seconds):
    name = f"g1-muse-{label}-{run_id}"
    try:
        deployment = client.deployments.create(
            base_model=model, deployment_id=name, deployment_shape=SHAPE,
            min_replica_count=1, max_replica_count=1,
        )
        print(f"Deployment {name}: {deployment.state}", flush=True)
        deadline = time.monotonic() + 600
        while deployment.state != "READY":
            if deployment.state in {"FAILED", "DELETING", "DELETED"} or time.monotonic() >= deadline:
                raise RuntimeError(f"{name} failed to become ready: {deployment.state}")
            time.sleep(8)
            deployment = client.deployments.get(name)
        target = f"{model}#accounts/{ACCOUNT}/deployments/{name}"
        cmd = [
            "/work/cua/.venv/bin/python", "/work/muse_desktop_eval.py",
            "--model", target, "--transport", "/work/muse.py",
            "--template", "/work/template.jsonl", "--tasks", "/work/tasks.csv",
            "--output", f"/work/results/{label}", "--concurrency", "2",
        ]
        return remote(
            sandbox, "cd /work/cua && PYTHONPATH=/work/cua " + shlex.join(cmd),
            seconds, env={"FIREWORKS_API_KEY": api_key},
        )
    finally:
        delete_deployment(client, name)


def interrupted(*_):
    raise SystemExit("Evaluation interrupted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds-per-model", type=int, default=750, choices=range(1, 781))
    args = parser.parse_args()
    run_id = uuid.uuid4().hex[:8]
    destination = ROOT / "artifacts/fireworks-muse/evaluation" / run_id
    destination.mkdir(parents=True)
    api_key = dotenv_values(ROOT / ".env")["FIREWORKS_API_KEY"]
    client = Fireworks(api_key=api_key, account_id=ACCOUNT, timeout=15, max_retries=0)
    image = (modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "curl", "ca-certificates", "docker.io", "rsync", "libgl1", "libglib2.0-0")
        .pip_install("uv==0.9.9"))
    files = {
        "muse_desktop_eval.py": ROOT / "scripts/cloud/muse_desktop_eval.py",
        "muse.py": ROOT / "g1/evaluation/muse.py",
        "template.jsonl": ROOT / "artifacts/fireworks-muse/muse-cua-upload-smoke.jsonl",
        "baseline.py": ARCHIVE / "baseline.py",
        "identity.json": ARCHIVE / "results/identity.json",
        "tasks.csv": ARCHIVE / "results/per-task.csv",
    }
    for name, source in files.items():
        image = image.add_local_file(source, f"/work/{name}", copy=True)
    image = image.add_local_dir(ARCHIVE / "configs", "/work/configs", copy=True)
    signal.signal(signal.SIGTERM, interrupted)
    app = modal.App.lookup("g1-muse-heldout10", create_if_missing=True)
    sandbox = modal.Sandbox.create(
        "dockerd", app=app, image=image, runtime="vm", cpu=8, memory=24576, timeout=4200,
    )
    print(f"Run artifacts: {destination}\nDesktop sandbox: {sandbox.object_id}", flush=True)
    try:
        if remote(sandbox, SETUP, 1050):
            raise RuntimeError("Desktop setup failed")
        status = {}
        for label, model in MODELS.items():
            status[label] = evaluate(sandbox, client, api_key, model, label, run_id, args.seconds_per_model)
            (destination / "status.json").write_text(json.dumps(status, indent=2))
        return 0 if all(code == 0 for code in status.values()) else 1
    finally:
        try:
            proc = sandbox.exec(
                "bash", "-lc", "cd /work && test -d results && tar czf - results | base64 -w 76",
                timeout=180,
            )
            with (destination / "results.tar.gz").open("wb") as stream:
                carry = ""
                for chunk in proc.stdout:
                    carry += "".join(chunk.split())
                    end = len(carry) - len(carry) % 4
                    stream.write(base64.b64decode(carry[:end], validate=True))
                    carry = carry[end:]
                if carry:
                    raise ValueError("Incomplete base64 results archive")
            if proc.wait():
                print("Results export returned a nonzero exit code", flush=True)
        finally:
            sandbox.terminate(wait=True)
            print("Modal desktop sandbox terminated", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
