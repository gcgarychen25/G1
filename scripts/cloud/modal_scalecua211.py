"""ScaleCUA manifest pilot using the two-trajectory Modal training image."""
import json
from pathlib import Path

import modal

REMOTE_PILOT = Path("artifacts/scalecua211-modal")
app = modal.App("g1-scalecua211-pilot")
volume = modal.Volume.from_name("g1-scalecua211-pilot", create_if_missing=True)
image = None
if modal.is_local():
    from modal_smoke import image as smoke_image

    ROOT = Path(__file__).resolve().parents[2]
    PILOT = ROOT / REMOTE_PILOT
    ARCHIVE = ROOT / "artifacts/osworld-baseline-modal/heldout10"
    image = (
        smoke_image.add_local_dir(ROOT / "g1", "/opt/g1/g1", copy=True,
                                  ignore=["**/__pycache__/**"])
        .add_local_file(ROOT / "scripts/train_sft.py", "/opt/g1/scripts/train_sft.py", copy=True)
        .add_local_file(ARCHIVE / "configs/baseline.json", "/opt/g1/baseline.json", copy=True)
    )


def renderer_image():
    if image is None:
        return None
    configured = image.pip_install("pyarrow==22.0.0")
    for relative in (
        "configs/data/scalecua.smoke-two.json",
        "configs/data/scalecua-source.json",
        "configs/data/renderer.paper-action-only.json",
        "configs/data/renderer.paper-reasoning.json",
        "configs/sft/real_cua_pilot.json",
        "artifacts/fireworks-muse/muse-cua-under-1gb-v2.manifest.json",
        "artifacts/scalecua211-modal/prepare.py",
        "artifacts/scalecua211-modal/prepare_reasoning.py",
        "artifacts/scalecua211-modal/fetch.py",
        "artifacts/scalecua211-modal/overlap.json",
        "artifacts/scalecua211-modal/modal-cost-envelope.json",
    ):
        configured = configured.add_local_file(ROOT / relative, f"/opt/g1/{relative}", copy=True)
    return configured


@app.function(image=renderer_image(), cpu=6, memory=16384, timeout=5400, retries=0,
              scaledown_window=2, volumes={"/experiment": volume})
def prepare(run: str):
    import os
    import shutil
    import subprocess
    import sys
    from huggingface_hub import snapshot_download

    os.chdir("/opt/g1")
    base = json.loads(Path("baseline.json").read_text())
    model = Path("Qwen3.5-4B")
    snapshot_download(base["model_id"], revision=base["model_revision"], local_dir=model,
                      allow_patterns=["*.json", "*.jinja", "*.txt"])
    (model / "revision.txt").write_text(base["model_revision"] + "\n")
    subprocess.run(["git", "clone", "--filter=blob:none",
                    "https://github.com/cua-lite/cua-lite.git", ".upstream/cua-lite"], check=True)
    subprocess.run(["git", "-C", ".upstream/cua-lite", "checkout", "--detach",
                    base["cua_revision"]], check=True)
    env = {**os.environ, "PYTHONPATH": "/opt/g1", "OMP_NUM_THREADS": "2"}
    for program in ("fetch.py", "prepare.py"):
        subprocess.run([sys.executable, "-u", str(REMOTE_PILOT / program)], env=env, check=True)
    inputs = Path("/experiment/inputs")
    inputs.mkdir(exist_ok=False)
    native = inputs / "native"
    native.mkdir()
    for name in ("training-config.json", "modal-cost-envelope.json", "modal-ledger.jsonl", "overlap.json"):
        shutil.copy2(REMOTE_PILOT / name, inputs / name)
    for item in (REMOTE_PILOT / "native").iterdir():
        if item.name == "images":
            shutil.copytree(item, native / "images")
        elif item.is_file():
            shutil.copy2(item, native / item.name)
    volume.commit()
    manifest = json.loads((native / "selected-trajectories.json").read_text())
    return {"run": run, "retained": manifest["selected_trajectories"],
            "requested": manifest["requested_trajectories"], "drops": manifest["filtered_counts"]}


def prepare_model():
    import sys
    sys.path.insert(0, "/opt/g1")
    from huggingface_hub import snapshot_download
    from g1.contracts import hash_file

    cfg = json.loads(Path("/opt/g1/baseline.json").read_text())
    model = Path("/experiment/base")
    snapshot_download(cfg["model_id"], revision=cfg["model_revision"], local_dir=model)
    for name, expected in cfg["checkpoint_hashes"].items():
        if hash_file(model / name) != expected:
            raise RuntimeError(f"Archived baseline checkpoint mismatch: {name}")
    (model / "revision.txt").write_text(cfg["model_revision"] + "\n")
    return cfg, model


@app.function(image=image, gpu="H100", cpu=4, memory=24576, timeout=84600,
              retries=0, max_containers=1, scaledown_window=2,
              volumes={"/experiment": volume})
def train(run: str, resume_from: str = ""):
    import os
    import shutil
    import subprocess
    import sys
    import time
    sys.path.insert(0, "/opt/g1")
    from g1.contracts import hash_config, hash_file
    from g1.training.runner import directory_hash

    os.chdir("/opt/g1")
    output = Path("/experiment") / run
    output.mkdir(exist_ok=False)
    REMOTE_PILOT.parent.mkdir()
    REMOTE_PILOT.symlink_to(output, target_is_directory=True)
    inputs = Path("/experiment/inputs")
    for name in ("training-config.json", "modal-cost-envelope.json", "modal-ledger.jsonl", "overlap.json"):
        (output / name).write_bytes((inputs / name).read_bytes())
    (output / "native").symlink_to(inputs / "native", target_is_directory=True)
    (output / "train-remote-identity.json").write_text(json.dumps({
        "function_call_id": modal.current_function_call_id(),
        "task_id": os.environ.get("MODAL_TASK_ID"),
    }, indent=2) + "\n")
    recipe_path = output / "training-config.json"
    recipe = json.loads(recipe_path.read_text())
    source_checkpoint = None
    if resume_from:
        experiment = Path("/experiment").resolve()
        source_checkpoint = (experiment / resume_from).resolve()
        if not source_checkpoint.is_relative_to(experiment) or not source_checkpoint.is_dir():
            raise ValueError("Resume requires a checkpoint directory on the experiment volume")
        recipe["save_steps"] = 1
        recipe["code_revision"] = hash_config({str(path): hash_file(path) for path in sorted(Path("g1").rglob("*.py"))})
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
        early_name = f"checkpoint-{recipe['early_checkpoint_step']}"
        candidates = (source_checkpoint.parent / "checkpoint-early",
                      source_checkpoint.parent / early_name,
                      source_checkpoint.parents[3] / "saved-early-checkpoint")
        early = next((path for path in candidates if path.is_dir()), None)
        if early is None:
            raise RuntimeError("Original early checkpoint is missing")
        shutil.copytree(early, output / "saved-early-checkpoint")
    try:
        cfg, model = prepare_model()
        Path("Qwen3.5-4B").symlink_to(model, target_is_directory=True)
        volume.commit()
        subprocess.run(["git", "clone", "--filter=blob:none",
                        "https://github.com/cua-lite/cua-lite.git", ".upstream/cua-lite"], check=True)
        subprocess.run(["git", "-C", ".upstream/cua-lite", "checkout", "--detach",
                        cfg["cua_revision"]], check=True)
        with (output / "packages.txt").open("w") as log:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, stdout=log)
        with (output / "nvidia-smi.txt").open("w") as log:
            subprocess.run(["nvidia-smi"], check=True, stdout=log)
        script = "scripts/train_sft.py"
        config = str(REMOTE_PILOT / "training-config.json")
        for flag, report in [("--check-processor", "preflight.json"), ("--execute", "train-report.json")]:
            command = [sys.executable, "-u", script, "--config", config, flag,
                       "--report", str(output / report)]
            if flag == "--execute" and source_checkpoint:
                command += ["--resume-from", str(source_checkpoint)]
            committed = time.monotonic()
            with (output / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
                with subprocess.Popen(command, text=True, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT) as process:
                    for line in process.stdout:
                        log.write(line)
                        print(line, end="", flush=True)
                        if line.startswith("Saved resumable checkpoint") or time.monotonic() - committed > 600:
                            volume.commit()
                            committed = time.monotonic()
                    if process.wait():
                        raise subprocess.CalledProcessError(process.returncode, command)
        trained = output / "training/scalecua211"
        checkpoint_root = trained / "checkpoints"
        early_step = recipe["early_checkpoint_step"]
        if source_checkpoint and not (checkpoint_root / "checkpoint-early").exists():
            shutil.copytree(output / "saved-early-checkpoint", checkpoint_root / "checkpoint-early")
        if not ((checkpoint_root / "checkpoint-early").is_dir()
                or (checkpoint_root / f"checkpoint-{early_step}").is_dir()):
            raise RuntimeError("Early checkpoint missing")
        checkpoints = [trained / "adapter", *sorted(checkpoint_root.glob("checkpoint-*"))]
        hashes = {str(p.relative_to(output)): directory_hash(p) for p in checkpoints}
        (output / "checkpoint-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
        return {"run": run, "hashes": hashes}
    finally:
        volume.commit()


@app.function(image=image, cpu=6, memory=32768, timeout=1800, retries=0,
              scaledown_window=2, volumes={"/experiment": volume})
def merge(run: str, adapter_from: str = "", expected_hash: str = ""):
    import shutil
    import sys
    sys.path.insert(0, "/opt/g1")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText
    from g1.contracts import hash_file
    from g1.training.runner import directory_hash

    experiment = Path("/experiment").resolve()
    output = experiment / run
    output.mkdir(exist_ok=True)
    if adapter_from:
        adapter = (experiment / adapter_from).resolve()
        if not adapter.is_relative_to(experiment) or not expected_hash:
            raise ValueError("An exported adapter must be verified on the experiment volume")
    else:
        adapter = output / "training/scalecua211/adapter"
        hashes = json.loads((output / "checkpoint-hashes.json").read_text())
        expected_hash = hashes["training/scalecua211/adapter"]
    adapter_hash = directory_hash(adapter)
    if adapter_hash != expected_hash:
        raise RuntimeError("Adapter hash changed before merge")
    cfg, source = prepare_model()
    base = AutoModelForImageTextToText.from_pretrained(source, dtype=torch.bfloat16, local_files_only=True)
    final = PeftModel.from_pretrained(base, adapter, is_trainable=False).merge_and_unload(safe_merge=True)
    merged = output / "merged"
    final.save_pretrained(merged, safe_serialization=True)
    for name in cfg["checkpoint_hashes"]:
        if not name.startswith("model.safetensors") and name != "config.json":
            shutil.copyfile(source / name, merged / name)
    for name in ("revision.txt", "generation_config.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, merged / name)
    evidence = {"base_revision": cfg["model_revision"], "adapter_hash": adapter_hash,
                "adapter_source": str(adapter.relative_to(experiment)),
                "merge_dtype": "bfloat16", "merged_files": {
                    path.name: hash_file(path) for path in sorted(merged.iterdir()) if path.is_file()}}
    (output / "merge.json").write_text(json.dumps(evidence, indent=2) + "\n")
    volume.commit()
    return evidence


@app.local_entrypoint()
def main(run: str, phase: str = "train", resume_from: str = "",
         adapter_from: str = "", expected_hash: str = ""):
    import re
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run):
        raise ValueError("Invalid run name")
    worker = {"prepare": prepare, "train": train, "merge": merge}[phase]
    arguments = {"train": (resume_from,), "merge": (adapter_from, expected_hash), "prepare": ()}
    call = worker.spawn(run, *arguments[phase])
    local = PILOT / run
    local.mkdir(exist_ok=True)
    identity = {"app_id": app.app_id, "function_call_id": call.object_id, "phase": phase, "run": run}
    (local / f"{phase}-launch.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps(identity), flush=True)
    result = call.get()
    (local / f"{phase}-completion.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
