"""Exercise the new launcher without scheduling jobs or loading a GPU model."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from g1.contracts import ContractError, hash_file, write_json
from g1.training.runner import directory_hash

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/nersc/manifest_pilot.py"
spec = importlib.util.spec_from_file_location("manifest_pilot", SCRIPT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


@pytest.mark.parametrize("mode", ["fresh", "resume"])
def test_slurm_forwards_worker_identity_and_resume_args(tmp_path, monkeypatch, mode):
    stage = tmp_path / "staged pilot"
    stage.mkdir()
    model = tmp_path / "model"
    model.mkdir()
    cua = tmp_path / "cua"
    cua.mkdir()
    srun = tmp_path / "srun"
    srun.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
    srun.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":/usr/bin:/bin")
    image_id = "sha256:" + "a" * 64
    args = ["b" * 64, "segments/test/config.json", "c" * 64, mode]
    if mode == "resume":
        args.extend(["segments/earlier/checkpoints/checkpoint-2", "d" * 64])
    result = subprocess.run([
        "bash", str(SCRIPT.with_name("train-manifest-pilot.slurm")), str(stage),
        *args[:3], image_id, str(model), str(cua), *args[3:],
    ], text=True, capture_output=True, check=True)
    forwarded = result.stdout.splitlines()
    assert f"{stage.resolve()}:/work/g1" in forwarded
    assert f"{model.resolve()}:/work/g1/Qwen3.5-4B:ro" in forwarded
    assert forwarded[forwarded.index(image_id) + 1:] == [
        "python", "-u", "scripts/nersc/manifest_pilot.py", "run", *args,
    ]


def test_bundle_checks_mutated_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    recipe = tmp_path / "recipe.json"
    write_json(recipe, {"initial": True})
    manifest = tmp_path / "bundle.json"
    write_json(manifest, {"files": {"recipe.json": hash_file(recipe)}})
    expected = hash_file(manifest)
    pilot.check_bundle(expected)
    recipe.write_text("{}")
    with pytest.raises(ContractError, match="Bundle file SHA-256 differs"):
        pilot.check_bundle(expected)
    manifest.write_text("{}")
    with pytest.raises(ContractError, match="Bundle manifest SHA-256 differs"):
        pilot.check_bundle(expected)


def test_resume_requires_intact_full_checkpoint(tmp_path):
    identity = {"export_hash": "export", "recipe_hash": "recipe"}
    for name in pilot.CHECKPOINT_FILES:
        (tmp_path / name).write_text("checkpoint")
    (tmp_path / "g1-resume.json").write_text(json.dumps(identity))
    (tmp_path / "trainer_state.json").write_text('{"global_step": 2}')
    expected = directory_hash(tmp_path)
    assert pilot.check_checkpoint(tmp_path, identity, expected) == (2, expected)
    with pytest.raises(ContractError, match="segment recipe differ"):
        pilot.check_checkpoint(tmp_path, {**identity, "recipe_hash": "changed"}, expected)
    (tmp_path / "optimizer.pt").write_text("tampered")
    with pytest.raises(ContractError, match="Checkpoint SHA-256 differs"):
        pilot.check_checkpoint(tmp_path, identity, expected)
    (tmp_path / "rng_state.pth").unlink()
    with pytest.raises(ContractError, match="Missing checkpoint file"):
        pilot.check_checkpoint(tmp_path, identity)


@pytest.mark.parametrize("mode", ["fresh", "resume"])
def test_worker_uses_same_trainer_for_both_modes(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setenv("G1_PILOT_IMAGE_ID", "sha256:" + "a" * 64)
    cuda = SimpleNamespace(device_count=lambda: 1, is_bf16_supported=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    config = Path("segments/test/config.json")
    config.parent.mkdir(parents=True)
    output = config.parent / "results/test"
    output.mkdir(parents=True)
    write_json(output / "run.json", {"status": "PASS"})
    monkeypatch.setattr(pilot, "check_segment", lambda args: ({"stop_after_step": 4}, output, {}))
    monkeypatch.setattr(pilot, "require_reservation", lambda recipe: None)
    monkeypatch.setattr(pilot, "check_checkpoint", lambda path, identity: (4, "verified"))
    commands = []
    monkeypatch.setattr(pilot.subprocess, "run", lambda command, **kwargs: commands.append(command))
    monitor = SimpleNamespace(terminate=lambda: None, wait=lambda: None)
    monkeypatch.setattr(pilot.subprocess, "Popen", lambda *args, **kwargs: monitor)
    args = SimpleNamespace(
        mode=mode, bundle_sha="bundle", config=config, config_sha="config",
        checkpoint=Path("parent") if mode == "resume" else None,
        checkpoint_sha="parent" if mode == "resume" else None,
    )
    pilot.run(args)
    training_args = [*pilot.TRAIN, "--config", str(config), "--execute"]
    if mode == "resume":
        training_args += ["--resume-from", "parent"]
    assert commands[-1] == training_args
    assert (output / "checkpoint-4.sha256").read_text() == "verified\n"


def test_workstation_launcher_transfers_only_manifest_files_and_submits_once(tmp_path, monkeypatch):
    local_rsync = shutil.which("rsync")
    if not local_rsync:
        pytest.skip("workstation launch requires rsync")
    bundle = tmp_path / "bundle"
    scripts = bundle / "scripts/nersc"
    scripts.mkdir(parents=True)
    worker = scripts / "manifest_pilot.py"
    worker.write_text(
        "import json, pathlib, sys\n"
        "assert sys.argv[1] == 'prepare' and sys.argv[3] == 'step2'\n"
        "pathlib.Path('segments/step2').mkdir(parents=True)\n"
        "print(json.dumps({'config_sha256': 'config-sha'}))\n"
    )
    job_script = scripts / "train-manifest-pilot.slurm"
    job_script.write_text("# worker\n")
    recipe = bundle / "recipe.json"
    write_json(recipe, {"warmup_ratio": 0.1})
    manifest = bundle / "bundle.json"
    write_json(manifest, {"files": {
        p.relative_to(bundle).as_posix(): hash_file(p) for p in (worker, job_script, recipe)
    }})
    write_json(bundle.with_suffix(".receipt.json"), {"bundle_sha256": hash_file(manifest)})
    (bundle / "unrelated.txt").write_text("outside the manifest\n")
    stage = tmp_path / "remote-stage"
    model = tmp_path / "model"
    model.mkdir()
    (model / "revision.txt").write_text("pinned\n")
    cua = tmp_path / "cua"
    (cua / ".git").mkdir(parents=True)
    settings = {
        "bundle": str(bundle), "warmup_ratio": 0.1, "ssh_host": "fixture",
        "stage_dir": str(stage), "account": "example", "authorization_ref": "fixture 'approval'",
        "model_dir": str(model), "cua_dir": str(cua), "image_ref": "test:image",
        "remote_python": sys.executable,
    }
    config = tmp_path / "launch.json"
    write_json(config, settings)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scheduler_log = tmp_path / "scheduler-args"
    for name, body in {
        "ssh": 'test "$1" = fixture && exec bash -c "$2"',
        "podman-hpc": "printf '%s\\n' sha256:" + "a" * 64,
        "sbatch": 'printf \'%s\\n\' "$@" >> "$SCHEDULER_LOG"; printf \'%s\\n\' "42;fixture"',
    }.items():
        stub = bin_dir / name
        stub.write_text(f"#!/bin/bash\n{body}\n")
        stub.chmod(0o755)
    rsync = bin_dir / "rsync"
    rsync.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        "args = sys.argv[1:]\n"
        "args[-1] = args[-1].removeprefix('fixture:')\n"
        f"os.execv({local_rsync!r}, [{local_rsync!r}, *args])\n"
    )
    rsync.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("SCHEDULER_LOG", str(scheduler_log))
    command = [sys.executable, str(SCRIPT.with_name("launch_pilot.py")), str(config)]
    subprocess.run([*command, "--check"], check=True)
    assert not stage.exists()
    subprocess.run(command, check=True)
    arguments = scheduler_log.read_text().splitlines()
    assert arguments[-5:] == ["config-sha", "sha256:" + "a" * 64, str(model), str(cua), "fresh"]
    assert (stage / "segments/step2/job-id").read_text() == "42;fixture\n"
    assert not (stage / "unrelated.txt").exists()
    assert subprocess.run(command, capture_output=True).returncode == 2
    assert scheduler_log.read_text().splitlines() == arguments
    write_json(config, {**settings, "warmup_ratio": 0.0}, overwrite=True)
    mismatch = subprocess.run([*command, "--check"], capture_output=True, text=True)
    assert mismatch.returncode == 2 and "confirmed launch setting" in mismatch.stderr
