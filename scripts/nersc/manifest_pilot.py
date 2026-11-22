"""Stage and verify the fixed-selection SFT workflow for a Perlmutter job."""
import argparse
import json
import re
from os import chdir, environ
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from g1.contracts import ContractError, hash_config, hash_file, load_config, read_jsonl, write_json
from g1.data.native import prepare_upstream
from g1.training.config import accepted_inputs, require_reservation, resume_identity, validate_config
from g1.training.runner import directory_hash
from g1.training.trajectory import group_trajectories, TrajectoryLengthSampler

SOURCE_FILES = (
    "pyproject.toml", "uv.lock", "scripts/train_sft.py", "scripts/audit_sft_chain.py",
    "scripts/nersc/Containerfile", "scripts/nersc/manifest_pilot.py",
    "scripts/nersc/prepare-pilot-config.py", "scripts/nersc/train-manifest-pilot.slurm",
)
RECIPE = Path("recipe.json")
MANIFEST = Path("bundle.json")
EXPORT = Path("export")
TRAIN = (sys.executable, "-u", "scripts/train_sft.py")
CHECKPOINT_FILES = (
    "optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth",
    "adapter_model.safetensors", "adapter_config.json", "g1-resume.json",
)


def verified_file(root, relative):
    relative = Path(relative)
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(root.resolve()):
        raise ContractError(f"Expected a file inside {root}: {relative}")
    if not path.is_file():
        raise ContractError(f"Required file is missing: {path}")
    return path


def copy_files(source, destination, files):
    hashes = {}
    for name in sorted(set(files)):
        original = verified_file(source, name)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        hashes[str(name)] = hash_file(target)
    return hashes


def stage(args):
    config = validate_config(load_config(args.recipe))
    if (config.get("stage") != "manifest_pilot" or config.get("local_files_only") is not True
            or config.get("trajectory_grouping") != "length"):
        raise ContractError("Staging requires a local-files-only, length-grouped manifest_pilot recipe")
    rows, metadata = accepted_inputs(config)
    export = Path(config["export_path"])
    sidecar = Path(config["export_metadata_path"])
    if (export.parent.resolve() != sidecar.parent.resolve()
            or (export.name, sidecar.name) != ("train.jsonl", "train.jsonl.manifest.json")):
        raise ContractError("Stage train.jsonl and train.jsonl.manifest.json from the same directory")
    if args.warmup_ratio is not None:
        config["warmup_ratio"] = args.warmup_ratio
    baseline = load_config(args.eval_archive / "configs/baseline.json")
    for key in ("model_id", "model_revision", "cua_revision"):
        if baseline[key] != config[key]:
            raise ContractError(f"Evaluation and training differ in {key}")
    eval_config = {**baseline, "enable_thinking": True, "repeats": 1}
    files = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z", "--", "g1"])
    source_paths = [file.decode() for file in files.split(b"\0") if file.endswith(b".py")]
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    image_paths = {name for row in read_jsonl(export) for name in row["image_paths"]}
    data_paths = image_paths | {export.name, sidecar.name, metadata["selected_manifest_path"]}
    destination = args.destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pilot-stage-", dir=destination.parent) as work:
        stage_root = Path(work) / "bundle"
        source_hashes = copy_files(ROOT, stage_root, [*source_paths, *SOURCE_FILES])
        data_hashes = copy_files(export.parent, stage_root / EXPORT, data_paths)
        eval_root = stage_root / "evaluation"
        eval_hashes = copy_files(args.eval_archive, eval_root, (
            "baseline.py", "setup.sh", "proxy.py",
            "configs/tasks.json", "configs/osworld-heldout-10.json",
        ))
        shutil.copy2(args.merge_reference, eval_root / "merge-reference.py")
        write_json(eval_root / "configs/baseline.json", eval_config)
        for name in ("merge-reference.py", "configs/baseline.json"):
            eval_hashes[name] = hash_file(eval_root / name)
        config.update(
            code_revision=hash_config(source_hashes),
            model_path="Qwen3.5-4B", cua_checkout=".upstream/cua-lite",
            export_path=str(EXPORT / export.name), export_metadata_path=str(EXPORT / sidecar.name),
        )
        write_json(stage_root / RECIPE, validate_config(config))
        trajectories = group_trajectories(rows)
        order = TrajectoryLengthSampler(trajectories, config["microbatch_size"], config["seed"])
        write_json(stage_root / "batch-plan.json", {
            "seed": config["seed"],
            "microbatch_size": config["microbatch_size"],
            "gradient_accumulation_steps": config["gradient_accumulation_steps"],
            "ordered_trajectories": [
                {"trajectory_id": trajectories[index]["trajectory_id"],
                 "turns": len(trajectories[index]["steps"]),
                 "input_tokens": sum(row["prompt_tokens"] + row["supervised_tokens"]
                                     for row in trajectories[index]["steps"])}
                for index in order
            ],
        })
        write_json(stage_root / MANIFEST, {
            "schema_version": 1,
            "source_commit": head,
            "source_files_sha256": config["code_revision"],
            "identity": resume_identity(config, metadata["export_hash"]),
            "files": {
                **source_hashes,
                **{str(EXPORT / key): value for key, value in data_hashes.items()},
                **{f"evaluation/{key}": value for key, value in eval_hashes.items()},
                str(RECIPE): hash_file(stage_root / RECIPE),
                "batch-plan.json": hash_file(stage_root / "batch-plan.json"),
            },
        })
        stage_root.rename(destination)
    print(json.dumps({"bundle": str(destination), "bundle_sha256": hash_file(destination / MANIFEST)}))


def check_bundle(expected):
    if hash_file(MANIFEST) != expected:
        raise ContractError("Bundle manifest SHA-256 differs from the expected digest")
    bundle = load_config(MANIFEST)
    for name, digest in bundle["files"].items():
        if hash_file(verified_file(ROOT, name)) != digest:
            raise ContractError(f"Bundle file SHA-256 differs: {name}")
    return bundle


def check_model(config):
    model = Path(config["model_path"]).resolve(strict=True)
    if (model / "revision.txt").read_text().strip() != config["model_revision"]:
        raise ContractError("Pinned model revision marker differs")
    # Base hashes come from the pinned evaluation snapshot, including weights.
    baseline = load_config("evaluation/configs/baseline.json")
    for name, digest in baseline["checkpoint_hashes"].items():
        if hash_file(verified_file(model, name)) != digest:
            raise ContractError(f"Pinned model file differs: {name}")
    prepare_upstream(config["cua_checkout"], config["cua_revision"])


def check_checkpoint(path, identity, expected=None):
    for name in CHECKPOINT_FILES:
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise ContractError(f"Missing checkpoint file: {path / name}")
    digest = directory_hash(path)
    if expected is not None and digest != expected:
        raise ContractError("Checkpoint SHA-256 differs")
    if load_config(path / "g1-resume.json") != identity:
        raise ContractError("Checkpoint and segment recipe differ")
    return load_config(path / "trainer_state.json")["global_step"], digest


def check_segment(args):
    bundle = check_bundle(args.bundle_sha)
    path = verified_file(ROOT, args.config)
    if hash_file(path) != args.config_sha:
        raise ContractError("Segment config SHA-256 differs")
    config = validate_config(load_config(path))
    recipe = load_config(RECIPE)
    differences = {"run_id", "job_id", "output_dir", "budget_policy", "ledger_path",
                   "save_steps", "stop_after_step", "max_seconds"}
    if ({key: value for key, value in config.items() if key not in differences}
            != {key: value for key, value in recipe.items() if key not in differences}):
        raise ContractError("Segment changes fields outside the staged recipe")
    run_dir = Path("segments") / config["run_id"]
    if (path != ROOT / run_dir / "config.json" or config["job_id"] != config["run_id"]
            or config["output_dir"] != str(run_dir / "results")
            or config["ledger_path"] != str(run_dir / "ledger.jsonl")
            or config["budget_policy"] != str(run_dir / "budget-policy.json")
            or config["save_steps"] != 1):
        raise ContractError("Use the segment paths and per-update saves from the prepare command")
    output = Path(config["output_dir"]) / config["run_id"]
    if output.exists():
        raise FileExistsError(output)
    _, sidecar = accepted_inputs(config)
    identity = resume_identity(config, sidecar["export_hash"])
    if identity != bundle["identity"]:
        raise ContractError("Segment recipe or export differs from the staged identity")
    if args.mode == "resume":
        verified_file(ROOT, args.checkpoint / "g1-resume.json")
        step, _ = check_checkpoint(args.checkpoint, identity, args.checkpoint_sha)
        if type(step) is not int or not 0 < step < config["stop_after_step"]:
            raise ContractError("Resume checkpoint must precede the segment target")
    check_model(config)
    return config, output, identity


def prepare(args):
    check_bundle(args.bundle_sha)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ContractError("Use letters, numbers, underscores or hyphens in your segment ID")
    if args.seconds <= 0 or not args.reservation_note.strip():
        raise ContractError("A positive time limit and reservation note are required")
    validate_config({**load_config(RECIPE), "stop_after_step": args.target, "max_seconds": args.seconds})
    run_dir = Path("segments") / args.run_id
    run_dir.parent.mkdir(exist_ok=True)
    run_dir.mkdir()
    subprocess.run([
        sys.executable, "scripts/nersc/prepare-pilot-config.py", str(RECIPE), str(EXPORT), str(run_dir),
        "--target", str(args.target), "--seconds", str(args.seconds),
        "--reservation-note", args.reservation_note,
    ], check=True)
    config_path = run_dir / "config.json"
    print(json.dumps({"config": str(config_path), "config_sha256": hash_file(config_path)}))


def run(args):
    if not environ.get("SLURM_JOB_ID"):
        raise ContractError("Execution requires an active Slurm allocation")
    image = environ.get("G1_PILOT_IMAGE_ID", "")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ContractError("Execution requires a recorded Podman image ID")
    config, output, identity = check_segment(args)
    require_reservation(config)
    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ContractError("Exactly one BF16 CUDA device is required")
    # Claim the segment once so simultaneous submissions cannot share an output.
    logs = Path(args.config).parent / "worker"
    logs.mkdir()
    write_json(logs / "execution.json", {
        "slurm_job_id": environ["SLURM_JOB_ID"], "image_id": image,
        "bundle_sha256": args.bundle_sha, "config_sha256": args.config_sha,
        "mode": args.mode, "parent_checkpoint_sha256": args.checkpoint_sha,
    })
    with (logs / "nvidia-smi.txt").open("x") as stream:
        subprocess.run(["nvidia-smi"], stdout=stream, check=True)
    with (logs / "packages.txt").open("x") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    subprocess.run([*TRAIN, "--config", str(args.config), "--check-processor",
                    "--report", str(logs / "preflight.json")], check=True)
    training = [*TRAIN, "--config", str(args.config), "--execute"]
    if args.mode == "resume":
        training += ["--resume-from", str(args.checkpoint)]
    with (logs / "gpu-metrics.csv").open("x") as stream:
        monitor = subprocess.Popen([
            "nvidia-smi", "--query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
            "--format=csv", "-l", "5",
        ], stdout=stream)
        try:
            subprocess.run(training, check=True)
        finally:
            monitor.terminate()
            monitor.wait()
    step = config["stop_after_step"]
    checkpoint = output / "checkpoints" / f"checkpoint-{step}"
    saved_step, digest = check_checkpoint(checkpoint, identity)
    if saved_step != step or load_config(output / "run.json")["status"] != "PASS":
        raise ContractError("The accepted segment did not reach the requested checkpoint")
    with (output / f"checkpoint-{step}.sha256").open("x") as proof:
        proof.write(digest + "\n")
    print(f"Verified resumable checkpoint: {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    staging.add_argument("recipe", type=Path)
    staging.add_argument("destination", type=Path)
    staging.add_argument("--eval-archive", type=Path, required=True)
    staging.add_argument("--merge-reference", type=Path, required=True)
    staging.add_argument("--warmup-ratio", type=float)
    prep = commands.add_parser("prepare")
    prep.add_argument("bundle_sha")
    prep.add_argument("run_id")
    prep.add_argument("--target", type=int, required=True)
    prep.add_argument("--seconds", type=int, required=True)
    prep.add_argument("--reservation-note", required=True)
    for name in ("check", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("bundle_sha")
        sub.add_argument("config", type=Path)
        sub.add_argument("config_sha")
        sub.add_argument("mode", choices=("fresh", "resume"))
        sub.add_argument("checkpoint", type=Path, nargs="?")
        sub.add_argument("checkpoint_sha", nargs="?")
    args = parser.parse_args()
    if args.command in ("check", "run") and (args.checkpoint is not None, args.checkpoint_sha is not None) != (
        args.mode == "resume", args.mode == "resume"
    ):
        parser.error("Resume requires both a checkpoint and SHA-256. Fresh takes neither.")
    try:
        if args.command == "stage":
            stage(args)
        else:
            chdir(ROOT)
            if args.command == "prepare":
                prepare(args)
            elif args.command == "check":
                config, _, identity = check_segment(args)
                print(json.dumps({"status": "PASS", "config_hash": hash_config(config), "identity": identity}))
            else:
                run(args)
    except (ContractError, OSError, subprocess.CalledProcessError, KeyError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
