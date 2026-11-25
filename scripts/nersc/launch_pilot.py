"""Transfer a verified pilot bundle and submit its first Perlmutter segment."""
import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1.contracts import ContractError, hash_file, load_config
from manifest_pilot import verified_file


# Create a unique stage directory on the login node before transferring data.
PREPARE_DIRECTORY = """set -euo pipefail
stage=$1
model=$2
cua=$3
python=$4
image_ref=$5
test -r "$model/revision.txt"
test -d "$cua/.git" || test -f "$cua/.git"
command -v "$python" >/dev/null
command -v sbatch >/dev/null
image=$(podman-hpc image inspect --format '{{.Id}}' "$image_ref")
[[ $image =~ ^sha256:[a-f0-9]{64}$ ]]
mkdir -- "$stage"
"""

SUBMIT_FIRST_SEGMENT = """set -euo pipefail
stage=$1
bundle_sha=$2
account=$3
authorization=$4
model=$5
cua=$6
python=$7
image=$(podman-hpc image inspect --format '{{.Id}}' "$8")
[[ $image =~ ^sha256:[a-f0-9]{64}$ ]]
cd "$stage"
segment=$("$python" scripts/nersc/manifest_pilot.py prepare "$bundle_sha" step2 \\
  --target 2 --seconds 6600 --reservation-note="$authorization")
config_sha=$("$python" -c 'import json, sys; print(json.load(sys.stdin)["config_sha256"])' <<< "$segment")
job=$(sbatch --parsable --account="$account" --time=02:00:00 \\
  --output="$stage/segments/step2/slurm-%j.log" \\
  scripts/nersc/train-manifest-pilot.slurm "$stage" "$bundle_sha" \\
  segments/step2/config.json "$config_sha" "$image" "$model" "$cua" fresh)
printf 'Slurm job %s\nStage directory %s\n' "$job" "$stage"
printf '%s\n' "$job" > segments/step2/job-id
"""


def launch_config(path):
    config = load_config(path)
    required = ("bundle", "ssh_host", "stage_dir", "account", "authorization_ref",
                "model_dir", "cua_dir", "image_ref", "remote_python")
    missing = [key for key in required if not isinstance(config.get(key), str) or not config[key].strip()]
    if type(config.get("warmup_ratio")) not in (float, int):
        missing.append("warmup_ratio")
    if missing:
        raise ContractError("Fill in the launch settings: " + ", ".join(missing))
    for key in ("stage_dir", "model_dir", "cua_dir"):
        value = config[key]
        if not re.fullmatch(r"/[a-zA-Z0-9._/-]+", value) or ".." in PurePosixPath(value).parts:
            raise ContractError(f"{key} must be an absolute host path without spaces or '..'")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._@-]*", config["ssh_host"]):
        raise ContractError("ssh_host must be an SSH host or alias")
    if config["image_ref"].startswith("-"):
        raise ContractError("image_ref must be a Podman image ID or tag")
    return config


def verified_bundle(config):
    bundle = Path(config["bundle"]).resolve()
    receipt = load_config(Path(str(bundle) + ".receipt.json"))
    digest = receipt["bundle_sha256"]
    if hash_file(bundle / "bundle.json") != digest:
        raise ContractError("Bundle manifest differs from the independent receipt")
    manifest = load_config(bundle / "bundle.json")
    for name, expected in manifest["files"].items():
        if hash_file(verified_file(bundle, name)) != expected:
            raise ContractError(f"Bundle file differs: {name}")
    if load_config(bundle / "recipe.json")["warmup_ratio"] != config["warmup_ratio"]:
        raise ContractError("The bundle warmup does not match the confirmed launch setting")
    return bundle, digest, sorted({"bundle.json", *manifest["files"]})


def run_remote(host, script, *args):
    command = shlex.join(("bash", "-s", "--", *args))
    subprocess.run(["ssh", host, command], input=script, text=True, check=True)


def submit(config, bundle, digest, files):
    host, stage = config["ssh_host"], config["stage_dir"]
    model, cua = config["model_dir"], config["cua_dir"]
    python, image = config["remote_python"], config["image_ref"]
    run_remote(host, PREPARE_DIRECTORY, stage, model, cua, python, image)
    subprocess.run(
        ["rsync", "-a", "--from0", "--files-from=-", str(bundle) + "/", f"{host}:{stage}/"],
        input="\0".join(files) + "\0", text=True, check=True,
    )
    run_remote(host, SUBMIT_FIRST_SEGMENT, stage, digest, config["account"],
               config["authorization_ref"], model, cua, python, image)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Completed NERSC launch settings JSON")
    parser.add_argument("--check", action="store_true", help="Verify settings and local bundle only")
    args = parser.parse_args(argv)
    try:
        config = launch_config(args.config)
        bundle, digest, files = verified_bundle(config)
        if args.check:
            print(f"Verified {len(files)} bundle files ({digest})")
        else:
            submit(config, bundle, digest, files)
    except subprocess.CalledProcessError as exc:
        parser.exit(2, f"{parser.prog}: {exc.cmd[0]} exited with status {exc.returncode}\n")
    except (ContractError, OSError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
