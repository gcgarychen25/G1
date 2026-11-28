# Run the 50-trace reasoning LoRA pilot

Train on NERSC Perlmutter and compare the accepted step-7 adapter with the pinned base. Run local commands from the repository root and remote commands in the shell indicated. The [pilot handoff](../plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md) records the frozen recipe and acceptance criteria.

## Launch from your workstation

Restore the prepared bundle and its independently retained receipt under `artifacts/`, and authenticate your Perlmutter SSH alias. The [local setup guide](local-setup.md) creates the Python environment used below. The pinned model, CUA-Lite checkout, and [Podman-HPC image](../../scripts/nersc/Containerfile) must already be available on Perlmutter.

```bash
cp -n configs/cloud/nersc-pilot.example.json artifacts/nersc-launch.json
# Fill in artifacts/nersc-launch.json before launching.
.venv/bin/python scripts/nersc/launch_pilot.py artifacts/nersc-launch.json
```

| Setting | Value to enter |
|---|---|
| `bundle`, `warmup_ratio` | The launch template points to `artifacts/scalecua50-perlmutter-pilot-post-cleanup`. Use that path in an existing launch JSON and explicitly enter `0.1` if choosing the prepared recipe. The zero-warmup staging command is below. |
| `ssh_host`, `stage_dir` | Your Perlmutter SSH alias and a **new** absolute scratch directory under an existing parent |
| `account`, `authorization_ref` | The confirmed Slurm allocation and its authorization record |
| `model_dir`, `cua_dir` | Absolute paths to the pinned inputs on Perlmutter |
| `image_ref`, `remote_python` | A local Podman-HPC image ID or tag and Python available in a noninteractive SSH session |

Add `--check` to validate the settings, receipt, and bundle locally. A launch transfers the verified files and submits step 2. The launcher prints the Slurm job ID and saves it in `segments/step2/job-id` on Perlmutter. If a launch is interrupted, inspect the scratch directory and scheduler before retrying. Use the continuation commands below after step 2 passes.

## Train and retrieve the pilot

**1. Verify inputs locally.** Use the [local setup](local-setup.md) if this is a fresh checkout. The frozen inputs live under `artifacts/` and must be restored separately.

```bash
pilot=artifacts/scalecua50-five-domain-reasoning
audit_dir=$(mktemp -d)
.venv/bin/python scripts/audit_sft_chain.py \
  --export "$pilot/train.jsonl" --export-metadata "$pilot/train.jsonl.manifest.json" \
  --samples 348 --expect-one-image --output "$audit_dir/audit.json"
.venv/bin/python scripts/train_sft.py --check-processor \
  --config "$pilot/training-config.json" --report "$audit_dir/preflight.json"
```

The audit should pass all 348 samples. On a CPU host, expect the export, dependency, and processor checks to pass and the CUDA check to return exit code 2.

**2. Choose the bundle.** The prepared bundle carries the source recipe's `0.1` warmup ratio, which gives the first optimizer update zero learning rate. Confirm the choice before using it. For zero warmup, run the optional block and use the new bundle path in your launch settings.

<details>
<summary>Stage a new bundle with zero warmup</summary>

```bash
pilot=artifacts/scalecua50-five-domain-reasoning
bundle=artifacts/scalecua50-perlmutter-pilot-zero-warmup
bundle_json=$(.venv/bin/python scripts/nersc/manifest_pilot.py stage "$pilot/training-config.json" "$bundle" \
    --eval-archive artifacts/osworld-baseline-modal/heldout10 \
    --merge-reference artifacts/chrome-single-trace-overfit/live-eval/merge.py \
    --warmup-ratio 0.0) &&
  (set -o noclobber; printf '%s\n' "$bundle_json" > "$bundle.receipt.json")
```

</details>

For a manual launch, transfer the chosen bundle yourself. When using the workstation launcher, use its stage directory and skip this transfer.

```bash
bundle=artifacts/scalecua50-perlmutter-pilot-post-cleanup  # Use the chosen bundle.
remote_host='<Perlmutter SSH alias>'
stage_dir='<new absolute directory on Perlmutter scratch>'
bundle_sha=$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["bundle_sha256"])' \
  "$bundle.receipt.json")
rsync -a "$bundle/" "$remote_host:$stage_dir/"
printf 'stage_dir=%s\nbundle_sha=%s\n' "$stage_dir" "$bundle_sha"
ssh "$remote_host"
```

**3. Set up inspection and continuation on Perlmutter.** Open a Bash shell with Python 3.12. Set the values from your launch JSON or manual transfer.

```bash
stage_dir='<absolute path from transfer>'
bundle_sha='<SHA-256 from the independent receipt>'
account='<approved Slurm allocation>'
authorization_ref='<approved allocation record>'
model_dir='<absolute path to pinned Qwen3.5-4B>'
cua_dir='<absolute path to pinned CUA-Lite checkout>'
image_ref='<local Podman-HPC image or tag>'
cd "$stage_dir"
image_id=$(podman-hpc image inspect --format '{{.Id}}' "$image_ref")

prepare_segment() {
  python scripts/nersc/manifest_pilot.py prepare "$bundle_sha" "$1" \
    --target "$2" --seconds "$3" --reservation-note "$authorization_ref"
}

submit_segment() {
  local name="$1" config_json="$2" walltime="$3" config_sha
  shift 3
  config_sha=$(python -c 'import json, sys; print(json.load(sys.stdin)["config_sha256"])' \
    <<< "$config_json") || return
  sbatch --parsable --account "$account" --time "$walltime" \
    --output "$stage_dir/segments/$name/slurm-%j.log" \
    scripts/nersc/train-manifest-pilot.slurm "$stage_dir" "$bundle_sha" \
    "segments/$name/config.json" "$config_sha" "$image_id" "$model_dir" "$cua_dir" "$@"
}

inspect_segment() {
  local name="$1" job="$2" run="segments/$1/results/$1"
  sacct -j "${job%%;*}" --format=JobID,State,Elapsed,ExitCode
  cat "$run/run.json" "$run/compatibility.json"
  tail -n 5 "segments/$name/worker/gpu-metrics.csv"
}
```

If you launched from your workstation, load the saved job ID in this shell.

```bash
job2=$(cat segments/step2/job-id)
```

After a manual transfer, use this block to start the first segment.

```bash
step2=$(prepare_segment step2 2 6600) &&
  job2=$(submit_segment step2 "$step2" 02:00:00 fresh) &&
  printf 'step 2 job %s\n' "$job2"
```

**4. Check each segment before resuming.** After the job finishes, inspect its state, acceptance report, and memory use. The planned boundaries are **2 → 4 → 7**. Re-estimate throughput after step 2 and keep all attempts within the [six GPU-hour cap](../plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md#5-train-and-resume-within-six-gpu-hours).

```bash
inspect_segment step2 "$job2"
```

Start step 4 once step 2 passes and the remaining estimate fits.

```bash
parent=segments/step2/results/step2
parent_sha=$(cat "$parent/checkpoint-2.sha256") &&
  step4=$(prepare_segment step4 4 6600) &&
  job4=$(submit_segment step4 "$step4" 02:00:00 resume "$parent/checkpoints/checkpoint-2" "$parent_sha") &&
  printf 'step 4 job %s\n' "$job4"
```

When step 4 finishes, run `inspect_segment step4 "$job4"`. Start step 7 if step 4 passes and the final segment fits the remaining time.

```bash
parent=segments/step4/results/step4
parent_sha=$(cat "$parent/checkpoint-4.sha256") &&
  step7=$(prepare_segment step7 7 6600) &&
  job7=$(submit_segment step7 "$step7" 02:00:00 resume "$parent/checkpoints/checkpoint-4" "$parent_sha") &&
  printf 'step 7 job %s\n' "$job7"
```

**5. Retrieve and verify step 7.** Run `inspect_segment step7 "$job7"` when the job finishes. After acceptance, return to the local repository root. Set `remote_host` and `stage_dir` from the transfer block if using a new shell.

```bash
out=$(mktemp -d artifacts/scalecua50-perlmutter-results.XXXXXX)
mkdir -p "$out/segments"
rsync -a --exclude='checkpoints/' "$remote_host:$stage_dir/segments/" "$out/segments/"
final=segments/step7/results/step7
mkdir -p "$out/$final/checkpoints"
rsync -a "$remote_host:$stage_dir/$final/checkpoints/checkpoint-7/" "$out/$final/checkpoints/checkpoint-7/"
.venv/bin/python - "$out/$final" <<'PY'
from pathlib import Path
import sys
from g1.contracts import load_config
from g1.training.runner import directory_hash

run = Path(sys.argv[1])
record = load_config(run / "run.json")
assert record["status"] == "PASS"
assert directory_hash(run / "adapter") == record["checkpoint_hash"]
assert directory_hash(run / "checkpoints/checkpoint-7") == (run / "checkpoint-7.sha256").read_text().strip()
print(f"Verified step-7 trainer state and adapter in {run}")
PY
```

## Ten-task evaluation

The planned live comparison uses Modal. The archived launcher at `artifacts/osworld-baseline-modal/heldout10/launch.py` shows the two-sandbox setup. A CPU VM runs the Lite.OSWorld Docker desktops and verifiers. A separate GPU sandbox serves the selected model with SGLang. Use the chosen bundle's `evaluation/` snapshot to prepare the matched thinking-enabled base and adapter arms. The archive's launcher and results describe the earlier thinking-off baseline. The live step-7 Modal comparison still needs its run-specific launch configuration. The commands below cover offline scoring replay and a prepared single-host evaluation.

Reproduce the **archived scoring result locally** from the frozen ten-task baseline traces. The old baseline used thinking off. This replay exercises scoring with stored verifier outputs.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory

archive = Path("artifacts/osworld-baseline-modal/heldout10")
results = archive / "results"
identity = json.loads((results / "identity.json").read_text())
tasks = json.loads((results / "tasks.json").read_text())
score = runpy.run_path(str(archive / "baseline.py"))["summarize"]
with TemporaryDirectory() as directory:
    replay = Path(directory)
    for repeat in range(1, identity["repeats"] + 1):
        relative = Path(f"pass-{repeat}/summary.json")
        (replay / relative).parent.mkdir()
        shutil.copy2(results / relative, replay / relative)
    report = score(replay, tasks, identity["task_ids"], identity["repeats"])
    assert (replay / "per-task.csv").read_bytes() == (results / "per-task.csv").read_bytes()
    print(json.dumps(report, indent=2))
PY
```

<details>
<summary>Run a live comparison on a prepared single CUDA/Docker host</summary>

Use a prepared Linux CUDA/Docker host with the pinned CUA environment and Lite.OSWorld task catalog. Restore the chosen pilot bundle, accepted step-7 outputs, and base checkpoint. Use the repository's Python environment for the BF16 merge and the CUA environment for the benchmark runner. The host needs enough RAM to merge the full base checkpoint.

```bash
bundle='<absolute path to the chosen pilot bundle>'
step7_run='<absolute path to the retrieved step-7 run>'
cua_dir='<pinned CUA checkout with dependencies and task catalog>'
base_model='<verified base model directory>'
eval_out=$(mktemp -d artifacts/scalecua50-evaluation.XXXXXX)
eval_out=$(cd "$eval_out" && pwd -P)
eval_python="$cua_dir/.venv/bin/python"

.venv/bin/python - "$bundle/evaluation" "$step7_run" "$base_model" "$eval_out" <<'PY'
from pathlib import Path
import shutil
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from g1.contracts import hash_file, load_config, write_json
from g1.training.runner import directory_hash

snapshot, run, base, out = map(Path, sys.argv[1:])
protocol = load_config(snapshot / "configs/baseline.json")
record = load_config(run / "run.json")
assert protocol["enable_thinking"] is True
assert record["status"] == "PASS" and record["optimizer_steps"] == 7
assert directory_hash(run / "adapter") == record["checkpoint_hash"]
assert (base / "revision.txt").read_text().strip() == protocol["model_revision"]
for name, expected in protocol["checkpoint_hashes"].items():
    assert hash_file(base / name) == expected, name

merged = out / "merged-model"
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
PeftModel.from_pretrained(model, run / "adapter").merge_and_unload(safe_merge=True).save_pretrained(
    merged, safe_serialization=True
)
AutoProcessor.from_pretrained(base, local_files_only=True).save_pretrained(merged)
shutil.copy2(base / "revision.txt", merged / "revision.txt")
merged_hashes = {
    path.name: hash_file(path)
    for path in merged.iterdir() if path.is_file() and path.name != "revision.txt"
}
shutil.copytree(snapshot, out / "base-runner")
shutil.copytree(snapshot, out / "adapter-runner")
write_json(
    out / "adapter-runner/configs/baseline.json",
    {**protocol, "checkpoint_hashes": merged_hashes},
    overwrite=True,
)
write_json(out / "merge.json", {
    "base_revision": protocol["model_revision"], "adapter_hash": record["checkpoint_hash"],
    "merge_dtype": "bfloat16", "merged_files": merged_hashes,
})
PY
```

Plan both arms to verify the catalog, model hashes, and generated rollout commands.

```bash
"$eval_python" "$eval_out/base-runner/baseline.py" --stage heldout10 \
  --cua "$cua_dir" --model "$base_model" --output "$eval_out/base-plan" --plan
"$eval_python" "$eval_out/adapter-runner/baseline.py" --stage heldout10 \
  --cua "$cua_dir" --model "$eval_out/merged-model" --output "$eval_out/adapter-plan" --plan
```

After both plans pass, run the arms sequentially on the evaluation host.

```bash
"$eval_python" "$eval_out/base-runner/baseline.py" --stage heldout10 \
  --cua "$cua_dir" --model "$base_model" --output "$eval_out/base"
"$eval_python" "$eval_out/adapter-runner/baseline.py" --stage heldout10 \
  --cua "$cua_dir" --model "$eval_out/merged-model" --output "$eval_out/adapter"
```

Keep both `report.json` and `per-task.csv` files. Follow the [evaluation handoff](../plans/2026-11-21-scalecua50-reasoning-pilot-handoff.md#6-compare-the-preselected-step-7-with-the-base) for matched scoring, the Tetris sensitivity check, and resource teardown. The pilot still awaits its first live comparison.

</details>
