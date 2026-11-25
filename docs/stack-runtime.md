# W1 runtime: pinned implementation and verification

Status: **PARTIAL**. Portable code and native CUA-Lite/processor integration pass local checks. A real SGLang model response, official VM loop, evaluator execution, GPU throughput, and cloud cost remain **NOT_VERIFIED**. Fixture scores are not benchmark measurements.

## Selected path

`local checkpoint → standalone SGLang /generate → CUA-Lite Qwen3.5 agent → thin environment bridge → official DesktopEnv.reset/step/evaluate/close`.

The bridge uses the official task JSON and evaluator without replacing either. CUA-Lite owns the model prompt, screenshot processing, rolling history, XML parsing and canonical action conversion. `g1.runtime.run_task` returns one shared attempt record; W2 owns attempts.jsonl, retries, task selection and paired comparisons. The smoke CLI rejects final tasks.

| Component | Exact revision / version | Verification |
|---|---|---|
| Qwen/Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Local model config and real processor loaded; model weights not executed |
| CUA-Lite | `2af69268c0573f4c12aac391cc03125e6d5c7974` | Source checkout, native agent/parser/history/converter executed with fixture inference/environment |
| Official OSWorld | `044bc33901cb893808e3f91ebc9a17ed8e54b44c` | Source API inspected; real DesktopEnv requires cloud/Linux environment |
| SGLang | `8ba96460440c6f83ed523b33ed07b05e302ad690` (`0.5.6.post2`) | Upstream pin inspected; server not run |
| Upstream model stack | Transformers `5.3.0`, Torch `2.9.1` | Pins from CUA-Lite uv.lock; local processor integration tested |
| VM image | `happysixd/osworld-docker@sha256:0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9` | Digest from CUA-Lite Dockerfile; not downloaded/run |

CUA-Lite's built-in `osworld` image installs its packaging fork at `3b33421192da4de61abe52c8da5f7a8432633837`, whereas the project task/evaluator pin is the official revision above. The bridge calls that official checkout directly to prevent an evaluator-version mismatch. `lite.osworld` scores are never substituted. Omni and Harbor remain unnecessary for G0; no integration was added.

Sources: [CUA-Lite project dependencies](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/pyproject.toml), [native Qwen3.5 agent](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/lite/agents/models/qwen3_5/agent.py), [CUA-Lite OSWorld wrapper and conversion](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/lite/gym/envs/osworld/main.py), [official DesktopEnv](https://github.com/xlang-ai/OSWorld/blob/044bc33901cb893808e3f91ebc9a17ed8e54b44c/desktop_env/desktop_env.py).

## Host and GPU requirements

The native integration uses Python 3.12, matching CUA-Lite's declared `>=3.12,<3.13`. The official environment host requires Linux, working Docker, read/write KVM and TUN device access, and a provisioned official Ubuntu.qcow2. The upstream Docker provider defaults to **4 vCPUs, 4 GiB RAM and a 32 GiB guest disk per VM**. Host overhead, parallelism and VM asset storage require additional capacity. Disk SHA256 and the Docker image digest must be registered before execution. Neither provisioning nor model/VM downloads occur in the G1 runner.

SGLang runs on an independently prepared Linux/NVIDIA server. GPU VRAM, time to first token, image-history throughput and total episode cost are **NOT_MEASURED**; no GPU recommendation or affordability decision is inferred from parameter count. Provider, region, GPU price, runtime, storage, timeout and teardown must be priced and authorized under the W7 cloud contract before rental.

The official provider uses the local `happysixd/osworld-docker` tag. Preflight requires that tag's RepoDigests contain the pinned digest above, preventing its implicit pull-on-missing-image fallback. Set `environment.path_to_vm` to a provisioned local QCOW2 and `environment.vm_sha256` to its exact SHA256. The runner verifies that digest before execution. The shipped nulls intentionally block a real run until these inputs exist.

## Frozen runtime behavior

`configs/runtime/g0.json` defines the initial proposal: 30 model turns, 2 seconds of official post-action delay, 1920×1080 screen, 2048 generated tokens per turn, temperature 0, native thinking disabled, 100-turn text history with at most 4 screenshots and fold size 4. No separate loop detector is enabled. The exact config snapshot and canonical SHA256 travel with every attempt. W2 must accept/freeze these settings before comparisons.

Qwen's XML coordinates use the canonical **0–1000** space. The upstream converter maps `[500, 500]` to `(960, 540)` for a 1920×1080 screen. G1 does not reimplement the model grammar or coordinate scaling. Ingress rejects malformed/unsupported actions as `model_failure`. Reset, step or evaluator exceptions become `environment_error`; server/dependency/teardown failures become `infrastructure_error`. A measured reward of zero remains `completed` with `success=false`.

Every terminal action or step cap calls the official evaluator. `terminate(status=failure)` maps to official `FAIL`; other finishes map to `DONE`. Native internal final markers are passed through the upstream canonical validation. A parse-failure final remains a model failure even if the evaluator can return a number. Native OSWorld setup retries remain part of the pinned evaluator implementation and are logged; G1 does not add hidden inference retries or task retries.

## Reproduction

Run from the project root. Source-only checkout commands do not install dependencies or download VM assets:

```bash
git clone https://github.com/cua-lite/cua-lite.git .upstream/cua-lite
git -C .upstream/cua-lite checkout 2af69268c0573f4c12aac391cc03125e6d5c7974
git clone https://github.com/xlang-ai/OSWorld.git .upstream/OSWorld
git -C .upstream/OSWorld checkout 044bc33901cb893808e3f91ebc9a17ed8e54b44c
.venv/bin/python scripts/doctor.py --config configs/runtime/g0.json
.venv/bin/python -m pytest tests/runtime -q
```

Doctor is read-only except an optional new `--output` report. It does not connect to an inference endpoint, boot a VM or allocate a GPU. `--verify-weights` hashes all checkpoint and VM bytes; without it the doctor checks presence but does not claim weight integrity. Execution always verifies them. Exact file hashes are stored in preflight.json.

For a prepared, authorized cloud host, use the pinned CUA-Lite lock for the model server dependencies and the pinned official OSWorld requirements for the environment. These may be separate processes/environments; the runtime client environment needs the official evaluator dependencies because its DesktopEnv runs there. A full combined Linux dependency resolution remains **NOT_VERIFIED**. Do not replace missing official evaluator dependencies with stubs.

Start SGLang with the merged/local checkpoint, for example:

```bash
python -m sglang.launch_server --model-path /artifacts/Qwen3.5-4B --host 127.0.0.1 --port 30000
```

Record the exact server command and resolved settings in the cloud run record. Set `server.served_checkpoint_path` to the exact `/get_model_info` model_path and `model.checkpoint_path` to the local identical checkpoint. The client refuses mismatched model identity. An external endpoint additionally requires `server.authorization_ref`; credentials, if needed, come from the named `server.credential_env` environment variable and are never serialized.

The independent development task `data/dev_tasks/g0_note.json` is versioned by its content SHA256 and explicitly reviewed in the task manifest. Its source is `g1://development`, its task_path is contained within `environment.development_task_root`, and it is forbidden from the final split. This permits feasibility checks without reassigning official final tasks.

After the cloud inputs are populated:

```bash
python scripts/smoke.py --config configs/runtime/g0.json \
  --tasks data/manifests/tasks.jsonl --task-id g1-dev-note-20261026 \
  --run-id g0-real-smoke-001 --seed 20261025
```

This command is executable only after preflight passes. Exit 0 means the real loop/evaluator completed; task success is reported separately. Failed prerequisites exit 2. Execution failure exits 1. A local invocation of the smoke command was stopped by preflight before VM/inference execution. No live cloud command above has been run in this workspace.

## G0 compatibility commands

Run from the repository root using the local Python environment:

```bash
.venv/bin/python scripts/budget.py summary
.venv/bin/python scripts/eval.py validate-splits --tasks data/manifests/tasks.jsonl
.venv/bin/python scripts/doctor.py --config configs/runtime/g0.json
.venv/bin/python scripts/prepare_compatibility.py --output artifacts/g0-compatibility
.venv/bin/python scripts/train_sft.py --config configs/sft/g0.json
.venv/bin/python scripts/check_g0.py
```

`prepare_compatibility.py` requires a new output directory. The generated traces and adapters are for synthetic G0 optimizer diagnostics. See the [original specification](../G1_SPEC.md), [progress](status.md), and [verification report](../reports/implementation.md).

## Evidence and teardown

Each attempt stores config/task/preflight snapshots, reset details and screenshot, per-turn exact prompts and ordered image files, raw SGLang response, parsed actions, step timings, native LiteSample with ordered PNG references, evaluator reward, redacted environment log, attempt record and teardown outcome. Unknown token counts stay null. Fixture integration records explicitly use `execution_mode=fixture`; only the production entry point uses `real`.

`environment-resource.json` records the owned Docker container ID for operator recovery. The runner closes the environment in finally paths. A surrounding authorized cloud job must also enforce its wall-clock timeout and stop its own VM/GPU resources; killing Python with SIGKILL cannot run its finally block. If recovery is necessary, remove **only the container ID from that attempt's resource record**, then stop the separately rented host using its provider-specific teardown command. No broad container cleanup is used.

Raw benchmark artifacts may contain task content and should be reviewed before publication. Credential field guards plus known-environment-secret text redaction reduce accidental exposure; they do not prove arbitrary screenshots or arbitrary model text are secret-free.
