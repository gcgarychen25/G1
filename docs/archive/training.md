# G0 SFT compatibility path

The initial recipe is implemented in `g1/training/` using Transformers Trainer and PEFT LoRA. It is a fallback integration, not a verified 4B training result. No GPU training or benchmark improvement has been measured.

## Backend decision and pins

The inspected [CUA-Lite SFT launcher](https://github.com/cua-lite/cua-lite/blob/2af69268c0573f4c12aac391cc03125e6d5c7974/scripts/train/run_sft.sh) uses Slime/Megatron and exposes no LoRA switch. We retain CUA-Lite's native Qwen3.5 rendering/export boundary and use the spec's proposed Transformers/PEFT fallback for the small adapter experiment. This decision avoids assuming that the upstream full-training recipe is already a validated LoRA recipe.

- Base: `Qwen/Qwen3.5-4B`, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- CUA-Lite: `2af69268c0573f4c12aac391cc03125e6d5c7974`.
- Transformers `5.3.0` and Torch `2.9.1` match the inspected upstream lock.
- PEFT `0.18.1`, Accelerate `1.12.0`, Torchvision `0.24.1`, Pillow `12.0.0` are pinned in the project extras/lock.
- Actual local processor loading and Trainer/PEFT imports were exercised. Cloud CUDA execution, serving the adapter, and model-quality effects remain `NOT_VERIFIED`.

## Data and loss

The default G0 recipe now points to `artifacts/g0-compatibility/`: two explicitly synthetic geometric image/action diagnostics produced by `scripts/prepare_compatibility.py` through the real native adapter and processor. Their sidecar has `accepted=false`, `synthetic_input=true`, and `training_eligible=false`. Only `mode=compatibility` permits these inputs. The resulting run and adapter carry `eligible_for_candidate=false`; they test actual CUDA optimization/reload, not data quality or task gains. They may precede protocol freeze. This removes the circular requirement to finish G1's real corpus before testing G0's trainer compatibility.

For S0, the input is W3's accepted model-ready JSONL plus `<output>.manifest.json`. Every row contains the upstream-rendered prompt and assistant response, ordered image paths, and image hashes. Training checks the accepted sidecar, exact export bytes, processor revision, counts, and each image hash. Synthetic diagnostics are rejected in S0.

The microbatch size is one. Effective batch size uses gradient accumulation. The collator processes the prompt and full continuation with identical images, requires an exact token prefix, masks every prompt label with `-100`, and supervises only the assistant continuation. It compares both image grids and processed pixels. Overlength samples are rejected; they must be re-exported with a smaller history instead of silently cutting images or targets.

LoRA targets explicit linear projections in the text backbone, excluding vision modules. Gradient checkpointing uses the non-reentrant implementation. The runner records loss, learning rate, supervised tokens processed, visual inputs, optimizer steps, GPU memory, elapsed time, nonzero finite gradients, changed adapter weights, and a saved-adapter reload equality check. Processed token/image counts may include dataloader prefetch, so they are not presented as exact optimizer-consumed totals.

## Commands

Run commands from the repository root:

```bash
uv sync --frozen --extra test --extra sft --extra data --extra native-check
uv run --no-sync python scripts/prepare_compatibility.py --output artifacts/g0-compatibility
uv run --no-sync python scripts/train_sft.py --config configs/sft/g0.json
```

Preflight is the default and returns exit code 2 when accepted data or CUDA dependencies are unavailable. `--check-processor` additionally encodes an actual accepted example. It may fetch the pinned public processor if not cached; it makes no paid model call.

On an already provisioned, bounded and authorized cloud host, after W7 records the W4 reservation:

```bash
python scripts/train_sft.py --config configs/sft/g0.json --execute
```

The G0 recipe uses two optimizer steps. It is a compatibility probe. A later `mode: s0` configuration additionally requires an accepted G0 record with the same protocol hash. No default command provisions resources or contacts a paid API.

## Resume and shutdown

Resume from `results/<previous-run>/checkpoints/checkpoint-N`, using a new run ID and job reservation but identical model/data/training recipe. The runner requires optimizer, scheduler, and Trainer state; the final `adapter/` export alone is not resumable training state.

```bash
python scripts/train_sft.py --config configs/sft/resume.json --execute \
  --resume-from results/previous-run/checkpoints/checkpoint-1
```

The new run records the parent checkpoint hash. The callback checks `max_seconds` at optimizer-step boundaries and saves a partial adapter if execution raises. It cannot bound a hung kernel, preprocessing, or model loading. The cloud batch must therefore also enforce an external wall timeout and provider teardown, including CPU/VM/storage costs. A trainer process ending does not itself stop cloud billing.

Prepare the provider/region, image digest, GPU/VM requirements, command, staged data, quote, maximum spend, timeout, output destination, teardown and resume plan before asking to authorize a paid batch. Those facts are not available in this repository yet; no executable provider-specific launch is represented as ready.
