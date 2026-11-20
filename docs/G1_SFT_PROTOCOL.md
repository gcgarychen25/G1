# General LoRA SFT execution protocol

Active requirements: `docs/specs/G1_Codex_Project_Spec_2026-11-01.md`. Source evidence: `G1_SOURCE_AUDIT.md`; evaluation caveats: `G1_EVAL_PROTOCOL.md`. The existing official-OSWorld G0 release gate is historical and is not a prerequisite for this experiment.

## Data and reasoning

Use only `cua-lite/Lite.ScaleCUA@40c2acc496df283f175929313686255b2baa6869`, exact `desktop/use/train/desktop.use.train.gpt5_5/*`. `configs/data/scalecua-source.json` pins745 shard paths, byte sizes and SHA256. Staging all source shards requires64,189,206,240 bytes before images/export overhead. Do not substitute the similarly named ScaleCUA corpus or RL/Qwen-teacher shards.

`prepare_scalecua.py` verifies staged bytes, filters source exclusions and verifier reward>0.5, and checks the teacher. Seed42 ordering follows the upstream NumPy permutation convention. Selection is finalized only after complete-trajectory conversion succeeds; selected IDs, raw/image/export hashes, steps, reasoning counts, rejected candidates and source-pool completeness are recorded. A smoke drawn from one staged shard is explicitly a partial-pool diagnostic, not the final5K selection.

Primary protocol: `scalecua.reasoning.json` plus `renderer.paper-reasoning.json`: teacher reasoning included, student thinking enabled, latest image only, source1920×1080 and native processed1920×1088, full literal text history within the explicitly validated100-turn boundary. `paper-action-only` is a separately named condition. Unsupported combinations are rejected; no silent removal of reasoning, image shrinking or token truncation. The paper's44.8%/37.2% are external full-SFT references under their own protocol. The public action-only model card reports no measured score and uses different compact settings.

## First executable stages

Use the existing isolated Python3.12 environment and pinned source/model directories. For a new installation use `uv sync --frozen --extra test --extra sft --extra data --extra native-check`. Run from project root. Stage the exact shard filenames from the catalog, preserving source pin and hashes; the first verified local shard is in `artifacts/source-audit-20261101/`.

```bash
.venv/bin/python scripts/prepare_scalecua.py \
  --config configs/data/scalecua.reasoning.json \
  --shard-root artifacts/source-audit-20261101 \
  --stage smoke --output artifacts/real-cua-smoke
.venv/bin/python scripts/train_sft.py --config configs/sft/real_cua_smoke.json
```

Outputs are immutable: use a new directory and update the corresponding training paths if an output already exists. The second command is preflight, not training. On an authorized BF16-capable CUDA host with an active W4 budget reservation:

```bash
.venv/bin/python scripts/train_sft.py --config configs/sft/real_cua_smoke.json --execute
```

This runs one optimizer update on one actual source trajectory and retains evidence for finite loss/nonzero LoRA gradients, full hybrid-attention+MLP adapter coverage, frozen vision/base weights, changed adapter weights, save/reload equality and postreload generation/native parsing. A failed generation is recorded as a failed acceptance check even if optimization succeeded. A genuine source trajectory is not a new project-collected environment rollout.

For20 trajectories, use the same preparation command with `--stage overfit --output artifacts/real-cua-overfit`, followed by `configs/sft/real_cua_overfit.json`. Preserve1/20 results even if main training cannot run. Neither first stage needs a running GUI environment; the public screenshots/actions provide the SFT inputs. Environment infrastructure is needed for later held-out evaluation/RL.

## Main run contract

Before General: stage all745 source shards; choose a documented held-out task/family policy; resolve either historical332 identity or an explicitly qualified current328 alternative; run a short LoRA LR/held-out-loss pilot. The proposed1e-4 LR is not measured or approved by its presence in a config. The default General recipe cannot pass those checks merely by setting a trajectory count.

Prepare with `--stage general --output artifacts/real-cua-general`, explicit held-out manifest/family decision overrides as described by `prepare_scalecua.py --help`. Train using `configs/sft/real_cua_general.json` only after the inputs/pilot and bounded GPU authorization are established.

The retained Trainer/PEFT path uses r32/alpha64 across actual text full-attention, gated-delta and MLP linear projections; vision stays frozen. One complete trajectory is the microbatch unit. Turn graphs are processed sequentially, with assistant-token averaging inside each trajectory and trajectory averaging across an optimizer group. This explicit weighting is not asserted identical to the paper's unpublished loss weighting. Global batch32 trajectories,2 epochs, beta1=.9/beta2=.95,weight decay=.1,10%warmup and cosine LR floor are recorded. Keeping all5000 examples yields314 updates (two partial8-trajectory groups), which differs from the public card's312; no trajectories are silently dropped.

The initial implementation supports one visible CUDA device/process. It does not claim FSDP2/veRL/distributed training. LoRA LR, BF16 memory fit and throughput must be measured by the1/20/pilot stages. Exact consumed trajectory/turn/token/image counters and timing are recorded; provider receipts establish billed cost.

## Current external dependency

The inspected local host has16GiB RAM, no CUDA and no MPS. It cannot establish the requested4B BF16 update. No paid resource is provisioned or authorized. Before execution, provide a suitable CUDA host or prepare a concrete bounded rental with actual price, image/dependency pins, artifact destination, timeout and shutdown control. The old two-host KVM rental proposal is not required for the dataset-only SFT smoke.

After General succeeds, continue evaluation, domain adapter and GRPO in specification order; those remain unverified and are not represented as working by these commands.
