# General LoRA SFT execution protocol

Active requirements: `docs/specs/G1_Codex_Project_Spec_2026-11-01.md`. Source evidence: `G1_SOURCE_AUDIT.md`; evaluation caveats: `G1_EVAL_PROTOCOL.md`. The existing official-OSWorld G0 release gate is historical and is not a prerequisite for this experiment.

## Data and reasoning

Use only `cua-lite/Lite.ScaleCUA@40c2acc496df283f175929313686255b2baa6869`, exact `desktop/use/train/desktop.use.train.gpt5_5/*`. `configs/data/scalecua-source.json` pins745 shard paths, byte sizes and SHA256. Staging all source shards requires64,189,206,240 bytes before images/export overhead. Do not substitute the similarly named ScaleCUA corpus or RL/Qwen-teacher shards.

`prepare_scalecua.py` verifies staged bytes, filters source exclusions and verifier reward>0.5, and checks the teacher. Seed42 ordering follows the upstream NumPy permutation convention. Selection is finalized only after complete-trajectory conversion succeeds; selected IDs, raw/image/export hashes, steps, reasoning counts, rejected candidates and source-pool completeness are recorded. A smoke drawn from one staged shard is explicitly a partial-pool diagnostic, not the final5K selection.

Primary protocol: `scalecua.reasoning.json` plus `renderer.paper-reasoning.json`: teacher reasoning included, student thinking enabled, latest image only, source1920×1080 and native processed1920×1088, full literal text history within the explicitly validated100-turn boundary. `paper-action-only` is a separately named condition. Unsupported combinations are rejected; no silent removal of reasoning, image shrinking or token truncation. The paper's44.8%/37.2% are external full-SFT references under their own protocol. The public action-only model card reports no measured score and uses different compact settings.

## First executable stages

Use the [SFT runbook](runbooks/sft.md#smoke-and-overfit) for export, preflight, and execution. The single-trajectory smoke reads `artifacts/real-cua-smoke-v2/`. The 20-trajectory reasoning overfit uses `configs/sft/real_cua_overfit_reasoning.json` and reads `artifacts/scalecua-reasoning-overfit/`. Both stages train from stored screenshots and actions.

The smoke runs one optimizer update on a real source trajectory. Retain finite loss and nonzero adapter gradients, full hybrid-attention and MLP adapter coverage, frozen vision and base weights, changed adapter weights, exact save/reload, and valid post-reload native action generation. Keep these same-task diagnostics separate from held-out benchmark results. Held-out evaluation and online RL also need a task environment.

## Main run contract

Before General: stage all745 source shards; choose a documented held-out task/family policy; resolve either historical332 identity or an explicitly qualified current328 alternative; run a short LoRA LR/held-out-loss pilot. The proposed1e-4 LR is not measured or approved by its presence in a config. The default General recipe cannot pass those checks merely by setting a trajectory count.

Prepare with `--stage general --output artifacts/real-cua-general`, explicit held-out manifest/family decision overrides as described by `prepare_scalecua.py --help`. Train using `configs/sft/real_cua_general.json` only after the inputs/pilot and bounded GPU authorization are established.

The retained Trainer/PEFT path uses r32/alpha64 across actual text full-attention, gated-delta and MLP linear projections; vision stays frozen. One complete trajectory is the microbatch unit. Turn graphs are processed sequentially, with assistant-token averaging inside each trajectory and trajectory averaging across an optimizer group. This explicit weighting is not asserted identical to the paper's unpublished loss weighting. Global batch32 trajectories,2 epochs, beta1=.9/beta2=.95,weight decay=.1,10%warmup and cosine LR floor are recorded. Keeping all5000 examples yields314 updates (two partial8-trajectory groups), which differs from the public card's312; no trajectories are silently dropped.

The initial implementation supports one visible CUDA device/process. It does not claim FSDP2/veRL/distributed training. LoRA LR, BF16 memory fit and throughput must be measured by the1/20/pilot stages. Exact consumed trajectory/turn/token/image counters and timing are recorded; provider receipts establish billed cost.

## Current external dependency

The inspected local host has16GiB RAM, no CUDA and no MPS. It cannot establish the requested4B BF16 update. No paid resource is provisioned or authorized. Before execution, provide a suitable CUDA host or prepare a concrete bounded rental with actual price, image/dependency pins, artifact destination, timeout and shutdown control. The old two-host KVM rental proposal is not required for the dataset-only SFT smoke.

After General succeeds, continue evaluation, domain adapter and GRPO in specification order; those remain unverified and are not represented as working by these commands.
