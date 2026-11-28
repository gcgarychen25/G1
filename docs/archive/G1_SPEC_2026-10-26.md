> **Superseded 2026-11-01:** The active specification is [the November1 project spec](docs/specs/G1_Codex_Project_Spec_2026-11-01.md). This file preserves the earlier plan and evidence. See [current gap analysis](docs/G1_GAP_ANALYSIS.md) and [run log](docs/G1_RUN_LOG.md).

# G1 — Model and Project Specification

Version: 0.7 · Updated 2026-10-26 · Status: local G0 implementation verified; real G0 acceptance BLOCKED; no benchmark or training results asserted.

## Implementation progress — 2026-10-26

The initial G0 code implementation and local integration checks are complete. **G0 itself is not complete:** it requires a real served-model/official-VM loop, a real CUDA optimizer/reload check, and measured affordable evaluation. Subagents implemented W1/W2/W3/W7; the coordinator implemented W4 and consolidated the interfaces. Account-usage interruptions were resumed and saved code was verified together.

| Workstream | Implemented and verified locally | Remaining real acceptance |
|---|---|---|
| W7 — Contracts/budget | Validated schemas, canonical hashes, immutable artifact writers, budget reservation/settlement CLI, dependency lock and evidence-based G0 checker. | Reconcile cloud receipts, measured costs and real run evidence. |
| W1 — Runtime | Native CUA Qwen agent/SGLang client, official OSWorld bridge, preflight, failure traces and independent development-task support. Native two-turn processor/parser/history/action integration passed with fixture server/VM responses. Both model weight shards were hashed. | Real model response, official VM/evaluator execution, realistic-history throughput and teardown. |
| W2 — Evaluation | Pinned task importer, conservative lineage separation, stratified subset selection, retries, all-scheduled metrics, paired bootstrap, freeze/cost and report scripts. | Measured affordability, frozen scope, baseline and final evaluation. |
| W3 — Data | Provenance/image/action checks, deterministic native mixed-data export, JSON/JSONL/parquet loading and real processor-to-training-collator integration. | Accept a real audited training corpus for S0. |
| W4 — Training | LoRA Trainer, assistant-only masking, image hashes/alignment, resume, training/reload evidence and synthetic compatibility preparation. Real Trainer/PEFT/processor imports passed. | Real CUDA optimization, nonzero gradients, changed weights and saved-adapter reload. |
| W5 / W6 | Deferred conditional extensions. | Not started; do not block core G0 work. |

**Verification:** `G1_RUN_NATIVE_TESTS=1 .venv/bin/python -m pytest -q` → **151 passed**. All ten CLI help commands and Python compilation passed. [Machine-readable verification](results/local-verification-20261026-final/verification.json) records the tested source/config hashes; [implementation report](reports/implementation.md) distinguishes tests from experimental evidence. Native fixture tests do not establish real model, VM or CUDA execution.

**Tasks:** all **369 official OSWorld tasks** remain final-reserved, with verified JSON hashes and one deliberately broad protected source family. This is conservative source separation, not recovered genealogy or proof of absent external ancestry. One independently authored development task was added, yielding **370 manifest entries**. See [lineage review](docs/lineage-review.md). No model outcomes were inspected and no final subset has been frozen.

**G0 training diagnostic:** `scripts/prepare_compatibility.py` produced two explicitly synthetic image/action examples through the actual CUA renderer and Qwen processor. Their metadata is `accepted=false`, `synthetic_input=true`, `training_eligible=false`; only compatibility mode may consume them. The resulting compatibility adapter is ineligible for S0/candidate release. This permits testing the CUDA stack before approving G1's real corpus without claiming synthetic diagnostics are audited demonstrations.

**Pinned inputs:** Qwen3.5-4B `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`; CUA-Lite `2af69268c0573f4c12aac391cc03125e6d5c7974`; official OSWorld `044bc33901cb893808e3f91ebc9a17ed8e54b44c`. Local Python 3.12 uses Transformers 5.3.0, Torch 2.9.1, Torchvision 0.24.1 and PEFT 0.18.1. See [stack](docs/stack.md); full Linux server/evaluator compatibility remains unverified.

**Budget/results:** **$0 actual spend**, **$0 outstanding reservations**, **$100 protected evaluation reserve**. B and F remain **NOT_MEASURED**; protocol remains **DRAFT**. [Generated G0 acceptance](release/g0.json) is `accepted=false`, with missing real smoke, real training compatibility, measured profile and frozen protocol recorded explicitly. The local smoke stopped at preflight before model/VM execution, retaining the failed-prerequisite artifact.

**Rental proposal:** [six-hour feasibility proposal](docs/cloud-options.md), **$28.50 maximum planning envelope**, using a separate RunPod A100 80GB and AWS KVM-capable host. This is not paid-job authorization or a launch-ready quote. Exact account-visible prices/capacity, GPU image/AMI pins, QCOW2 staging, provider watchdog and resource deletion must be resolved before a bounded approval request. No AWS/RunPod CLI/account configuration was available locally during verification.

**Next steps:** obtain account access for read-only quote/capacity checks; complete the immutable cloud command/timeout/teardown bundle; authorize/reserve the bounded batch; execute smoke and actual CUDA compatibility; measure realistic histories and freeze affordable full/50-task scope; regenerate G0 acceptance. G1–G4 experimental gates remain unstarted.

## Delegation entry point

Start with [the agent execution contract](docs/DELEGATION.md). Dispatch [W7 coordinator](docs/workstreams/W7.md) first, then [W1 environment](docs/workstreams/W1.md), [W2 evaluation](docs/workstreams/W2.md), and [W3 data](docs/workstreams/W3.md) in parallel within their file ownership. [W4 training](docs/workstreams/W4.md) follows accepted inputs. [W5 refinement](docs/workstreams/W5.md) and [W6 deployment](docs/workstreams/W6.md) are conditional extensions. Assignment files define concrete paths, ordered tasks, and acceptance checks. No agent is launched by this document.

## Level 1 — Objective and final outcome

**Train G1, a 4B vision-language computer-use model initialized from `Qwen/Qwen3.5-4B`, on cloud GPUs to maximize held-out computer-use task success on OSWorld-Verified, with a stretch target of doubling the starting 4B checkpoint’s success rate, within a $300 total compute/API budget.**

Training runs on rented Linux/NVIDIA infrastructure; local training is not required. Local deployment remains a secondary follow-up and must not consume the budget reserved for training and evaluation.

### 1.1 Scorecard

| Item | Concrete definition |
|---|---|
| Model name | **G1** — the post-trained 4B computer-use model produced by this project. |
| Starting checkpoint | `Qwen/Qwen3.5-4B`, exact revision pinned before runs; baseline results refer to this unmodified checkpoint. |
| Primary benchmark | OSWorld-Verified, pinned task/evaluator revision. Use its official environment for primary claims. |
| Starting score B | Measure the original 4B checkpoint under the project's frozen harness and inference budget. Currently **NOT_MEASURED**. |
| Final score F | Measure the selected trained checkpoint on the same final task IDs and settings. Currently **NOT_MEASURED**. |
| Main objective | Maximize F under the spending cap; report F − B in percentage points and F / B when B > 0. |
| Stretch target | F ≥ 2B when 0 < B ≤ 50%. Example only: 15% → 30%, a +15 percentage-point gain. This is a target, not a forecast. If B = 0 or B > 50%, doubling is uninformative or impossible; use absolute improvement. |
| Larger-model reference | Qwen3.8-27B: official model card reports **84.3% OSWorld-Verified**. External context only; not reproduced and not assumed comparable to our harness/subset. |
| Optional nearer-size reference | Select one supported 8B/9B model only if a comparable published result or affordable matched run is available. Exact model/score remains **TO_VERIFY**; do not infer a model ID. |

### 1.2 Budget-aware evaluation scope

Prefer the complete benchmark. During G0, estimate full baseline-plus-final evaluation costs. If that does not fit, preregister an application-stratified, seed-fixed **50-task OSWorld-Verified subset** before inspecting model outcomes. Report it explicitly as a subset study, never a full-benchmark score. If even this cannot fit, report the scope as blocked and propose a revised protocol before training; do not silently reduce the task set.

Use separate development tasks to choose recipes/checkpoints. The evaluation owner runs the baseline and frozen candidate on the final set without feeding final-task failure details into development. A small observed improvement may remain statistically inconclusive; report uncertainty rather than promising significance.

### 1.3 Deliverable and training boundary

Deliver the trained G1 checkpoint/adapters, audited training manifests, runnable cloud training/evaluation configurations, and a report containing **baseline → trained score → gain → cost → limitations**.

Train on separate computer-use demonstrations and training environments to improve benchmark performance. **Do not train on final benchmark tasks, their solutions, rollouts, or derived variants.** Lite.OSWorld may support development, but its scores do not substitute for OSWorld-Verified scores.

Initial spending envelopes: $30 feasibility, $140 SFT/data experiments, $100 baseline/final evaluation, $30 contingency. These are planning caps, not price estimates. Prefer audited existing demonstrations; new teacher collection and RL require a measured budget case. Record any reallocation before spending.

Sources checked 2026-10-25: [official OSWorld repository](https://github.com/xlang-ai/OSWorld), [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B), [CUA-Lite](https://cua-lite.github.io/). No project benchmark scores have been measured.

## Level 2 — Success contract

| Dimension | Required evidence |
|---|---|
| Capability | Improved held-out task completion over the starting checkpoint, with paired task results and uncertainty; otherwise report improvement as unproven. |
| Attribution | Controlled comparisons isolate the major retained training interventions from harness changes and extra inference budget. |
| Multimodality | Grounding and visual-history diagnostics explain relevant gains or failures; check regressions in general visual ability. |
| Deployment (secondary) | Preserve an exportable checkpoint and document a local inference path. Real local execution/quantization validation is a follow-up, separately labeled if not run. |
| Reproducibility | Pinned code/model/data revisions, split manifests, runnable commands, checkpoints, and trace-linked results. |
| Cost | Cumulative compute/API spend stays below $300, including failed runs and evaluation. |

Freeze full-benchmark versus 50-task-subset scope, inference limits, repeat count, uncertainty method, and operational exclusions at G0. Report all exclusions. The 2× stretch target is fixed above; no target or scope changes based on final-test outcomes.

### 2.1 Framework stack and ownership

The following is the proposed stack, not a claim of tested interoperability. Pin versions after G0 compatibility checks. Under $300, prioritize the shortest working training/evaluation path over integrating every framework.

| Layer | Framework / role | Decision and owner |
|---|---|---|
| Benchmark and reward | **Official OSWorld-Verified** environment and evaluators. | Required; W1/W2 preserve task initialization, actions, termination, and scoring semantics. |
| CUA harness and data | **CUA-Lite** for model-specific agent scaffolding, rollout collection, `LiteSample` data, and SFT export/training entry points. | Core integration path; W1/W3/W4 verify exact Qwen3.5-4B support and the upstream training backend. |
| Model serving | **SGLang** as the preferred standalone rollout/evaluation server; **vLLM** when required by the validated training integration. | W1 validates image-plus-history inference, action parsing, and checkpoint loading. Keep serving settings fixed across comparisons. |
| Omni serving candidate | **SGLang-Omni**, a serving framework built on SGLang for omni/multimodal pipelines. | W1 assesses only if it supports this exact checkpoint and provides a measured benefit. Screenshot-to-text actions do not by themselves require Omni; it is not the training engine. |
| Supervised training | **CUA-Lite's existing SFT path**, with **Hugging Face Transformers + PEFT LoRA** as the proposed fallback if upstream support is unsuitable. | W4 must demonstrate image/action alignment, correct loss masking, an actual gradient update, and reloadable adapters before scaling. Fallback compatibility is unverified. |
| Online RL | **SkyRL** for a bounded GRPO experiment and multi-turn visual rollouts. | Conditional W5 extension. Verify Qwen3.5-4B, LoRA, image-history handling, reward integration, and rollout log-probability alignment. Current VLM docs use a specific vLLM source revision; do not assume SGLang/Omni is interchangeable. |
| Trial orchestration | **Harbor** for sandboxed trial scheduling, verifier invocation, and structured artifacts where a suitable adapter exists. | Optional W1/W7 integration. OSWorld GUI/VM compatibility must be demonstrated; Harbor does not replace the official evaluator. Use CUA-Lite directly if an adapter adds unnecessary scope. |

**Core path:** audited demonstrations → CUA-Lite export → LoRA SFT → served 4B checkpoint → CUA-Lite agent → official OSWorld environment/evaluator → score report.

**Conditional extensions:** SkyRL consumes verified training-environment rollouts; Harbor wraps trials if compatible; SGLang-Omni replaces serving only after validation. These are separate integration choices, not an assumed plug-and-play chain.

**G0 framework artifact:** W1/W4 produce `docs/stack.md` containing exact revisions, selected backends, tested commands, compatibility results, and rejected alternatives. An untested component remains `NOT_VERIFIED`.

Primary documentation checked 2026-10-25: [CUA-Lite SFT](https://github.com/cua-lite/cua-lite/blob/main/docs/sft.md), [SGLang-Omni](https://github.com/sgl-project/sglang-omni), [SkyRL vision-language RL](https://docs.skyrl.ai/docs/tutorials/vision_language_rl), [Harbor](https://github.com/harbor-framework/harbor). Framework capabilities do not establish project-specific compatibility.

## Level 3 — Workstreams and agent boundaries

| ID / owner | Scope | Outputs | Acceptance / dependency |
|---|---|---|---|
| W1 — Environment and baseline | Reuse pinned CUA-Lite; validate reset, screenshots, actions, evaluator, and baseline harness. | Smoke traces, baseline config, cost/throughput profile. | Real tasks execute; environment errors and model failures remain distinct. Starts first. |
| W2 — Evaluation | Own the Level 1 scorecard; verify reference scores; freeze full/subset scope, train/dev/test separation, paired comparisons, and contamination checks. | Frozen protocol and task manifests; evaluation/report scripts. | No test-driven training selection; splits respect parent-task lineage. Design starts independently; execution requires W1. |
| W3 — Data | Audit existing data; build grounding/workflow mixture; collect targeted teacher supervision. | Provenance/license audit, training manifests, selection/export code. | Valid images/actions, verified outcomes where applicable, no known split leakage. Requires W2 splits. |
| W4 — SFT | Cloud-train an initial LoRA SFT recipe on audited existing data; inspect masking, image alignment, history, and truncation. | Checkpoints, training configs/logs, controlled comparisons. | Genuine training and held-out evaluation complete; all proposed gains trace to runs. Requires W1–W3. |
| W5 — Online refinement | Diagnose student failures; compare targeted/on-policy SFT and bounded RL when feasible. | Corrective data, refinement checkpoints, ablations. | Reliable rewards and informative rollouts; compare against additional SFT at documented budgets. Requires W4. |
| W6 — Local deployment (follow-up) | Package inference/action execution; evaluate quantization and context/memory constraints. | Local runner, deployment config, performance report. | Real local task execution; separately evaluate deployment checkpoint. Do after the core benchmark release only if resources permit; does not block it. |
| W7 — Consolidation | Integrate accepted artifacts, maintain budget and claim ledger, produce release. | Final report, release manifest, reproduction guide. | Every claim links to evidence; unresolved failures and incomplete work remain visible. Continuous. |

## Level 4 — Execution gates

1. **G0: Feasible baseline.** Verify model/trainer/runtime compatibility and one real task loop; profile realistic image histories. Lock Level 1 benchmark scope and budget estimates; verify cloud training compatibility. Stop before paid training if baseline and final evaluation cannot be funded.
2. **G1: Trained baseline.** Complete audited mixed-data SFT and compare with the original checkpoint. Diagnose failures before choosing the next intervention.
3. **G2: Targeted improvement.** Test the highest-value bottleneck intervention: grounding, planning, history, recovery, or stopping. Retain only evidence-supported changes.
4. **G3: Online refinement.** Run a bounded RL study only if reward reliability, rollout success diversity, and remaining budget justify it. Otherwise record the decision and complete the SFT release.
5. **G4: Release.** Freeze the candidate, run untouched final evaluation, export the checkpoint, and consolidate reproducible artifacts. Local deployment is a separate follow-up. Failure to improve is a valid result, but does not satisfy the capability objective.

## Shared experiment and integration contract

- **Initial defaults:** Qwen3.5-4B student, one teacher, one primary computer-use environment, fixed action space. Verify exact support before commitment. Add teachers/environments only for a measured need.
- **Evaluation:** Use development tasks for iteration; reserve final tasks for the frozen comparison. Never merge Lite.OSWorld and official OSWorld scores. Name the exact benchmark/version/subset in every result.
- **Controls:** Hold harness, inference limits, and preprocessing fixed for training comparisons. Report training tokens, visual input volume, optimizer steps, and total collection/training costs; document imperfect matching.
- **Budget:** Maintain one ledger of actual spend plus committed jobs. Approval is required before paid calls/jobs; no agent independently spends the shared budget. Reserve funds for final evaluation and reruns.
- **Run record:** `run_id`, code/model/data revisions, split/config hashes, seed, checkpoint, inference settings, task/attempt IDs, rewards, traces, errors, runtime, and cost.
- **Agent handoff:** Each owner supplies changed paths, exact commands, tests/run IDs, results, costs, limitations, and dependencies. Report `NOT_STARTED`, `RUNNING`, `PASS`, `PARTIAL`, or `BLOCKED`; mocked checks never establish real execution.
- **Integration:** W7 resolves shared-interface changes before adoption. Agents own their workstream files and propose cross-workstream edits explicitly. No silent changes to splits, metrics, or accepted configurations.
- **Truth hierarchy:** This specification defines intent; pinned code/configs define implementation; immutable run artifacts establish observations; the report summarizes those observations. Contradictions must be reconciled, not overwritten by prose.

## Release structure

```text
G1_SPEC.md             # Shared objective, boundaries, acceptance
docs/protocol.md             # Frozen metrics, splits, controls, thresholds
docs/DELEGATION.md          # Shared schemas, budget, evaluation, dispatch rules
docs/workstreams/W*.md       # Assignments and separate owner handoffs
configs/                    # Pinned experiment and deployment settings
data/manifests/              # Provenance and split membership
g1/ + scripts/         # Thin upstream integration and executable runs
results/<run_id>/            # Machine-readable evidence and trace references
reports/final.md             # Findings, ablations, costs, limits
release/manifest.json        # Checkpoint/artifact locations and hashes
```

Large datasets, screenshots, and weights live in artifact storage; the repository retains manifests and integrity hashes. Credentials never enter artifacts or version control.

## Completion semantics

W7 reports execution completion separately from capability improvement. The required core is actual SFT plus baseline/final evaluation and reproducible artifacts. Targeted refinement follows if funded; RL and local deployment are optional. An inconclusive or negative result completes the experiment but does not satisfy the capability objective. See the execution contract for metrics, retries, budget reservation rules, and release acceptance.
