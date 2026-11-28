# G1 — Multimodal Computer-Use Post-Training
## Project specification and implementation instructions for Codex

**Updated:** 2026-11-01  
**Deadline:** 2026-12-01  
**Primary model:** `Qwen/Qwen3.5-4B` (multimodal)  
**Reference platform:** [CUA-Lite](https://github.com/cua-lite/cua-lite)  
**Status:** An earlier G1 implementation already exists in this repository. **Audit and reuse it; do not restart from scratch.**

## 0. Your assignment

Inspect the **current repository and Git history first**. We previously started building a Qwen3.5 computer-use post-training pipeline, probably already involving LoRA, veRL, SGLang, and an Agent/environment harness. That implementation may be partially complete. **Do not assume its current state.** Compare what exists against the revised goals below, identify gaps, then make the **smallest clean changes** needed to execute the experiments. Prefer working code over architectural rewrites.

Your deliverables are (a) an honest current-state/gap report, (b) a reproducible **General LoRA SFT** run on the CUA-Lite data, (c) a **second domain-specific LoRA** experiment if the first works, and (d) an end-to-end **GRPO RL** training pipeline by Dec 1. The **CV course presentation only needs polished SFT/LoRA results**; the RL system must run but need not show a strong benchmark gain by the deadline.

**Working principle:** reuse existing G1 code and CUA-Lite's data, model adapter, environment, and evaluation components where appropriate. Do not copy/fork the entire CUA-Lite implementation or switch training frameworks unless a concrete gap requires it. If existing veRL+FSDP2+SGLang works, preserve it; the CUA-Lite Slime/Megatron pipeline is a reference/fallback, not an automatic migration target.

## 1. Research questions and scope

**RQ1 — Efficient multimodal SFT (required).** How much of CUA-Lite's published **full-parameter SFT** improvement on Qwen3.5-4B can we obtain using **LoRA** on matched successful GPT-5.5 GUI trajectories? Measure held-out task success and training resource cost. **Do not rerun the published full-SFT checkpoint just for comparison.** Treat its reported score as an external reference, carefully noting any protocol discrepancies.

**RQ2 — Domain-specific, composable LoRA (required if RQ1 succeeds).** After identifying a weak GUI application/domain from a development set, can a **second, domain-focused LoRA** improve that domain **while maintaining general-domain performance**? Test both gains and regressions. This is *not* assumed to work. A sequentially trained adapter is not automatically independently composable; be precise about the actual mechanism.

**Separate engineering objective — RL (required).** Get real multimodal **GRPO** running on verifiable GUI tasks from a saved SFT checkpoint, including rollouts, reward, token-level training signals, optimizer update, checkpoint save/reload, and evaluation. This is a G1 engineering goal, **not an additional polished CV final-project experiment**.

**Out of scope before Dec 1:** full-parameter SFT re-training, broad multi-teacher mixtures, 9B scaling, extensive rank sweeps, sophisticated dynamic LoRA routing, production RL throughput optimization, and OPD/MOPD. Preserve extensibility without building these now.

## 2. Ground-truth reference: CUA-Lite paper vs public checkpoint

**Paper:** [CUA-Lite: An Open Platform for Computer Use Agents](https://arxiv.org/abs/2610.26071), §4.1, Appendix G.  
**Code:** https://github.com/cua-lite/cua-lite  
**Data:** https://huggingface.co/datasets/cua-lite/Lite.ScaleCUA  
**Related public full-SFT checkpoint:** https://huggingface.co/OnAnOrange/CUA-Lite-Qwen3.5-4B-ScaleCUA-gpt5_5-epoch2-public

### Paper's desktop SFT reference

| Item | Paper setting |
|---|---|
| Base | `Qwen/Qwen3.5-4B` |
| Teacher/data | 5,000 **verifier-successful** GPT-5.5 `Lite.ScaleCUA` desktop `train` trajectories |
| Objective | Full-parameter SFT on assistant output tokens |
| Schedule | **2 epochs**, global batch **32 trajectories**, Adam (β1=.9, β2=.95; weight decay=.1), LR 5e-6 → 1e-6 with 10% warmup and cosine decay |
| Desktop inference/training protocol | One latest screenshot at **1920×1080**; full text history; official Qwen computer-use action format |
| Eval | **Lite.OSWorld**, **332 held-out tasks**, temperature 0, mean of 3 runs |
| Reference results | Base **22.6%**; Full SFT **44.8% with GPT-5.5 teacher reasoning**; Full SFT **37.2% without teacher reasoning** |
| Paper hardware | Single node with **8×A100**; no verified wall-clock training duration reported |

**Critical fidelity issue:** The separately released *public* full-SFT checkpoint's model card describes an **action-only** run: 5,000 GPT-5.5 trajectories / **42,427 steps**, 2 epochs / **312 updates**, 8×H200, screenshots nominally 1280×720 (processor ~1280×704), history length 50 and up to four images. It **does not report a benchmark score**. These settings differ materially from the paper's **44.8% reasoning-inclusive / one 1920×1080 screenshot** result. **Never call the public checkpoint an exact reproduction of the paper's 44.8% run.**

**Codex must decide and document before training:** Can the released GPT-5.5 source trajectories, including `reasoning_content`, be rendered and supervised in a way that faithfully matches the paper's 44.8% condition? If yes, prioritize that recipe. If no, use the documented action-only condition and compare *qualifiedly* against **37.2%**, not 44.8%; label all mismatches explicitly. **Do not silently strip teacher reasoning or change image history/resolution to save memory and then call the result matched.** If resource limits force a compact setting, record it as a distinct G1 configuration with an honest, non-strict paper comparison. Student thinking mode and teacher reasoning supervision are different settings; verify each separately.

## 3. Stage 0: audit the existing G1 repo before editing

Inspect current `git status`, branches/commits, READMEs, manifests, configs, training scripts, datasets, adapters, evaluators, tests, logs, and checkpoint paths. Do **not** erase previous work or regenerate an empty project scaffold.

Create `docs/G1_GAP_ANALYSIS.md` with a compact table:

`Subsystem | Existing files / status | Reusable? | Gap vs target | Minimal fix | Validation`.

Specifically trace: (1) Qwen3.5-4B processor/chat template and actual XML `computer_use` schema; (2) Lite.ScaleCUA loading, deterministic GPT-5.5 success filtering and screenshots; (3) SFT prompt rendering, image indices, assistant-only loss masks, LoRA target modules and trainable parameter counts; (4) optimizer/distribution/checkpoint/LoRA merge; (5) CUA-Lite vs custom harness behavior; (6) held-out GUI evaluation; (7) RL environment/reset/step/reward and veRL agent loop; (8) scripts that already run vs untested stubs.

**Make one explicit architecture decision** after the audit: keep the existing framework if viable, or explain precisely why switching/modifying it is necessary. Prefer a thin integration adapter over duplicate CUA-Lite implementations. Keep project-specific code outside third-party directories; pin upstream revisions and dependency versions.

## 4. Week 1: General LoRA SFT (Nov 1–7)

**Target:** a trained, reloadable `G1-LoRA-General` and its initial held-out Lite.OSWorld evaluation **by Nov 7**.

1. **Lock the dataset.** Use **only** `cua-lite/Lite.ScaleCUA` → `desktop/use/train/desktop.use.train.gpt5_5/*`, **not** `cua-lite/ScaleCUA` (different corpus), Qwen teacher shards, or `rl`-split trajectories. Filter out `metadata.others.exclude_reason` and require `episode_return > 0.5` (confirm success semantics). Use a reproducible seeded **5,000-record** sample *after* conversion/quality filters. Record dataset revision, seed, selected task/trajectory IDs, SHA256 manifest, count, step count, and any duplicates; check held-out task-family overlap/leakage. Match the paper's data-selection procedure as closely as possible.
2. **Validate actual multimodal conversion.** Reuse CUA-Lite's canonical `images/messages/metadata`, Qwen3.5 adapter, history policy, and `export_sft` logic where possible. Reconstruct *student-visible* prompts from each turn with correct past screenshots only; preserve image order and pixel dimensions, native XML tool-call targets, tool feedback, valid coordinate transforms, correct teacher reasoning condition, and assistant-only supervised tokens. The generic CUA-Lite exported `processed_images + steps` parquet is **not automatically veRL's native input**: adapt it only as needed. Test image token/placeholder counts and no-future-observation leakage.
3. **Smoke test** on **one real successful trajectory**: decode screenshots → render targets → actual multimodal forward → masked loss → backward → **one LoRA optimizer update** → save/reload adapter → generate/parse a valid action. Validate nonzero trainable gradients, finite loss, frozen base weights, and exact target-module coverage. Then overfit 10–20 trajectories before buying significant GPU time.
4. **Run main LoRA SFT:** same 5K examples and **2 epochs** as paper. Start with `r=32`, `alpha=64` as an **initial proposal**, not a magically optimal setting. Ensure LoRA targets Qwen3.5's actual hybrid attention / gated-delta / MLP modules as supported by PEFT; do not blindly assume only `q_proj/v_proj`. Specify whether vision layers are frozen and which modules get adapters. Do **not** copy full-SFT's 5e-6 LR blindly: choose and record a suitable LoRA LR from a short training/held-out-loss pilot. BF16 preferred. QLoRA is an explicit cost fallback, **not equivalent to BF16 LoRA**. Track steps, examples, multimodal input tokens, supervised tokens, wall time, GPU-hours, peak VRAM and cost. Save model ID/revision, adapter, processor, prompt/harness config and training manifest.
5. **Evaluate** `G1-LoRA-General` with the **same held-out Lite.OSWorld subset and settings** as the relevant published table whenever feasible. Report success rate and evaluation protocol, ideally repeated runs if affordable. Compare to **44.8% or 37.2% only when teacher-reasoning and evaluation settings justify that comparison**, plus the paper's base **22.6%**. Because we are not rerunning full SFT, explicitly call this an **external-paper comparison**, not a fully controlled head-to-head. Generate a per-application and per-failure-mode breakdown from *development/diagnostic* tasks; do not choose the domain by inspecting the final held-out benchmark.

**Week-1 gate:** One 5K×2-epoch LoRA checkpoint, a reproducible evaluation, a short mismatch/efficiency report, and at least one reliable weak-domain hypothesis. If the full run fails due to resources, preserve the verified 1/20/100-example milestones and diagnose the bottleneck rather than pretending the 5K run finished.

## 5. Week 2: composable Domain LoRA (Nov 8–14)

**Target:** demonstrate **General only → General + Domain** as separate, re-loadable artifacts, and measure targeted gain **and general regression**.

1. Pick **one** weak, feasible application/domain (e.g., Calc, Writer, Impress, browser) from independent diagnostics; define a narrowly scoped held-out development suite **before** training.
2. Curate successful, task-compatible examples, potentially from [NVIDIA ProCUA-SFT](https://huggingface.co/datasets/nvidia/ProCUA-SFT) (raw screenshot/action JSON needs schema/action translation), other CUA-Lite corpora, or *new* teacher rollouts on non-evaluation tasks. Deduplicate; validate screenshot/action alignment and domain mapping. No benchmark evaluation tasks or verifier/source leakage.
3. Train a **second** `LoRA-Domain` while the learned `LoRA-General` contribution remains **active but frozen**; update only domain-adapter parameters. A workable first implementation may temporarily merge General into the effective base before training Domain, **provided the original base + both named deltas are saved**. Prefer a method that allows clean ablation/toggling. Validate behavior rather than assuming PEFT automatically supports arbitrary simultaneous adapters.
4. Compare `General` vs `General+Domain` on **target-domain and non-target-domain** suites using identical harness and prompts. Add a matched-budget `General + extra general data` control only if time permits; otherwise clearly limit the causal claim. Record general regression, domain lift, adapter size and incremental training cost.
5. Carefully distinguish **sequential specialization** (Domain trained on top of General) from **independently composable Lego adapters** (separately trained adapters arbitrarily combined). We are initially testing the former. Independent additivity and routing are stretch goals; parameter-delta addition alone is not evidence of additive capability.

**Week-2 gate:** Domain adapter reloads, General-only can still be restored, combined model can execute GUI tasks, and a compact comparison table quantifies gains/regressions.

## 6. Weeks 3–4: real online GRPO (Nov 15–28)

The RL goal is **not just an environment rollout**. It is a verifiable **policy optimization cycle** using a trained SFT initialization.

- Inspect/reuse existing G1 veRL/GRPO code. Connect CUA-Lite GUI environments (reset, screenshots, canonical tools, `step`, verifier reward) to the current policy served by SGLang; keep training and inference action/prompt semantics aligned. Use the smallest compatible bridge.
- Start with a few stable, verifiable tasks and a small rollout group, then scale. Consider CUA-Lite's **synthetic LibreOffice training tasks**; the paper reports that GRPO on the official Lite.ScaleCUA RL split did not improve held-out score. Avoid selecting tasks from held-out evaluation.
- Verify group sampling shares the *same task/initial state* within each GRPO comparison group, and that reward is the verifier's authentic score (not model-produced text). Verify action response tokens, masks, log-probabilities, correct off-policy/old-policy and reference-policy handling, numerical stability, and policy weight sync to SGLang.
- Save and reload an actual RL checkpoint; evaluate a short held-out suite. Track success/reward, KL, clipping, gradient norm, response lengths, action counts, wall time, cost and failed/invalid trajectories.
- LoRA SFT → **LoRA GRPO** is preferred when compute-constrained; merging LoRA into full weights before full-parameter GRPO is an optional path. Pin the rollout engine's adapter sync mode (current veRL documentation notes **SGLang requires `lora.merge=true`** for its training synchronization). Validate, do not presume functionality.

**RL success by Nov 28:** multiple completed rollout→reward→GRPO update cycles, saved/reloadable checkpoint and a repeatable evaluation command. Positive benchmark improvement is desirable but **not a requirement** for the Dec 1 engineering milestone. OPD/MOPD can follow later.

## 7. Milestones and reporting

| Deadline | Required artifact |
|---|---|
| **Nov 2–3** | Repository audit/gap analysis; verified single-trajectory LoRA forward/backward + checkpoint |
| **Nov 7** | 5K×2-epoch General LoRA SFT and initial Lite.OSWorld comparison, with reproducible configs |
| **Nov 14** | Domain LoRA, combined/general-only evaluation and regression analysis |
| **Nov 21** | Real environment rollouts, reward, **first GRPO optimizer update** |
| **Nov 28** | Several working GRPO updates + saved/reloadable RL checkpoint |
| **Nov 29–Dec 1** | CV final presentation (SFT/RQ1/RQ2 evidence) + G1 engineering demo/report |

Keep one `docs/G1_RUN_LOG.md` or equivalent with commands, versions, sample manifests, GPU type, per-run costs, checkpoints, metrics, failures and next action. Write small automated tests for data serialization and loss-mask correctness; add one end-to-end smoke command each for SFT and RL. Do not hardcode secrets. Do not delete existing files, history, or checkpoints without explicit necessity. Never report a run as completed unless logs/checkpoints verify it.

## 8. How to execute this request in the current repo

**First response/commit:** inspect the implementation and provide the gap analysis with **concrete file paths** and a short decision on the training framework/harness. Then **start fixing the highest-impact gap** instead of merely proposing a new repository structure. Preserve and reuse functional components; eliminate duplicate scaffolding only when proven redundant.

**Implementation order:** (1) source audit → (2) exact dataset/reasoning/eval contract → (3) 1-trajectory multimodal LoRA update → (4) 20-example overfit → (5) 5K×2 SFT → (6) eval/error analysis → (7) Domain LoRA → (8) RL integration/update. For heavyweight GPU work without the right machine or credentials, prepare runnable commands/configs and precise blockers, but **do not invent results**.

**At each milestone report:** What was reused; what changed; exact commands/tests run and their actual outputs; measured result vs expected; deviations from the CUA-Lite paper; remaining blockers; next prioritized step. Favor minimal, readable code and robust verification over framework churn.

## 9. Primary references

- CUA-Lite paper: https://arxiv.org/abs/2610.26071 (especially §4, Appendix G)
- CUA-Lite repository: https://github.com/cua-lite/cua-lite
- CUA-Lite SFT guide: https://github.com/cua-lite/cua-lite/blob/main/docs/sft.md
- CUA-Lite SFT exporter: https://github.com/cua-lite/cua-lite/blob/main/lite/train/export/export_sft.py
- CUA-Lite Qwen3.5 XML adapter: https://github.com/cua-lite/cua-lite/blob/main/lite/agents/models/qwen3_5/adapter.py
- Lite.ScaleCUA dataset: https://huggingface.co/datasets/cua-lite/Lite.ScaleCUA
- CUA-Lite public 4B full-SFT checkpoint and its *different* protocol: https://huggingface.co/OnAnOrange/CUA-Lite-Qwen3.5-4B-ScaleCUA-gpt5_5-epoch2-public
- ProCUA-SFT: https://huggingface.co/datasets/nvidia/ProCUA-SFT
- veRL LoRA GRPO: https://verl.readthedocs.io/en/latest/advance/ppo_lora.html
- Hugging Face PEFT LoRA composition: https://huggingface.co/docs/peft/developer_guides/model_merging
