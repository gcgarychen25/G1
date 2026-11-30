# G1 Stage 0–4 Synthesis, Critical Review & Next-Step Options

> **Snapshot Date:** 2026-11-30 (post-Stage 4B teardown; `docs/G1_MASTER_PLAN.md` intentionally untouched until next-step direction is chosen)
> **Authoritative Run Receipts:** [`docs/G1_RUN_LOG.md`](./G1_RUN_LOG.md) (through commit `f79b15b`)

---

## 1. Current State, Assets & Compute Runway

- **Base Model:** `Qwen/Qwen3.5-4B` (rev `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`), native `1920×1080` (`highr.i1`, `image_max=1`), `<think>` ON.
- **Adapter Spec:** `safe8 r=64` S-LoRA (`152` text-backbone modules, vision encoder 100% frozen, `95.2M` / `2.05%` trainable params), served unmerged via `vLLM 0.34.0 --enable-lora`.
- **Cloud Status:** 100% clean teardown (`0` Perlmutter jobs, GCP `g1-harbor-cpu` `TERMINATED` at `n2-standard-4`, `0` local relays). Fresh NERSC + GCP auth renewed `2026-11-30 ~07:23 EST`.
- **Remaining Budget:** `~660+` Perlmutter A100-hrs; `~$80+` GCP credit across 2 open Education accounts (`YOUR-GCP-BILLING-ACCOUNT-2`, `YOUR-GCP-BILLING-ACCOUNT-3`).

### Saved Adapter Fleet on Perlmutter `$PSCRATCH`

| Role | Path | Best Verified Result |
| :--- | :--- | :--- |
| Generalist SFT (`ep2`) | `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter` | `eval64`: **28/64 (43.8%)**, `0.0%` parse err |
| Step-0 Router (`router_lora`) | `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage2/router-lora/adapter` | Offline unseen trajs: **93.6%** (`100%` Office recall, `0%` General FP) |
| Office RLVR (`specialist_libreoffice_rl`) | `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12` (+ `optimizer_step_12.pt`) | `eval115`: **51/115 (44.4%)** (`ep2` 40.0%); Impress **26/47 (55.3%)**, `p=0.039` |
| Multi-App RLVR (`specialist_multiapp_rl`) | `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage4-multiapp/ma-spec-grpo-20261130/adapters/rl_step_3` (also `rl_step_6` + opt states) | `eval90`: **21/90 (23.3%)** at `step_3` (`ep2` 21.1%, `p=0.69`); `18/90 (20.0%)` at `step_6` |

---

## 2. Verified Experimental Scoreboard (Stages 0–4B)

| Stage / Arm | Split (Doable) | Pass@1 (`T=0, G=1`) | Paired vs. Reference | Premature `Done.` | Key Caveat / Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Stage 1: `base_nothink` (`highr.i1`) | `eval64` | `13/64 (20.3%)` | — | — | Same harness, `0` infra errs |
| Stage 1: `base_think` (`highr.i1`) | `eval64` | `19/64 (29.7%)` | — | — | Matched `<think>` baseline |
| Stage 1: `ep2_think` (2% LoRA SFT) | `eval64` | **`28/64 (43.8%)`** | `+11W/-2L` vs. `base_think` (`p=0.023`) | — | Beats upstream `compact` full-FT (`32.8%–37.5%`), **not** matched-res `highr.i1` full-FT (`44.8%` on `eval328`) |
| Stage 2: Offline SFT `specialist_multiapp` | `eval64` | `23/64 (35.9%)` | `-5` vs. `ep2` (`multi_apps 4/18 → 2/18`) | `58% → 66%` | Held-out NLL improved (`-0.0084`), live rollouts regressed (**NLL–rollout divergence**) |
| Stage 3A: Generalist RLVR Control | `eval64` | `25/64 (39.1%)` | `+5W/-8L` vs. `ep2` | — | Reproduced cross-domain forgetting (`gimp`, `vlc`) + `4.06×` token-sum length bias |
| Stage 3B: `ep2` baseline | `eval115` (Office) | `46/115 (40.0%)` | — | `81.2%` | 35% of OSWorld |
| Stage 3B: `specialist_libreoffice_rl` (`s6`, 28 steps) | `eval115` (Office) | `44/115 (38.3%)` | `-2` vs. `ep2` | — | Mid-training over-persistence dip |
| Stage 3B: `specialist_libreoffice_rl` (`s12`, 56 steps) | `eval115` (Office) | **`51/115 (44.4%)`** | `+15W/-10L` vs. `ep2` (`p=0.42`) | **`51.6%`** | Impress `19→26/47` (`55.3%`, `p=0.039`); Writer `10→11/22`; **Calc regressed `17→14/46`** (`57% dead0`). Beats CUA-Lite *generalist* full-FT RL (`38.3%`), not a matched specialist |
| Stage 4A: `ep2` / `Qwen3.8-27B` / `Flash-Next-FP8` | `eval46` (Calc) | `37.0%` / `39.1%` / `41.3%` | Oracle union **`30/46 (65.2%)`** | `88.9%` agg (misleading) | Raw traces: `15/27 (56%)` of `Flash-Next` failures were `shift+click` schema kills or `<think>` truncations after typing right formulas; unfiltered logit OPD blocked |
| Stage 4B: `ep2` / `ma_rl_s3` (11 steps) / `ma_rl_s6` (24 steps) | `eval90` (`multi_apps`) | `21.1%` / `23.3%` / `20.0%` | `s3`: `+4W/-2L` (`p=0.69`); `s6`: `+3W/-4L` | `57.8% → 56.5% → 44.4%` | `max_steps` spiked `30 → 40` at `s6` (reproducing step 24–28 dip). Clean bridge transfer on doc/code workflows (`writer_doc 1→3/9`, `python 2→3/5`), `0` lift on Chrome/Calc/Thunderbird (`dead0`) |

---

## 3. Core Empirical Findings (Stages 0–4B)

1. **NLL–Rollout Divergence (Why SFT Plateaus and RLVR Works):** Positive-only offline SFT past `ep2` lowered family-disjoint NLL (`-0.0084`, `0` NLL forgetting) while hurting live OSWorld rollouts (`43.8% → 35.9%`) by reinforcing premature `Done.` (`58% → 66%`). RLVR's explicit negative advantages cut Office premature `Done.` from `81.2% → 51.6%`.
2. **Multi-Turn GRPO Stability & Phase Transition:** Token-summed loss induced a `4.06×` negative-length gradient bias on failed trajectories; switching to exact DDP `trajectory_mean` (`1/L_i`) + specialist decoupling stabilized training. Both independent RL runs (LibreOffice `s6` = 28 steps; `multi_apps` `s6` = 24 steps) exhibited the same mid-training over-persistence dip (premature `Done.` collapses first → transient `max_steps` spike → recovery on coherent domains).
3. **Train–Infer Parity on Hybrid DeltaNet LoRA:** Auditing unmerged Punica LoRA parity in `vLLM 0.34.0` showed `safe8` cut within-vLLM logit drift `2×` vs. `full12` (`0.171 → 0.088`, PEFT excess `<1e-2`), keeping `TIS` tightly centered at `0.9995–1.0001` across 2,300+ live RL rollouts.
4. **Raw-Trace Forensics > Aggregate Telemetry:** Aggregate metrics flagged `88.9%` premature `Done.` for `Flash-Next-FP8` on Calc, but inspecting raw traces revealed `56%` of failures were `shift+click`/`ctrl+click` parse kills *after* writing correct formulas (`=DATEDIF`, `=VLOOKUP`) plus `<think>` truncations. True Calc capability of prompt-aligned `Flash-Next` is estimated at `~60–65%+` (oracle union with `ep2` already `65.2%`).
5. **Anti-Contamination & The `dead0` On-Policy Boundary:** Auditing upstream `train.synth` `multi_apps` (`365` rows) exposed `55` `_eval_*` eval-mimicry leaks (reusing eval filenames), `106` photo-clone duplicates, `17` tool leaks, and `11` exact-match free-prose traps. Authoring `80` zero-overlap failure-driven tasks (`80/80` live-Docker verified `noop=0.0, oracle=1.0`) yielded targeted transfer where `4B` already had partial skill, while stalling on `dead0` Chrome/Calc/Thunderbird flows—cleanly separating **execution sharpening** (on-policy RLVR) from **capability acquisition** (verifier-filtered off-policy teacher traces).

---

## 4. Critical Review & Real Limitations (Design Drivers for Next Stage)

Viewed through a skeptical frontier-lab post-training hiring panel, four real gaps remain today:

1. **Apples-to-Oranges Baselines:** `eval64` S-LoRA (`highr.i1` + `<think>`) beat upstream `compact` full-FT (`32.8%–37.5%`), not matched-resolution `highr.i1` full-FT (`44.8%` on `eval328`). Office RLVR (`44.4%` specialist) beat a *generalist* full-FT RL baseline (`38.3%`), not a matched specialist.
2. **Missing End-to-End Full Benchmark & Statistical Power:** Full official `eval328` has never been run end-to-end with live `router_lora`. `eval115` overall lift (`p=0.42`, with Calc regressing `-6.5%`) and `eval90` lift (`p=0.69`) are underpowered as standalone claims, and all evals are single-seed (`n=1`).
3. **Unfinished Stage 4 Payoff ("Diagnosed, Not Yet Solved"):** Both Stage 4A (Calc teacher schema bug) and Stage 4B (`multi_apps` `dead0` ceiling) ended at diagnosis rather than actually breaking through the capability wall. Meanwhile, NLL–rollout divergence, generalist RL forgetting, and GRPO length bias are already well-known 2025–2026 findings.
4. **"Router = Crutch" Critique:** Frontier labs ship one unified generalist, not a growing zoo of per-app LoRA adapters + classifiers. Stopping at routed specialists leaves the central consolidation question unanswered: *how to fold specialist RLVR gains back into a single unified policy without forgetting.*

---

## 5. Candidate Next-Step Moves (To Discuss Before Updating `G1_MASTER_PLAN.md`)

Given `~660+` A100-hrs + `~$80+` GCP remaining, three sequential moves directly close all four gaps above:

1. **Move 1 (Highest ROI) — Crack the `dead0` Wall via Prompt-Aligned Off-Policy RL (`LUFFY` / `RFT → GRPO`):**
   - Fix `Flash-Next-FP8` action prompt (`Name Box` instead of `shift+click`, `max_tokens=4096`) and verify Calc jumps from `41.3% → ~60–65%+`.
   - Harvest verifier-passed trajectories on `dead0` Calc (and/or `multi_apps`) training tasks and run **verifier-filtered off-policy RL** to genuinely lift Calc (`37% → 50%+`, statistically significant).
   - Completes a rare 4-way live GUI agent proof: **Offline SFT** vs. **On-Policy RLVR** vs. **Unfiltered OPD (blocked)** vs. **Prompt-Aligned Verifier-Filtered Off-Policy RL**.
2. **Move 2 — Specialist-to-Generalist Consolidation (Eliminate the "Router = Crutch" Objection):**
   - Consolidate winning specialists (Impress/Writer RLVR + new Calc/Multi-App off-policy specialist) back into **one unified 4B adapter** (on-policy distillation from routed specialists into a single policy, or LoRA merge + KL-regularized RL).
   - Directly measure **Routed Specialists vs. Single Consolidated Generalist vs. Naive Generalist RL**.
3. **Move 3 — One Unimpeachable Full-OSWorld (`eval328`) Scoreboard + Error Bars:**
   - Run full uncontaminated `eval328` end-to-end across: Base (`highr.i1`, `<think>`), SFT (`ep2`), Live Routed S-LoRA Fleet, and Single Consolidated Generalist—compared honestly against matched `highr.i1` full-FT (`44.8%`), plus `avg@3` variance bars on the core ablation slice.

---

## 6. Refined Interview Selling Points (Current 5-Bullet Baseline)

1. **Beat full fine-tuning baselines with 2% S-LoRA + routing** (`eval64`: `29.7% → 43.8%`; LibreOffice `eval115`: `40.0% → 44.4%`, Impress `40.4% → 55.3%`, `p=0.039`; `93.6%` multimodal router, `100%` Office recall, single unmerged vLLM engine).
2. **Proved why SFT plateaus and RLVR works on agents** (extra offline SFT improved NLL `-0.0084` while dropping live success `43.8% → 35.9%` via premature `Done.` `58% → 66%`; RLVR cut premature `Done.` `81.2% → 51.6%`).
3. **Diagnosed multi-domain RL interference & multi-turn GRPO length bias** (generalist control dropped `43.8% → 39.1%`, exposing `4×` negative-length bias under token-summed loss; trajectory-normalized loss + specialist decoupling stabilized training and surfaced a reproducible mid-training over-persistence dip).
4. **Used raw-trace forensics to stop negative-transfer distillation** (overturned `89%` aggregate premature `Done.` on `Flash-Next-FP8` by finding `56%` of failures were `shift+click` schema kills/truncations after correct formulas; `65.2%` oracle union; blocked unfiltered logit OPD).
5. **Mapped the boundary of on-policy RL via failure-driven synthetic tasks** (stripped `55` eval-mimicry leaks from upstream `multi_apps` data; built `80/80` Docker-verified bridge tasks; transferred on partial-skill doc/code flows while stalling on `dead0` Chrome/Calc/Thunderbird flows).

---

## 7. Non-Negotiable Constraints Carried Forward

- **Strict Zero Contamination:** Never train on `eval`, `scalecua.rl`, `train.perturb`, or `_eval_*` mimicry rows.
- **Protected Assets:** Never touch user's unrelated `groot-*` Slurm jobs, `output/cua-lite-step1-eval64/`, or `/pscratch/sd/u/YOUR_NERSC_USER/g1-opd/G1/`.
- **Pending Approval:** Do not modify `~/.gemini/config/GEMINI.md` or `.agents/rules/` until `learning_proposal.md` is approved; do not update `docs/G1_MASTER_PLAN.md` until next-step direction is finalized.
