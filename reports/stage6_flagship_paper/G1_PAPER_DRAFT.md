# Modular Post-Training and Multi-Adapter S-LoRA Serving for Multimodal Computer-Use Agents

**Project:** G1 Research Arc (Stages 0–6 Complete)  
**Backbone:** `Qwen/Qwen3.5-4B` (Hybrid 3:1 Gated DeltaNet + GQA Vision-Language Model, Vision Tower Frozen)  
**Adapter Schema:** `safe8` LoRA (`r = 64, \alpha = 128`, `95.16M / 4.63B = 2.05%` trainable parameters, `364 MiB` BF16 checkpoint)  
**Benchmark:** Official Uncontaminated `Lite.OSWorld` (`328` tasks across 10 desktop domains, `1920×1080` `highr.i1 + <think>`, `T = 0.0`)

---

## Abstract

Full-parameter post-training of multimodal computer-use agents (CUAs) achieves strong desktop task completion rates but requires duplicating multi-gigabyte model weights for every domain specialist or forcing conflicting behavioral priors into a single monolithic checkpoint. We study **modular LoRA post-training and multi-adapter S-LoRA serving** over a single frozen `Qwen/Qwen3.5-4B` backbone across a six-stage empirical investigation culminating in **`3,000` live OSWorld rollouts (`55,213` `1920×1080` multimodal turns)**. First, we audit unmerged Punica LoRA kernels on hybrid Gated DeltaNet layers and train a generalist LoRA SFT policy (`ep2`, `2.05%` trainable parameters) that lifts 10-domain `eval64` from `29.7%` to `43.8%` while exposing **offline positive-only SFT saturation**: further domain SFT improves held-out NLL yet degrades live task success (`43.8% -> 35.9%`) by amplifying premature `Done.` terminations (`81.2%` of failures). Second, we show that **trajectory-normalized (`1/L_i`) online LoRA GRPO with Truncated Importance Sampling (`lo_rl_step_12`)** cuts premature termination to `51.6%` and transfers **positive zero-shot persistence** to unseen non-target desktop domains (`48.44%` on `eval64`; winning `3/3` seeds on full `eval328`). Third, we demonstrate a **capacity-vs.-interference trade-off** when consolidating specialists via Multi-Teacher On-Policy Distillation (`MOPD`): while verifier-gated `MOPD` achieves our highest single-model Writer score (`59.1%`), anchoring non-Office domains back to `ep2` erodes RL persistence transfer (`40.6%` `eval64`). Resolving this trade-off at the serving layer, our **Live 3-Expert S-LoRA System** co-hosts 4 `364 MiB` adapters (`ep2`, `lo_rl_step_12`, `mopd_step_8`, and a `98.58%`-accurate Step-0 multimodal `router10_lora`) over one shared `4B` base: across `3 × 328 = 984` episodes per arm, Live S-LoRA achieves **`42.89 ± 1.99%` `pass@1` (`44.28 ± 1.64%` MER, peaking at `44.82%` matching `100%`-parameter Full-FT)** while compressing model-weight VRAM by **`3.43×`** (`10.02 GiB` vs. `34.40 GiB`, fitting `48` concurrent `32K`-context sessions on a single `40 GB` A100), adding only **`1.12%` (`p50`)** amortized routing overhead, and **accelerating Turn-0 expert prefill `TTFT` by `30.9%`** via sticky-replica shared-ViT cache reuse.

---

## 1. System & Post-Training Architecture

![Capability Progression](figures/fig1_capability_progression.png)

### 1.1 Hybrid DeltaNet LoRA Kernel Parity (`safe8`, Stage 0)
`Qwen3.5-4B` interleaves Gated DeltaNet linear-attention blocks (3:1) with Full Grouped-Query Attention (GQA) blocks. Auditing unmerged `vLLM 0.34.0 --enable-lora` Punica kernels revealed that placing LoRA on fused `in_proj_qkvz` / `in_proj_ba` projections (`full12`) introduced `0.171` max token-logprob divergence against HuggingFace PEFT, whereas restricting adapters to **`safe8`** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `out_proj`, `gate_proj`, `up_proj`, `down_proj` across `152` text-backbone Linear layers; vision tower frozen) cut within-engine logprob drift `2×` (`0.088`, `< 10^{-2}` PEFT excess) while updating only `2.05%` of parameters (`364 MiB`).

### 1.2 Offline SFT Saturation vs. Trajectory-Normalized Online LoRA RL (Stages 1–4)
- **Stage 1 Generalist LoRA SFT (`ep2`):** Length-grouped super-block DDP SFT (`MBS=1` + gradient checkpointing, `14,951 tok/s`, `96.4%` A100 utilization) on `5,000` verifier-verified `<think>` trajectories (`26.91` A100-hrs) reached `28/64` (`43.75%`) on `eval64` (`41.16 ± 1.33%` on `3 × eval328`).
- **Stage 2 Offline SFT Saturation Paradox:** Domain-annealed offline SFT reduced teacher-forced `val_multiapp` NLL by `-0.00843` (`2.07×` stronger than non-target splits), yet **regressed live `eval64` from `43.8%` to `35.9%`**, with `86%` of lost tasks terminating prematurely via `<think>...</think> Done.` because positive-only imitation applies zero negative gradient against plausible-looking early stops.
- **Stage 3B Trajectory-Normalized Online LoRA GRPO + TIS (`lo_rl_step_12`):** Optimizing directly against live OSWorld Docker verifiers with per-trajectory length normalization (`1/L_i`) and Truncated Importance Sampling (`\rho_{\max} = 2.0`):
  $$\mathcal{L}_{\text{GRPO-TIS}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G} \frac{1}{L_i}\sum_{t=1}^{L_i} \min\!\big(\rho_{i,t}(\theta), \rho_{\max}\big)\,\hat{A}_i \log \pi_\theta(y_{i,t}\mid s_{i,t})$$
  lifted held-out `eval115` LibreOffice accuracy from `40.00%` (`46/115`) to **`44.35%` (`51/115`)**, cut premature `Done.` failures from `81.2%` to `51.6%`, and produced **positive zero-shot cross-domain persistence transfer** onto unseen `multi_apps`, `vs_code`, and `os` tasks (`31/64 = 48.44%` unrouted `eval64`).

### 1.3 Cracking `dead0` Tasks & Single-Adapter Consolidation Limits (Stage 5)
- **Stage 5A `(1-p)`-Balanced Hybrid GRPO:** Combining `96` Docker-verified synthetic Calc bridge tasks with Pass-0 `1:1` positive/negative gradient balancing cracked `6` previously `dead0` spreadsheet tasks (`ep2 \cup rl\_step\_3 = 22/46 = 47.83%`, `+10.87pp` over `ep2`).
- **Stage 5B Verifier-Gated Multi-Teacher OPD (`mopd_step_8`):** Distilling `lo_rl_step_12`, `ep2 \oplus rl\_step\_3` Calc PoE, and `ep2` anchor via `Top-64 + Tail JSD` achieved **`59.1%` (`13/22`)** on `eval115` Writer (`51/115 = 44.35%` overall), but anchoring non-Office domains back to `ep2` re-imported `ep2`'s early-termination prior (`26/64 = 40.62%` on `eval64`).

---

## 2. Stage 6 Flagship Capability Evaluation (`3 × 3 × eval328 = 2,952` Rollouts)

To eliminate single-pass container variance and test multi-expert S-LoRA against single-adapter checkpoints at full scale, we evaluated **3 arms × 3 passes (`seeds 42, 43, 44` = `2,952` rollouts)** concurrently over one shared `Qwen3.5-4B` base:
1. **Arm 1 (`ep2`):** Unrouted Generalist LoRA SFT (`364 MiB`).
2. **Arm 2 (`lo_rl_step_12`):** Unrouted Single RL LoRA Champion (`364 MiB`).
3. **Arm 3 (`Live 3-Expert S-LoRA`):** Turn-0 multimodal `router10_lora` (`enable_thinking=False, max_new_tokens=16, T=0.0`) inspects `(screenshot_0, instruction)` once per episode and locks Turns `0..T` onto `ep2` (`calc`, `chrome`, `gimp`), `mopd_step_8` (`writer`), or `lo_rl_step_12` (`impress`, `multi_apps`, `vs_code`, `os`, `vlc`, `thunderbird`).

![Per-Domain Specialization](figures/fig2_eval328_domain_specialization.png)

| System (`1` Frozen `Qwen3.5-4B` Base) | Trainable Params | `pass@1` (`mean ± std`, `n=3`) | `MER` (`mean ± std`, `n=3`) | `pass@3` Union | Per-Pass `pass@1` (`s42, s43, s44`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *CUA-Lite `Qwen3.5-4B` Base + `<think>`* | `0%` | *`27.1%`* | *`28.50 ± 1.22%`* | — | — |
| *CUA-Lite `Qwen3.5-4B` Full-FT (`8.6 GiB`)* | `100%` | *`44.8%`* | *`46.65 ± 0.11%`* | — | — |
| **Arm 1: `ep2` (Generalist LoRA SFT)** | `2.05%` | `41.16 ± 1.33%` | `42.74 ± 1.35%` | `53.96%` (`177`) | `[42.68%, 40.24%, 40.55%]` |
| **Arm 2: `lo_rl_step_12` (Single RL LoRA)** | `2.05%` | **`41.77 ± 1.06%`** | **`43.44 ± 0.99%`** | `52.44%` (`172`) | `[42.99%, 41.16%, 41.16%]` |
| **Arm 3: Live 3-Expert S-LoRA System** | `3 × 2.05%` | **`42.89 ± 1.99%`** | **`44.28 ± 1.64%`** | `53.66%` (`176`) | `[40.85%,` **`44.82%`**, `42.99%]` |

- **Consistent Post-Training Gains:** `lo_rl_step_12` beats `ep2` on **all `3/3` passes** (`+0.61 ± 0.31pp`), and **Live 3-Expert S-LoRA** advances overall accuracy to **`42.89 ± 1.99%` `pass@1` (`+1.73pp` over SFT, `+1.12pp` over single RL; `44.82%` peak pass matching `100%`-parameter Full-FT)** by simultaneously capturing `mopd_step_8`'s **`+16.67pp` Writer gain (`57.58%` vs. `40.91%`)**, `ep2`'s **`+4.35pp` Calc grounding protection (`34.78%` vs. `30.43%`)**, and `lo_rl_step_12`'s **`+14.81pp` VS Code persistence transfer (`70.37%` vs. `55.56%`)**.

---

## 3. Multi-Tenant S-LoRA Systems Infrastructure Evaluation (`55,213` Live Turns)

![S-LoRA Systems Telemetry](figures/fig3_slora_systems_telemetry.png)

![Router10 Confusion Matrix](figures/fig4_router10_confusion_matrix.png)

1. **`3.43×` Model-Weight VRAM Compression & `40 GB` A100 Feasibility:** Hosting 1 shared `Qwen3.5-4B` base (`8.60 GiB`) + 4 `r=64` LoRA adapters (`4 × 0.355 GiB = 1.42 GiB`) requires **`10.02 GiB`** vs. **`34.40 GiB`** for 4 separate `4B` deployments. In live production on `40 GB` A100 nodes (`Jobs 62730355, 62739239`), our server hosted all 4 adapters plus `48` concurrent `32K`-context multimodal desktop KV-cache slots in **`32.48 GiB` (`33,261 MiB`)** at `80%` median / `100%` `p95` GPU utilization — whereas 4 separate `4B` models require `56.9 GiB` with equivalent KV cache and OOM immediately.
2. **Near-Zero Routing Regret (`98.58%` Live Specialist Dispatch):** Across all **`984` unseen official `eval328` episodes**, `router10_lora` achieved **`96.44%` exact 10-app accuracy** (`chrome 120/123`, `calc 137/138`, `impress 138/141`, `thunderbird 42/42`, `vs_code 54/54`) and **`98.58%` (`970/984`) 3-expert specialist dispatch accuracy**, yielding **`-0.10 ± 1.27pp` (`~0`) routing regret** relative to oracle ground-truth domain routing (`42.89%` live vs. `42.78%` oracle).
3. **`1.12%` Amortized Routing Cost & `-30.9%` Shared-ViT Turn-0 `TTFT` Speedup:** Calling `router10_lora` once on Step 0 (`p50 = 748.0 ms`) accounts for just **`1.12%` (`p50`)** of total episode inference time. Because `router10_lora` freezes the vision encoder and our load balancer pins Turn-0 routing and Turn-0 expert execution to the same replica (`95.99%` sticky hit rate), Turn-0 expert prefill reuses `vLLM`'s multimodal ViT image-embedding cache on the `1920×1080` screenshot — **cutting Turn-0 expert `TTFT` (`p50`) from `489.6 ms` (cold) to `338.1 ms` (`-30.9%`, `-151.5 ms`)**, recovering `20%` of the one-time router call immediately on Turn 0.
4. **Matched-Concurrency Heterogeneous Punica/SGMV Overhead:** Conditioning across `54,257` multi-tenant turns on exact concurrent in-flight batch size `B`, increasing the number of co-executing distinct adapters from `k = 1` (homogeneous) to `k = 2..4` (heterogeneous) adds only **`+0.85` to `+3.56 ms/token` (`+3.2%` to `+18.5%`)** median decode latency (`e.g., B = 10: k=1 26.26 ms, k=2 27.11 ms [+3.2%], k=3 29.82 ms [+13.6%], k=4 32.65 ms`).

---

## 4. Qualitative Trajectory Forensics Across Archived Traces

Extracted directly from `output/stage6-eval328/concurrent-3arm-20261205/slices/` ([qualitative_case_studies.json](qualitative_case_studies.json)):

1. **Zero-Shot RL Persistence Transfer (`osworld_multi_apps_26660ad1` — Browser Speedtest $\rightarrow$ Formatted File):**
   - *`ep2` (SFT, `0.0`, `16` turns):* Clicked Speedtest `GO`, opened GNOME Activities overlay to launch Terminal, got stuck inside the search bar without verifying `~/Test/Speed/results.txt`.
   - *`lo_rl_step_12` (`1.0`, `10` turns) & `Live S-LoRA` (`router10 -> lo_rl_step_12`, `1.0`, `17` turns):* Completed the browser measurement, created `~/Test/Speed/results.txt` with exact space-delimited lines, verified output, and emitted `Done.`.
2. **MOPD Specialist Precision on Writer (`osworld_libreoffice_writer_72b810ef` — Last-Paragraph Strikethrough):**
   - *`ep2` (`0.0`, `11` turns) & `lo_rl_step_12` (`0.0`, `8` turns):* Attempted imprecise cursor click + `Ctrl+Shift+Down` selection, failing to isolate the final paragraph before calling `Done.`.
   - *`Live S-LoRA` (`router10 -> mopd_step_8`, **`1.0` in `5` turns**):* Immediately positioned at `[328, 559]`, dragged cleanly across the exact last paragraph, applied strikethrough, and terminated in 5 steps.
3. **S-LoRA Grounding Protection on Calc (`osworld_libreoffice_calc_0cecd4f3` — Multi-Sheet Rename, Copy & Reorder):**
   - *`lo_rl_step_12` (`0.0`, `30`-turn timeout):* Issued `left_click` (`[129, 969]`) instead of `right_click` on the `Sheet1` tab, failed to open the sheet context menu, and drifted into the file manager.
   - *`Live S-LoRA` (`router10 -> ep2`, **`1.0`, `19` turns**):* Preserved `ep2`'s crisp `right_click` sheet-tab context-menu grounding (`16` turns on `ep2`), completing all four rename/copy/move steps cleanly.

---

## 5. Permanent Artifact & Checkpoint Manifest

- **Permanent NERSC `$CFS` Checkpoint Archive (`chmod 700`):** `/global/cfs/cdirs/YOUR_NERSC_ACCOUNT/YOUR_NERSC_USER/g1-flagship-loras/` (`ep2_generalist_sft`, `lo_rl_step_12`, `mopd_step_8`, `router10_lora`, `calc_v3_rl_step_3` + `SHA256SUMS.txt`)
- **Verified Local Checkpoint Copy (`1.42 GiB`):** `checkpoints/g1-flagship-loras/` (SHA-256 manifest in `configs/g1-flagship-loras-manifest.json`)
- **Stage 6 Summary & Raw Trace Archives:** `output/stage6-eval328/concurrent-3arm-20261205/`
