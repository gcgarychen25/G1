# Stage 6 Flagship Report — Concurrent Multi-Tenant S-LoRA `3 × 3 × eval328` (`3,000` Rollouts)

**Completed:** `2026-12-06 EST`  
**Machine-Readable Summary:** [eval328-concurrent-3arm-summary.json](eval328-concurrent-3arm-summary.json)  
**Turn-0 Router Validation Receipt:** [router10-lora-results.json](router10-lora-results.json)  
**Local OSWorld Trace Archives (`56 / 56` archives, `68.3 MiB`):** `slices/*/*/traces-text.tar.gz`  
**Local S-LoRA Serving & GPU Telemetry (`55,213` turns):** `telemetry/`  
**Perlmutter Full Turn/Token/Logprob/PNG Archive (`2.6 GB`):** `/pscratch/sd/u/YOUR_NERSC_USER/g1-stage6-eval328/concurrent-3arm-20261205/slora-capture/`

---

## 1. Experimental Protocol

- **Benchmark:** All `328` official uncontaminated `Lite.OSWorld` tasks across all 10 desktop domains (`desktop.use.highr.i1.reasoning.yaml`, `1920×1080`, `<think>` enabled, `T=0.0`, `max_new_tokens=2048`).
- **Symmetric Multi-Pass Design:** **`3` Arms × `3` Passes (`seeds 42, 43, 44`) = `2,952` official rollouts**, plus `48` controlled `k=1` homogeneous single-LoRA baseline rollouts (`3,000` total desktop episodes).
- **Concurrent Shared-Base S-LoRA Architecture:** All 3 arms were evaluated **simultaneously** against **1 shared frozen `Qwen/Qwen3.5-4B` base** (`vLLM 0.34.0 --enable-lora`) co-hosting 4 `safe8 r=64` LoRA adapters (`364 MiB` each):
  1. `ep2` (`/pscratch/sd/u/YOUR_NERSC_USER/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter`)
  2. `lo_rl_step_12` (`/pscratch/sd/u/YOUR_NERSC_USER/g1-stage3-rl/lo-spec-grpo-20261129/adapters/rl_step_12`)
  3. `mopd_step_8` (`/pscratch/sd/u/YOUR_NERSC_USER/g1-stage5-mopd/mopd-3teacher-v2-20261205/adapters/mopd_step_8`)
  4. `router10` (`/pscratch/sd/u/YOUR_NERSC_USER/g1-stage6-eval328/router10-lora/adapter` — trained strictly on `1,842` unseen Stage-2 Step-0 `(screenshot + instruction)` pairs, `0` `eval328` overlap; `96.79%` family-disjoint 10-app accuracy, `98.57%` 3-expert dispatch accuracy).

---

## 2. Capability Benchmark (`n = 3` Full Passes Across All `328` Tasks)

| Arm / System (`1` Frozen `Qwen3.5-4B` Base) | `pass@1` (`mean ± std`) | `MER` (`mean ± std`) | `pass@3` Union | Per-Pass `pass@1` (`s42, s43, s44`) | Per-Pass `MER` (`s42, s43, s44`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Ref: `Qwen3.5-4B` Base + `<think>` (CUA-Lite)* | *`27.1%`* | *`28.50 ± 1.22%`* | — | — | — |
| *Ref: CUA-Lite `Qwen3.5-4B` Full-FT (`8.6 GiB`)* | *`44.8%`* | *`46.65 ± 0.11%`* | — | — | — |
| **Arm 1: Generalist LoRA SFT (`ep2`, `364 MiB`)** | `41.16 ± 1.33%` | `42.74 ± 1.35%` | `53.96%` (`177/328`) | `[42.68%, 40.24%, 40.55%]` | `[44.24%, 41.64%, 42.34%]` |
| **Arm 2: Single RL LoRA (`lo_rl_step_12`, `364 MiB`)** | **`41.77 ± 1.06%`** | **`43.44 ± 0.99%`** | `52.44%` (`172/328`) | `[42.99%, 41.16%, 41.16%]` | `[44.58%, 42.90%, 42.84%]` |
| **Arm 3: Live 3-Expert S-LoRA (`ep2 + lo_s12 + mopd_s8`)** | **`42.89 ± 1.99%`** | **`44.28 ± 1.64%`** | `53.66%` (`176/328`) | `[40.85%,` **`44.82%`**, `42.99%]` | `[42.90%,` **`46.09%`**, `43.86%]` |

- **Paired Pass-Level Deltas (`n = 3`):**
  - `Single RL LoRA - Generalist SFT`: **`+0.61 ± 0.31 pp`** *(positive on `3 / 3` passes)*
  - `Live 3-Expert S-LoRA - Single RL LoRA`: **`+1.12 ± 2.97 pp`**
  - `Live 3-Expert S-LoRA - Generalist SFT`: **`+1.73 ± 3.26 pp`**

### Per-Domain `pass@1` (`mean ± std`, `n = 3` Passes)

| Domain (`N` Tasks) | Arm 1: `ep2` (SFT) | Arm 2: `lo_rl_step_12` (Single RL) | Arm 3: **Live 3-Expert S-LoRA** | Assigned S-LoRA Expert |
| :--- | :---: | :---: | :---: | :--- |
| `libreoffice_writer` (`22`) | `40.91 ± 9.09%` | `48.48 ± 9.46%` | **`57.58 ± 2.62%`** | `mopd_step_8` |
| `libreoffice_calc` (`46`) | `32.61 ± 2.18%` | `30.43 ± 2.18%` | **`34.78 ± 2.18%`** | `ep2` |
| `libreoffice_impress` (`47`) | `50.36 ± 2.45%` | **`51.77 ± 1.23%`** | `47.52 ± 6.50%` | `lo_rl_step_12` |
| `multi_apps` (`90`) | `22.96 ± 1.28%` | `22.22 ± 1.92%` | **`23.33 ± 1.11%`** | `lo_rl_step_12` |
| `vs_code` (`18`) | `55.56 ± 5.56%` | `62.96 ± 11.56%` | **`70.37 ± 3.20%`** | `lo_rl_step_12` |
| `os` (`19`) | `66.66 ± 8.04%` | **`75.44 ± 10.96%`** | `71.93 ± 8.04%` | `lo_rl_step_12` |
| `thunderbird` (`14`) | `61.91 ± 10.91%` | `61.90 ± 8.25%` | **`64.29 ± 7.15%`** | `lo_rl_step_12` |
| `gimp` (`16`) | **`58.33 ± 9.55%`** | `56.25 ± 6.25%` | **`58.33 ± 3.61%`** | `ep2` |
| `chrome` (`41`) | **`43.09 ± 1.41%`** | **`43.09 ± 11.53%`** | `40.65 ± 5.08%` | `ep2` |
| `vlc` (`15`) | **`55.56 ± 10.18%`** | `46.67 ± 6.67%` | `48.89 ± 3.85%` | `lo_rl_step_12` |

---

## 3. S-LoRA Multi-Tenant Systems Benchmark (`55,213` Live Multimodal Turns)

| Systems Metric | Measured Production Result | Notes |
| :--- | :---: | :--- |
| **Model-Weight VRAM (`1` Base + `4` `r=64` LoRAs)** | **`10.02 GiB`** vs. **`34.40 GiB`** (`4× 4B`) | **`3.43×` weight-VRAM compression** |
| **Single-`40 GB`-A100 Total HBM Footprint** | **`33,261 MiB`** (`32.48 GiB` / `40 GiB`) | Co-hosts all 4 adapters + `48` concurrent `32K`-ctx multimodal desktop KV slots (`80%` `p50` / `100%` `p95` GPU util); `4× 4B` OOMs |
| **Live Zero-Leakage `router10` Accuracy (`984` episodes)** | **`96.44%`** (10-app) / **`98.58%`** (`970/984` 3-expert) | **Zero routing regret (`-0.10 ± 1.27 pp`)** vs. oracle domain routing (`42.89%` live vs. `42.78%` oracle) |
| **Turn-0 `router10` Latency & Episode Amortization** | `748.0 ms` (`p50`) $\rightarrow$ **`1.12%` (`p50`)** episode overhead | `1.90%` mean overhead across full multi-turn trajectories |
| **Sticky-Replica Shared-ViT Turn-0 `TTFT` (`p50`)** | **`338.1 ms` (warm)** vs. **`489.6 ms` (cold)** | **`30.9%` (`-151.5 ms`) Turn-0 prefill speedup** at `95.99%` replica affinity |
| **Matched-Concurrency (`B`) Multi-LoRA `TPOT` (`p50`)** | `B=3`: `15.36` (`k=1`) / `16.96` (`k=2`) / `18.06 ms` (`k=3`)<br>`B=4`: `16.68` (`k=1`) / `18.43` (`k=2`) / `19.76 ms` (`k=3`)<br>`B=10`: `26.26` (`k=1`) / `27.11` (`k=2`) / `29.82` (`k=3`) / `32.65 ms` (`k=4`) | Only **`+3.2%` to `+18.5%` (`+0.9–3.6 ms/tok`)** heterogeneous Punica/SGMV decode overhead |
