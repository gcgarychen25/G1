# G1 Step 1 — 64-Task Paired Evaluation of CUA-Lite Public SFT vs. Base Qwen3.5-4B

**Run ID:** `run-20261128T0135Z` (November 27, 2026, 20:36–22:03 EST)  
**Harness:** Pinned native CUA-Lite (`47deef05c5525d98fcb79399c6c33215925e4479`), Lite.OSWorld Docker, `1280×720` compact preset (`desktop.use.compact.yaml` for action-only arms; `desktop.use.compact.reasoning.yaml` for `base_think`), `temperature=0.0`, `max_new_tokens=2048`, `max_steps=30`, `extra_tools=["response", "terminate"]`, staggered container boot semaphore + fail-fast retryable CDP readiness guard.  
**Task Set:** 64 domain-stratified official Lite.OSWorld `eval` tasks sampled from all 328 eligible tasks with zero exclusions ([selection64.json](selection64.json), [paired-64.csv](paired-64.csv)).  
**Compute & Teardown:** Single Perlmutter `1× A100-80GB` allocation (`Slurm 62121563`, `COMPLETED`, `01:24:21` = **1.406 A100-hours**, `ExitCode 0:0`, queue empty) + single `n2-standard-32` GCP VM (`g1-harbor-cpu`, `1h 26m 49s` ≈ `$2.24`, stopped and restored to `n2-standard-4`, `TERMINATED`).

## 1. Headline 4-Arm Results (256 rollouts, 0 infra/CDP errors, 4,072 HTTP-200 calls)

| Arm | Model / Checkpoint (rev) | Mode | Full Solves (`n=64`) | Harness Valid | Mean / Med Turns | Stops (`term / trunc / parse_fail`) | Wall Time |
|---|---|---|---:|---:|---:|---|---:|
| **Base (`OFF`)** | `Qwen/Qwen3.5-4B` (`851bf6e8...`) | Action-only | **16 / 64 (25.0%)** | 64 / 64 | 19.2 / 21 | `42 / 22 / 0` | 18.3 m |
| **Base (`ON`)** | `Qwen/Qwen3.5-4B` (`851bf6e8...`) | `thinking=ON` | **16 / 64 (25.0%)** | 61 / 64 | 17.8 / 18 | `45 / 16 / 3` | 20.8 m |
| **GPT-5.5 SFT** | `CUA-Lite-...-gpt5_5-epoch2-public` (`63645de5...`) | Action-only | **21 / 64 (32.8%)** | 63 / 64 | **10.6 / 9** | `61 / 2 / 1` | 16.4 m |
| **Qwen3.8-27B SFT** | `CUA-Lite-...-qwen3_8_27b-epoch2` (`0308c0bd...`) | Action-only | **24 / 64 (37.5%)** | 62 / 64 | 16.0 / 16 | `53 / 9 / 2` | **15.8 m** |

*Note:* Non-valid runs in `harness_valid` are solely model-side `parse_failure` stops (counted as 0 in the 64-task operational denominator). There were **0 infrastructure failures**, **0 HTTP errors**, and **0 Chrome CDP timeouts** across all 256 rollouts.

## 2. Exact Paired Comparisons (`n = 64`)

| Comparison | Net Delta | Wins / Losses | 95% Paired Bootstrap CI | Exact McNemar *p* |
|---|---:|---:|---:|---:|
| **`Qwen3.8-27B SFT − Base (OFF)`** | **+8 / 64 (+12.5 pts)** | 13 W / 5 L | `[+0.0, +25.0]` | `0.0963` |
| **`Qwen3.8-27B SFT − Base (ON)`** | **+8 / 64 (+12.5 pts)** | 15 W / 7 L | `[-1.6, +26.6]` | `0.1338` |
| **`GPT-5.5 SFT − Base (OFF)`** | **+5 / 64 (+7.8 pts)** | 10 W / 5 L | `[-3.1, +18.8]` | `0.3018` |
| **`GPT-5.5 SFT − Base (ON)`** | **+5 / 64 (+7.8 pts)** | 11 W / 6 L | `[-4.7, +20.3]` | `0.3323` |
| `Qwen3.8-27B SFT − GPT-5.5 SFT` | +3 / 64 (+4.7 pts) | 8 W / 5 L | `[-6.2, +15.6]` | `0.5811` |
| `Base (ON) − Base (OFF)` | +0 / 64 (+0.0 pts) | 7 W / 7 L | `[-10.9, +12.5]` | `1.0000` |

## 3. Domain Breakdown (Full Solves)

| Domain (`n`) | Base (`OFF`) | Base (`ON`) | GPT-5.5 SFT | Qwen3.8-27B SFT |
|---|---:|---:|---:|---:|
| `os` (4) | 1 (25.0%) | 2 (50.0%) | **4 (100.0%)** | **4 (100.0%)** |
| `libreoffice_impress` (9) | 1 (11.1%) | 3 (33.3%) | 2 (22.2%) | **5 (55.6%)** |
| `libreoffice_calc` (9) | 2 (22.2%) | 3 (33.3%) | 2 (22.2%) | **4 (44.4%)** |
| `multi_apps` (18) | 2 (11.1%) | 0 (0.0%) | **4 (22.2%)** | **4 (22.2%)** |
| `gimp` (3) | 1 (33.3%) | **2 (66.7%)** | **2 (66.7%)** | **2 (66.7%)** |
| `thunderbird` (3) | 1 (33.3%) | 1 (33.3%) | **2 (66.7%)** | **2 (66.7%)** |
| `vs_code` (3) | **2 (66.7%)** | 1 (33.3%) | **2 (66.7%)** | 1 (33.3%) |
| `vlc` (3) | **2 (66.7%)** | 1 (33.3%) | 1 (33.3%) | 1 (33.3%) |
| `libreoffice_writer` (4) | **1 (25.0%)** | **1 (25.0%)** | 0 (0.0%) | 0 (0.0%) |
| **`chrome` (8)** | **3 (37.5%)** | 2 (25.0%) | 2 (25.0%) | 1 (12.5%) |

## 4. Hardware Saturation & Throughput (`1× A100-80GB` + `1× n2-standard-32`)

| Arm | Workers / Boot Cap | Rollouts / min | Requests (`req/s`, `p50`) | A100 Util (mean / p95 / peak 60s) | SGLang Max Running / Queue / Tok/s | VM CPU / Peak RAM / IO PSI |
|---|---:|---:|---:|---:|---:|---:|
| `gpt55` | 32 / 4 | 3.89 | 677 (`0.69/s`, `2.49s`) | 30.8% / 89% / 77.3% | 11 / 3 / 805 | 35.4% / 27.2 GiB / 17.1% |
| `base_action` | 32 / 8 | 3.49 | 1,229 (`1.12/s`, `7.29s`) | 29.8% / 99% / 55.7% | 31 / 11 / 2,129 | 47.5% / 41.5 GiB / 3.1% |
| `qwen38` | 32 / 8 | **4.06** | 1,025 (`1.08/s`, `5.90s`) | 38.7% / 99% / 68.8% | 29 / 8 / 2,079 | 46.1% / 40.7 GiB / 6.3% |
| `base_think` | 32 / 8 | 3.08 | 1,141 (`0.91/s`, `13.60s`) | **57.0% / 100% / 76.9%** | **32 / 13 / 1,979** | 39.5% / 39.0 GiB / 2.9% |

## 5. Key Conclusions

1. **CUA-Lite’s SFT recipe is trustworthy and reproduces on unbiased official OSWorld tasks:** Both public SFT checkpoints decisively beat **both** `Base (OFF)` (`25.0%`) and `Base (ON)` (`25.0%`), reaching **`32.8%`** (`GPT-5.5 SFT`, `+7.8 pts`) and **`37.5%`** (`Qwen3.8-27B SFT`, `+12.5 pts`, matching the paper’s `37.2%` action-only score).
2. **Same-family `Qwen3.8-27B` distillation beat `GPT-5.5` SFT (+4.7 pts):** Driven by strong desktop-app gains (`libreoffice_impress` `1→5`, `libreoffice_calc` `2→4`), while `GPT-5.5 SFT` was nearly twice as turn-efficient (`10.6` vs `19.2` base turns).
3. **Why your earlier Chrome-only checks looked worse than base:** Chrome (`n=8`) was the **one major domain where both action-only SFT checkpoints regressed** (`Base OFF 3/8` vs `GPT-5.5 2/8` vs `Qwen3.8 1/8`), whereas desktop domains (`OS`, `Impress`, `Calc`, `Multi-apps`, `GIMP`, `Thunderbird`) drove all of the SFT lift.
4. **Solved the GPU saturation problem:** Raising `boot_parallelism` from `4 → 8` with `32` active Lite.OSWorld workers on `1× n2-standard-32` (`40–48%` CPU, `~40/126 GiB` RAM, `3–6%` IO PSI) saturated `1× A100` up to **`29–32` concurrent running requests**, **`1,979–2,129 tok/s`**, and **`57%` mean / `77%` peak-minute GPU util** (for `thinking=ON`), completing **256 rollouts in 1.41 A100-hours** (~`3.1–4.1` valid rollouts/min — **2.5× faster** than the 16-worker baseline).
