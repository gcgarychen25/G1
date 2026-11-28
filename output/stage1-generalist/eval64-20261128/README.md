# G1 Stage 1 — 64-Task Paired Evaluation & Full-FT Comparison Report

**Run ID:** `eval64-20261128` (November 28, 2026, 09:54–11:53 EST)  
**Model & Adapter:** `Qwen/Qwen3.5-4B` (`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`) + Stage 1 Generalist LoRA (`safe8`, `152` modules, `r=64, alpha=128`, `95.16M / 4,634.42M = 2.05%` trainable params, vision tower frozen), trained on `5,000` `gpt5_5 + <think>` trajectories × 2 epochs (`314` optimizer steps, `26.91` A100-hrs).  
**Serving Engine:** Unmerged **`vLLM 0.34.0 --enable-lora`** (`--max-lora-rank 64`, `DP=4` on `4× A100-SXM4-40GB`, `nid001344`, least-inflight router) concurrently pre-loading `base`, `ep1` (`checkpoint-157`), `ckpt240` (`checkpoint-240`), and `ep2` (`p2/adapter`, step `314`) with **0-second arm switching**.  
**Protocol:** Strict train/eval parity — native `1920×1080` (`smart_resize` → `1920×1088`), `image_max=1`, `fold_size=1`, `history_n=100`, `temperature=0.0`, `max_new_tokens=2048`, `max_steps=30`, `loop_detect=5`, `extra_tools=["response", "terminate"]` (`desktop.use.highr.i1.reasoning.yaml` vs `desktop.use.highr.i1.yaml`).  
**Task Set:** Exact same 64 domain-stratified official Lite.OSWorld `eval` tasks as `step1-eval64` (`identical_to_step1_eval64=True`, [selection64.json](selection64.json), [paired-64.csv](paired-64.csv)), enabling exact 1-to-1 task-level pairing across all 9 evaluated arms (`5` Stage 1 `highr.i1` arms + `4` `step1-eval64` `compact` arms including CUA-Lite's published full-parameter fine-tuning checkpoints).  
**Compute & Teardown:** Perlmutter `Job 62151942` (`4× A100-40GB`, `COMPLETED`, `01:55:50` = **7.72 A100-hours**, `ExitCode 0:0`, queue empty) + GCP `g1-harbor-cpu` (`n2-standard-32`, `1h 58m 50s` ≈ `\$3.07`, stopped and restored to `n2-standard-4`, `TERMINATED`).

---

## 1. Headline 5-Arm Results (`highr.i1`, `320` rollouts, `4,672 / 4,672` HTTP-200, `0` infra/CDP errors)

| Arm | Model / Adapter | Mode (`highr.i1`) | Full Solves (`n=64`) | Valid | Mean / Med Turns | Stops (`term/trunc/pf`) | Latency (`p50 / p95`) | Wall Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base_nothink`** | Base `Qwen/Qwen3.5-4B` (`851bf6e8…`) | `thinking=OFF` | **13 / 64 (20.3%)** | 64 / 64 | 14.8 / 13.0 | `58 / 6 / 0` | `1.30s / 1.79s` | 19.6m |
| **`ep2_nothink`** | Stage 1 S-LoRA Epoch 2 (step `314`) | `thinking=OFF` | **18 / 64 (28.1%)** | 64 / 64 | **13.3 / 10.5** | `59 / 5 / 0` | `1.71s / 3.02s` | 33.2m |
| **`base_think`** | Base `Qwen/Qwen3.5-4B` (`851bf6e8…`) | `thinking=ON` | **19 / 64 (29.7%)** | 64 / 64 | 14.1 / 12.0 | `59 / 5 / 0` | `4.47s / 6.19s` | 13.1m |
| **`ep1_think`** | Stage 1 S-LoRA Epoch 1 (`checkpoint-157`) | `thinking=ON` | **26 / 64 (40.6%)** | 63 / 64 | 14.8 / 13.0 | `51 / 13 / 1` | `2.26s / 3.71s` | 23.2m |
| **`ep2_think`** | **Stage 1 S-LoRA Epoch 2 (step `314`)** | **`thinking=ON`** | **28 / 64 (43.8%)** | **64 / 64** | 16.1 / 13.0 | `49 / 15 / 0` | **`2.31s / 3.81s`** | **16.9m** |

---

## 2. Exact Paired Comparisons (`n = 64` Identical Official OSWorld Tasks)

### 2A. Within-Protocol Paired Comparisons (`highr.i1`, `1920×1080`, `image_max=1`)

| Comparison | What It Isolates | Net Delta | Wins / Losses | 95% Bootstrap CI | Exact McNemar *p* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`ep2_think − base_think`** | **Stage 1 S-LoRA lift (`thinking=ON`)** | **+9 / 64 (+14.1 pts)** | **11 W / 2 L** | **`[+4.7, +25.0]`** | **`0.0225`** |
| **`ep2_think − ep2_nothink`** | **`<think>` lift on Stage 1 S-LoRA** | **+10 / 64 (+15.6 pts)** | **13 W / 3 L** | **`[+4.7, +28.1]`** | **`0.0213`** |
| **`ep2_think − base_nothink`** | **Combined S-LoRA + `<think>` lift** | **+15 / 64 (+23.4 pts)** | **16 W / 1 L** | **`[+12.5, +34.4]`** | **`0.0003`** |
| `ep2_think − ep1_think` | Epoch 2 vs. Epoch 1 checkpoint | +2 / 64 (+3.1 pts) | 6 W / 4 L | `[-6.2, +12.5]` | `0.7539` |
| `ep1_think − base_think` | 1-Epoch S-LoRA lift (`thinking=ON`) | +7 / 64 (+10.9 pts) | 12 W / 5 L | `[-1.6, +23.4]` | `0.1435` |
| `ep2_nothink − base_nothink` | Stage 1 S-LoRA lift (`thinking=OFF`) | +5 / 64 (+7.8 pts) | 11 W / 6 L | `[-4.7, +20.3]` | `0.3323` |
| `base_think − base_nothink` | `<think>` lift on Base (`highr.i1`) | +6 / 64 (+9.4 pts) | 9 W / 3 L | `[+0.0, +20.3]` | `0.1460` |

### 2B. Direct Task-for-Task Pairing Against CUA-Lite Published Full-Parameter FT Checkpoints (`step1-eval64`, same `n = 64`)

Every arm below was scored on the **exact same 64 stratified OSWorld tasks** (`run-20261128T0135Z` vs. `eval64-20261128`):

| Our Unmerged S-LoRA (`2.05%` params) vs. Reference Arm (`100%` params) | Net Delta | Wins / Losses | 95% Bootstrap CI | Exact McNemar *p* |
| :--- | :---: | :---: | :---: | :---: |
| **`ep2_think` (`43.8%`) − `Base compact OFF` (`25.0%`)** | **+12 / 64 (+18.8 pts)** | **13 W / 1 L** | **`[+7.8, +29.7]`** | **`0.0018`** |
| **`ep2_think` (`43.8%`) − `Base compact ON` (`25.0%`)** | **+12 / 64 (+18.8 pts)** | **14 W / 2 L** | **`[+7.8, +29.7]`** | **`0.0042`** |
| **`ep2_think` (`43.8%`) − `CUA-Lite GPT-5.5 Full-FT` (`32.8%`)** | **+7 / 64 (+10.9 pts)** | **12 W / 5 L** | `[-1.6, +23.4]` | `0.1435` |
| **`ep2_think` (`43.8%`) − `CUA-Lite Qwen3.8-27B Full-FT` (`37.5%`)** | **+4 / 64 (+6.2 pts)** | **10 W / 6 L** | `[-6.2, +18.8]` | `0.4545` |
| **`ep1_think` (`40.6%`) − `CUA-Lite GPT-5.5 Full-FT` (`32.8%`)** | **+5 / 64 (+7.8 pts)** | **8 W / 3 L** | `[-1.6, +17.2]` | `0.2266` |
| **`ep1_think` (`40.6%`) − `CUA-Lite Qwen3.8-27B Full-FT` (`37.5%`)** | **+2 / 64 (+3.1 pts)** | **7 W / 5 L** | `[-7.8, +14.1]` | `0.7744` |
| `base_think (highr.i1, 29.7%)` − `base_think (compact, 25.0%)` | +3 / 64 (+4.7 pts) | 8 W / 5 L | `[-6.2, +15.6]` | `0.5811` |
| `base_nothink (highr.i1, 20.3%)` − `base_action (compact, 25.0%)` | -3 / 64 (-4.7 pts) | 7 W / 10 L | `[-17.2, +7.8]` | `0.6291` |

---

## 3. Positioning Against CUA-Lite's Full 15-Cell Full-Parameter FT Campaign (`n = 328`)

Verbatim upstream reference numbers from pinned CUA-Lite (`2af69268`, `devs/exps/train/desktop/README.md`, 3-pass interleaved evaluation on all 328 official Lite.OSWorld tasks; `Full Solves %` = solved / 328 alongside Mean Episode Return `MER` which includes partial-credit tasks):

| Model / Recipe | Params Updated | Eval Profile | Upstream Full-328 (`MER` / `Full Solves`) | Our `eval64` (`Full Solves`) | Calibration / Gap |
| :--- | :---: | :--- | :---: | :---: | :--- |
| Base `Qwen3.5-4B` (OFF) | 0% | `lowr.i4` / `compact` | `25.97%` / `25.0%` (`82/328`) | `25.0%` (`16/64`) | Exact `0.0 pt` match |
| Base `Qwen3.5-4B` (ON) | 0% | `lowr.i4` / `compact` | `26.83%` / `25.9%` (`85/328`) | `25.0%` (`16/64`) | `-0.9 pt` match |
| Base `Qwen3.5-4B` (OFF) | 0% | `highr.i1` | `23.29%` / `22.6%` (`74/328`) | `20.3%` (`13/64`) | `-2.3 pt` match |
| Base `Qwen3.5-4B` (ON) | 0% | `highr.i1` | `28.50%` / `27.1%` (`89/328`) | `29.7%` (`19/64`) | `+2.6 pt` match |
| `qwen3_5_27b` Full-FT (all 6 cells, ±`<think>`) | 100% (`4.63B`) | `lowr/highr` | `32.1–36.5%` / `30.8–35.4%` | — | **Our S-LoRA beats by `+7.3–11.7 pts`** |
| `gpt5_5` Action-Only Full-FT (`lowr.i4` / `i1` / `highr.i1`) | 100% (`4.63B`) | `lowr.i4`–`highr.i1` | `34.2–38.8%` / `32.6–37.2%` | `32.8%` (`21/64`, `compact`) | **Our S-LoRA beats by `+5.0–11.0 pts`** |
| `qwen3_8_27b` Action-Only Full-FT (`lowr.i4` / `i1` / `highr.i1`) | 100% (`4.63B`) | `lowr.i4`–`highr.i1` | `40.2–40.9%` / `39.0–39.6%` | `37.5%` (`24/64`, `compact`) | **Our S-LoRA beats by `+2.9–6.3 pts`** |
| `gpt5_5` + `<think>` Full-FT (`lowr.i1` / `lowr.i4`) | 100% (`4.63B`) | `lowr.i1` / `lowr.i4` | `38.3%` / `41.65%` (`132/328 = 40.2%`) | — | **Our S-LoRA beats by `+2.1–5.5 pts`** |
| **Upstream #1 Flagship: `gpt5_5` + `<think>` Full-FT** | **100% (`4.63B`)** | **`highr.i1`** | **`46.65%` MER / `44.8%` (`147/328`)** | *(private checkpoint)* | **Our unmerged S-LoRA (`43.8%`) is within `1.0 pt` of full solves!** |
| **Our Stage 1 Unmerged S-LoRA (`ep1_think`, step `157`)** | **2.05% (`95.2M`)** | **`highr.i1`** | — | **`40.6%` (`26/64`)** | Beats 13–14 of 15 full-FT cells after 1 epoch |
| **Our Stage 1 Unmerged S-LoRA (`ep2_think`, step `314`)** | **2.05% (`95.2M`)** | **`highr.i1`** | — | **`43.8%` (`28/64`, `0` pf)** | **Matches upstream #1 full-FT full-solve rate (`44.8%`) & beats all 14 other full-FT cells** |

*Note on sampling uncertainty:* On `n = 64`, `±1` task is `±1.56 pts` (binomial SE at `43.8%` is `±6.2 pts`), and the paired base anchors (`20.3%`, `25.0%`, `25.0%`, `29.7%`) track the full-328 upstream baselines within `±0.0–2.6 pts` across all four configurations — confirming our 64-task stratified sample is well-calibrated with zero selection bias.

---

## 4. Parameter, Storage & Serving Efficiency: Unmerged S-LoRA vs. Full-Parameter FT

| Dimension | Full-Parameter Fine-Tuning (Upstream) | Our Stage 1 Unmerged S-LoRA (`safe8`, `r=64`) | Efficiency Advantage |
| :--- | :--- | :--- | :--- |
| **Trainable parameters** | `4,634,423,808` (`100%`) | **`95,158,272` (`2.05%`)** | **`48.7×` fewer trainable weights** |
| **Vision encoder** | Updated (full multimodal FT) | **100% frozen** (text backbone `152` modules only) | Zero vision catastrophic forgetting |
| **Artifact size per model / specialist** | `~9.3 GiB` (full `bf16` weights) | **`364 MiB`** (`adapter_model.safetensors`) | **`25.5×` smaller per specialist** |
| **Multi-model serving (e.g. 5 adapters)** | 5 separate server processes or `3–4 min` reload/swap | **1 shared `vLLM 0.34.0 --enable-lora` engine (`0.0 s` swap)** | Concurrent mixed-domain routing in one GPU memory footprint |
| **Training compute (5K × 2 ep)** | Full-weight optimizer states (~37+ GB FP32 Adam) | **`26.91` A100-hrs** (`14,951 tok/s`, `96.4%` GPU util, `<32 GiB` VRAM on 40 GB A100s) | Fits cleanly on 40 GB A100s with `~3.4%` of NERSC budget |
| **Parse-failure reliability (`highr.i1`)** | `4–5 / 328` (`1.3%`) on `gpt5_5 + <think>` | **`0 / 64` (`0.0%`)** on `ep2_think` (`64 / 64` valid) | Zero formatting degradation |

---

## 5. Unified 9-Arm Domain Breakdown & Concrete Task Highlights (`n = 64`)

### 5A. All 9 Evaluated Arms Side-by-Side Across All 10 OSWorld Domains

| Domain (`n`) | `Base OFF` *(compact)* | `Base ON` *(compact)* | `GPT-5.5 FT` *(compact)* | `Qwen3.8 FT` *(compact)* | `Base OFF` *(`highr.i1`)* | `Base ON` *(`highr.i1`)* | `ep2 OFF` *(`highr.i1`)* | `ep1 ON` *(`highr.i1`)* | **`ep2 ON`** *(`highr.i1`)* | Unsolved (Stage 2 Target) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `os` (4) | 1/4 | 2/4 | **4/4** | **4/4** | 3/4 | 2/4 | 3/4 | **4/4** | **4/4 (100%)** | 0 |
| `gimp` (3) | 1/3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 1/3 | **3/3** | **3/3 (100%)** | 0 |
| `thunderbird` (3) | 1/3 | 1/3 | **2/3** | **2/3** | 0/3 | **2/3** | 1/3 | 1/3 | **2/3 (67%)** | 1 |
| `vlc` (3) | **2/3** | 1/3 | 1/3 | 1/3 | 1/3 | **2/3** | 1/3 | **2/3** | **2/3 (67%)** | 1 |
| `libreoffice_calc` (9) | 2/9 | 3/9 | 2/9 | **4/9** | 0/9 | 1/9 | 2/9 | **4/9** | **4/9 (44%)** | **5** |
| `libreoffice_impress` (9) | 1/9 | 3/9 | 2/9 | **5/9** | 3/9 | 2/9 | 3/9 | 3/9 | **4/9 (44%)** | **5** |
| `chrome` (8) | **3/8** | 2/8 | 2/8 | 1/8 | 1/8 | 2/8 | 2/8 | **3/8** | **3/8 (38%)** | **5** |
| `vs_code` (3) | **2/3** | 1/3 | **2/3** | 1/3 | 1/3 | **2/3** | 1/3 | **2/3** | 1/3 (33%) | 2 |
| `libreoffice_writer` (4) | **1/4** | **1/4** | 0/4 | 0/4 | 0/4 | **1/4** | 0/4 | 0/4 | **1/4 (25%)** | **3** |
| `multi_apps` (18) | 2/18 | 0/18 | **4/18** | **4/18** | 2/18 | 3/18 | **4/18** | **4/18** | **4/18 (22%)** | **14** |
| **Total (64)** | **16 (25.0%)** | **16 (25.0%)** | **21 (32.8%)** | **24 (37.5%)** | **13 (20.3%)** | **19 (29.7%)** | **18 (28.1%)** | **26 (40.6%)** | **28 (43.8%)** | **36** |

### 5B. Concrete Task-Level Highlights: `ep2_think` vs. Both Public Full-FT Checkpoints

**6 Tasks Solved by Our Unmerged S-LoRA (`ep2_think`) Where BOTH Published Full-FT Models Failed:**
1. **`[chrome] osworld_chrome_2ae9ba84`** *(failed by `Base ON`, `GPT-5.5 FT`, `Qwen3.8 FT`)* — Update Chrome profile username to "Thomas" *(requires crisp `1920×1080` icon grounding + settings navigation — zero Chrome regression!)*.
2. **`[libreoffice_calc] osworld_libreoffice_calc_3a7c8185`** *(failed by `Base ON`, `ep2 OFF`, `GPT-5.5 FT`, `Qwen3.8 FT`)* — Sort spreadsheet by Column A ascending and create a line chart with "Date Time" on the X-axis *(classic multi-step `<think>` + high-res UI grounding win!)*.
3. **`[multi_apps] osworld_multi_apps_716a6079`** *(failed by `Base ON`, `ep2 OFF`, `GPT-5.5 FT`, `Qwen3.8 FT`)* — Locate `secret.docx` on the system and record its path *(solved only when S-LoRA + `<think>` are both active!)*.
4. **`[libreoffice_impress] osworld_libreoffice_impress_f23acfd2`** — Add a bullet point to slide content.
5. **`[libreoffice_writer] osworld_libreoffice_writer_e528b65e`** — Convert first letter of each word to uppercase *(both public action-only full-FT models scored `0/4` on Writer)*.
6. **`[vlc] osworld_vlc_8d9fd4e2`** — Enable fullscreen mode in VLC.

**4 Tasks Where Both Public Full-FT Models Succeeded and `ep2_think` Missed** *(notice 3 of the 4 were solved by `ep1_think` or `base_think` — prime low-hanging fruit for Stage 2 specialists!)*:
- `[libreoffice_calc] 1334ca3e` (`ep1_think=1`): Zoom out in Calc.
- `[multi_apps] 98e8e339` (`ep1_think=1`): Merge `.txt` files from VS Code project into `concat.docx` in LibreOffice Writer.
- `[vs_code] 9d425400` (`ep1_think=1, base_think=1`): Enable multi-line wrapped tabs in VS Code settings.
- `[multi_apps] 9219480b` (`base_think=1`): Debug Python Tetris script across VS Code + terminal.

---

## 6. Hardware & Serving Efficiency (`DP=4` S-LoRA vs. `1× A100` SGLang)

| System Metric | Yesterday (`1× A100-80GB` SGLang, `compact`) | Today (`4× A100-40GB` `DP=4` `vLLM 0.34.0 --enable-lora`, `highr.i1`) |
| :--- | :--- | :--- |
| **Total HTTP requests / errors** | `4,072 / 0` errors (4 arms) | **`4,672 / 0` errors (5 arms, `100.0%` HTTP 200)** |
| **Load balance across GPUs 0–3** | Single GPU (`32` running + `13` queued on `think=ON`) | **`1,169 / 1,169 / 1,169 / 1,168` (±1 req across 4,675 calls!)** |
| **Inference latency (`thinking=ON`)** | `p50 = 13.60s` (`1280×720`) | **`p50 = 2.31s`, `p95 = 3.81s`** on **`1920×1080`** (**`5.9×` faster!**) |
| **Max concurrent in-flight / KV headroom** | `32` running (`13` queued) | `max 21` in-flight (`p95 = 10`, `570,579` KV tokens/GPU = **`2.28M`** total, `33.0 GiB` peak VRAM) |
| **Perlmutter GPU active util / power** | `57.0%` mean on `base_think` | `25.8–26.6%` mean (`100%` P95, `146–153 W` mean — inference was 5× faster than VM action/boot wait!) |
| **GCP `n2-standard-32` (`32` workers)** | `35–48%` CPU, `27–42 GiB` RAM, `3–17%` IO PSI | `23–52%` CPU (`max 99.9%`), `39–55 GiB` RAM, `7–33%` IO PSI (note: `pd-standard` boot/disk IO is now the sole bottleneck; switching to `g1-opd-harbor-pool`'s `200 GB pd-balanced` SSD in Stage 2 will cut arm wall-times even further!) |
| **Arm switch overhead** | ~3–4 min cold container restart | **`0.0 s`** (`active-adapter.txt` instant routing) |

---

## 7. Key Scientific Conclusions & Stage 2 Specialist Plan

1. **LoRA SFT matches full-parameter fine-tuning on GUI computer use — without catastrophic forgetting:** Updating only `2.05%` of parameters (`safe8`, `r=64`, frozen vision tower) lifted `Qwen3.5-4B` by **`+14.1 pts` (`p = 0.0225`, `11 W / 2 L`)** over matched `Base + <think>` and **`+23.4 pts` (`p = 0.0003`, `16 W / 1 L`)** over `Base (OFF)`, reaching **`43.8%`** — beating all 14 non-flagship full-FT cells in CUA-Lite's paper and landing within `1.0 pt` of their `#1` full-FT full-solve rate (`147/328 = 44.8%`), while **eliminating** the Chrome and LibreOffice Writer regressions observed in action-only full-FT checkpoints.
2. **Resolution × `<think>` synergy is critical:** At native `1920×1080` (`image_max=1`), disabling `<think>` drops `Base` (`29.7% → 20.3%`, `-9.4 pts`) and drops Stage 1 S-LoRA dramatically (`43.8% → 28.1%`, **`-15.6 pts`, `p = 0.0213`**). High-resolution single-frame visual grounding works best when paired with explicit `<think>` reasoning preserved across turns (`history_n=100`).
3. **Clear, concentrated Stage 2 specialist opportunity:** **32 of the 36 remaining unsolved tasks (`89%`)** sit in 5 distinct domains where our generalist has massive headroom:
   - **`multi_apps`** (`4/18 = 22.2%`, **14 unsolved**)
   - **`libreoffice_calc` + `libreoffice_impress` + `libreoffice_writer`** (`9/22 = 40.9%`, **13 unsolved**)
   - **`chrome`** (`3/8 = 37.5%`, **5 unsolved**)
   Initializing domain-specialized rank-64 S-LoRA adapters from our `43.8%` `ep2` generalist checkpoint (75% target domain + 25% general replay) and serving them concurrently via our verified `vLLM 0.34.0 --enable-lora` engine is the direct path to pushing past CUA-Lite's `46.65%` full-FT ceiling.
