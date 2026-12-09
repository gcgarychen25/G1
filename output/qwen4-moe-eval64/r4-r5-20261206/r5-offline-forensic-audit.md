# Stage 7A → 7B R5 Logprob Drift Forensic Audit

- **Classification:** **`TOKENIZATION_SHIFT_ARTIFACT`**
- **Tokenization-Shift Artifact:** `True` | **Genuine Numerical/Routing Drift:** `False`
- **Summary:** R5 `C1 prefill vs R1/R2 live decode` red flag (mean |Δlogp|=0.4961, max=56.53) is a TOKENIZATION-SHIFT ARTIFACT: token_id_match_rate=0.0136 (16/16 turns < 95% aligned), whereas cross-config vLLM parity had token_id_match_rate=1.0 and median |Δlogp|=0.000372. Additionally, 34 spurious space tokens (`220`) before Qwen4 special tokens were found across 16/16 turns.
- **Next Step:** Pass exact `prompt_token_ids + output_token_ids` directly to `/prompt_logprobs` (zero string re-tokenization) and run Stage 7B Gate 7B.1 (`--mode live-parity-gate`) to confirm token_id_match_rate == 1.0 and mean |Δlogp| < 0.10.

## 1. Prefill vs. Live Decode Alignment Check

| Metric | Value |
| :--- | :--- |
| BF16 Config | `C1` |
| Turns Compared / Tokens | `16` turns / `3541` tokens |
| Aggregate `token_id_match_rate` | **`0.013555`** |
| Per-Turn Match Rate (min / mean / max) | `0.0046` / `0.020269` / `0.0417` |
| Turns `< 95%` Aligned / `100%` Aligned | `16` / `0` |
| Mean / Median / P95 / Max `|Δlogp|` | `0.496065` / `0.036325` / `1.022873` / `56.53125` |
| TIS `> 2.0` / Verdict | `0.032194` / **`HIGH_DRIFT_REVIEW`** |

## 2. Token-Stream Forensics (`r5-vllm-prompt-logprobs.json`)

- **Configs Scanned:** `['C1', 'C2', 'C3', 'C4', 'C5']` (100% identical re-tokenized `token_ids` across all configs: `True`)
- **Spurious Space (`220`) Before Special Tokens:** `34` occurrences across `16/16` turns (`{'</think>': 13, '</tool_call>': 16, '<tool_call>': 5}`)
- **Logprob at Spurious Space (`220`):** mean=`-15.7321`, min=`-56.5312`
- **Extreme Negative Logprobs (`lp < -10`) Near Spurious Space:** `45/53` (`0.8491`)

### Cross-Config Parity: Raw vs. Excluding Spurious `220 + special` Boundaries

| Pair | Raw Mean `|Δlogp|` (Max) | Clean Mean `|Δlogp|` (Max) | Clean Median | Clean TIS `> 2.0` | Clean Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C1_vs_C4` | 0.097852 (21.343143) | **0.059804** (5.056344) | 0.000284 | 0.005471 | **PASS_WITH_TIS** |
| `bf16_C2_vs_C3` | 0.101266 (12.673677) | **0.049088** (8.171333) | 0.000227 | 0.006047 | **PASS_TIGHT** |
| `bf16_C1_vs_C3` | 0.084076 (17.236177) | **0.048045** (3.048539) | 0.000233 | 0.004895 | **PASS_TIGHT** |
| `fp8_C4_vs_C5` | 0.092011 (15.0625) | **0.05466** (3.992784) | 0.00021 | 0.00691 | **PASS_WITH_TIS** |

## 3. R1 (MTP=off) vs. R2 (MTP=k3) Stratification

- _No per-turn arm/served_name metadata found in roofline-results.json (pass --parity-fixture with turn arm metadata to stratify R1 vs R2)._
