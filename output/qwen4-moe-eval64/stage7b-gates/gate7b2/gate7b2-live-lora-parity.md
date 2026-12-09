# Stage 7B Live Parity Gate Report (Gate 7B.1 / 7B.2)

- **Generated (UTC):** `2026-12-07T04:43:55Z`
- **Endpoint:** `http://127.0.0.1:18500`
- **Overall Gate Status:** **`PASS`**

## Gate 7B.1: Exact `prompt_token_ids` Prefill vs. Live R1/R2 Decode

- **Status:** **`PASS`**
- **Turns / Tokens:** `8` turns / `1060` tokens
- **`token_id_match_rate`:** **`1.0`** (required `== 1.0`)
- **Mean / Median / P95 / Max `|Δlogp|`:** **`0.089681`** / `0.000134` / `0.348419` / `12.423383`
- **TIS `> 2.0`:** `0.001887` | **Verdict:** `PASS_WITH_TIS`

### R1 (MTP=off) vs. R2 (MTP=k3) Breakdown

| Arm | Turns | Tokens | `token_id_match_rate` | Mean `|Δlogp|` | Max `|Δlogp|` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **R1** | 4 | 407 | 1.0 | 0.120211 | 12.423383 |
| **R2** | 4 | 653 | 1.0 | 0.070652 | 4.47565 |

## Gate 7B.2: 0s LoRA Hot-Swap & Adapter Parity

| Adapter | Turns Scored | `vLLM(adapter)` vs `vLLM(base)` Mean `|Δlogp|` | PyTorch vs vLLM Mean `|Δlogp|` | Gate |
| :--- | :---: | :---: | :---: | :---: |
| `shared_backbone` | 8 | 0.050548 | — | **OK_HOTSWAP** |
| `all_linear_moe` | 8 | 0.06083 | — | **OK_HOTSWAP** |
