# Stage 7B Live Parity Gate Report (Gate 7B.1 / 7B.2)

- **Generated (UTC):** `2026-12-07T02:50:25Z`
- **Endpoint:** `http://127.0.0.1:18500`
- **Overall Gate Status:** **`PASS`**

## Gate 7B.1: Exact `prompt_token_ids` Prefill vs. Live R1/R2 Decode

- **Status:** **`PASS`**
- **Turns / Tokens:** `16` turns / `3541` tokens
- **`token_id_match_rate`:** **`1.0`** (required `== 1.0`)
- **Mean / Median / P95 / Max `|Δlogp|`:** **`0.082082`** / `0.000372` / `0.310536` / `23.273438`
- **TIS `> 2.0`:** `0.000282` | **Verdict:** `PASS_WITH_TIS`

### R1 (MTP=off) vs. R2 (MTP=k3) Breakdown

| Arm | Turns | Tokens | `token_id_match_rate` | Mean `|Δlogp|` | Max `|Δlogp|` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **R1** | 7 | 1137 | 1.0 | 0.107357 | 23.273438 |
| **R2** | 9 | 2404 | 1.0 | 0.070128 | 18.831191 |
