# Qwen4-35B-A3B Evaluation Suite Report (`entropy-audit-eval64`)

- **Timestamp (UTC):** `2026-12-08T04:40:40Z`
- **Reference Arm:** `ep0.25`
- **BF16 Retention Gate:** `>= 95.0%`

## Stage 7C Entropy Audit Recommendation

> **FALLBACK_NON_COLLAPSED:** Selected 'ep0.50' (status=FALLBACK_NON_COLLAPSED, eval64=17.19%, pass@k=17.19%, headroom=+0.0pp, rl_score=17.19, entropy=0.285193).

| Checkpoint | Epoch | Eval64 pass@1 | pass@k | Headroom | Entropy (nats) | Parse Valid | Prem. Done | Loop Collapse | Eligible | RL Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ep0.50` | 0.50 | 17.19% | 17.19% | +0.00pp | 0.285 | 100.0% | 100.0% | 0.4% | NO (premature_done=100.0% > 35.0%) | 17.19 |
| `ep0.25` | 0.25 | 10.94% | 10.94% | +0.00pp | 0.332 | 100.0% | 100.0% | 0.6% | NO (premature_done=100.0% > 35.0%) | 10.94 |

## Scoreboard

| Arm | Runs | Tasks | pass@1 (avg ± std) | Retention vs Ref | McNemar p | Parse Valid | Prem. Done | `<think>` Loop Collapse | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ep0.25` | 1 | 64 | **10.94%** | 100.00% (ref) | — | 100.0% | 100.0% | 0.6% | `REF` |
| `ep0.50` | 1 | 64 | **17.19%** | 157.13% (+6.25pp) | 0.2891 | 100.0% | 100.0% | 0.4% | `PASS` |

## Per-App Domain Breakdown

| Domain | `ep0.25` | `ep0.50` |
| :--- | :---: | :---: |
| `chrome` | 12.5% | 12.5% |
| `gimp` | 0.0% | 0.0% |
| `libreoffice_calc` | 22.2% | 11.1% |
| `libreoffice_impress` | 11.1% | 11.1% |
| `libreoffice_writer` | 0.0% | 25.0% |
| `multi_apps` | 0.0% | 5.6% |
| `os` | 50.0% | 50.0% |
| `thunderbird` | 33.3% | 33.3% |
| `vlc` | 0.0% | 66.7% |
| `vs_code` | 0.0% | 33.3% |
