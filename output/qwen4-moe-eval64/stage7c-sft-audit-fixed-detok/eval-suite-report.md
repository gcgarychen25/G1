# Qwen4-35B-A3B Evaluation Suite Report (`entropy-audit-eval64`)

- **Timestamp (UTC):** `2026-12-08T05:41:30Z`
- **Reference Arm:** `ep0.25`
- **BF16 Retention Gate:** `>= 95.0%`

## Stage 7C Entropy Audit Recommendation

> **FALLBACK_NON_COLLAPSED:** Selected 'ep0.25' (status=FALLBACK_NON_COLLAPSED, eval64=54.69%, pass@k=54.69%, headroom=+0.0pp, rl_score=54.69, entropy=0.332449).

| Checkpoint | Epoch | Eval64 pass@1 | pass@k | Headroom | Entropy (nats) | Parse Valid | Prem. Done | Loop Collapse | Eligible | RL Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ep0.25` | 0.25 | 54.69% | 54.69% | +0.00pp | 0.332 | 100.0% | 76.0% | 0.6% | NO (premature_done=76.0% > 35.0%) | 54.69 |
| `ep0.50` | 0.50 | 48.44% | 48.44% | +0.00pp | 0.285 | 100.0% | 66.4% | 0.4% | NO (premature_done=66.4% > 35.0%) | 48.44 |

## Scoreboard

| Arm | Runs | Tasks | pass@1 (avg ± std) | Retention vs Ref | McNemar p | Parse Valid | Prem. Done | `<think>` Loop Collapse | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ep0.25` | 1 | 64 | **54.69%** | 100.00% (ref) | — | 100.0% | 76.0% | 0.6% | `REF` |
| `ep0.50` | 1 | 64 | **48.44%** | 88.57% (-6.25pp) | 0.3438 | 100.0% | 66.4% | 0.4% | `FAIL` |

## Per-App Domain Breakdown

| Domain | `ep0.25` | `ep0.50` |
| :--- | :---: | :---: |
| `chrome` | 50.0% | 37.5% |
| `gimp` | 66.7% | 66.7% |
| `libreoffice_calc` | 55.6% | 55.6% |
| `libreoffice_impress` | 44.4% | 44.4% |
| `libreoffice_writer` | 50.0% | 50.0% |
| `multi_apps` | 44.4% | 44.4% |
| `os` | 75.0% | 25.0% |
| `thunderbird` | 66.7% | 66.7% |
| `vlc` | 66.7% | 66.7% |
| `vs_code` | 100.0% | 66.7% |
