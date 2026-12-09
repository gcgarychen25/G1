# Qwen4-35B-A3B Evaluation Suite Report (`eval64-arms`)

- **Timestamp (UTC):** `2026-12-09T14:09:26Z`
- **Reference Arm:** `ptq_w4a16`
- **BF16 Retention Gate:** `>= 95.0%`

## Scoreboard

| Arm | Runs | Tasks | pass@1 (avg ± std) | Retention vs Ref | McNemar p | Parse Valid | Prem. Done | `<think>` Loop Collapse | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ptq_w4a16` | 1 | 64 | **46.88%** | 100.00% (ref) | — | 100.0% | 85.3% | 0.5% | `REF` |
| `static_qad_w4a16` | 1 | 64 | **53.12%** | 113.31% (+6.24pp) | 0.3438 | 100.0% | 71.0% | 0.6% | `PASS` |
| `onpolicy_qad_w4a16` | 1 | 64 | **48.44%** | 103.33% (+1.56pp) | 1.0000 | 100.0% | 72.6% | 0.1% | `PASS` |

## Per-App Domain Breakdown

| Domain | `ptq_w4a16` | `static_qad_w4a16` | `onpolicy_qad_w4a16` |
| :--- | :---: | :---: | :---: |
| `chrome` | 37.5% | 37.5% | 37.5% |
| `gimp` | 66.7% | 100.0% | 100.0% |
| `libreoffice_calc` | 55.6% | 33.3% | 44.4% |
| `libreoffice_impress` | 33.3% | 55.6% | 33.3% |
| `libreoffice_writer` | 50.0% | 50.0% | 25.0% |
| `multi_apps` | 33.3% | 44.4% | 50.0% |
| `os` | 50.0% | 75.0% | 50.0% |
| `thunderbird` | 66.7% | 66.7% | 33.3% |
| `vlc` | 66.7% | 66.7% | 66.7% |
| `vs_code` | 100.0% | 100.0% | 100.0% |
