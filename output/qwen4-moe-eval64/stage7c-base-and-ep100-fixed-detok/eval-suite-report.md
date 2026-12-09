# Qwen4-35B-A3B Evaluation Suite Report (`eval64-arms`)

- **Timestamp (UTC):** `2026-12-08T15:18:39Z`
- **Reference Arm:** `base`
- **BF16 Retention Gate:** `>= 95.0%`

## Scoreboard

| Arm | Runs | Tasks | pass@1 (avg ± std) | Retention vs Ref | McNemar p | Parse Valid | Prem. Done | `<think>` Loop Collapse | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 1 | 64 | **39.06%** | 100.00% (ref) | — | 99.1% | 69.2% | 0.2% | `REF` |
| `ep1.00` | 1 | 64 | **50.00%** | 128.01% (+10.94pp) | 0.1435 | 100.0% | 67.4% | 0.1% | `PASS` |

## Per-App Domain Breakdown

| Domain | `base` | `ep1.00` |
| :--- | :---: | :---: |
| `chrome` | 37.5% | 62.5% |
| `gimp` | 33.3% | 66.7% |
| `libreoffice_calc` | 33.3% | 44.4% |
| `libreoffice_impress` | 44.4% | 22.2% |
| `libreoffice_writer` | 25.0% | 50.0% |
| `multi_apps` | 27.8% | 38.9% |
| `os` | 50.0% | 75.0% |
| `thunderbird` | 33.3% | 66.7% |
| `vlc` | 66.7% | 66.7% |
| `vs_code` | 100.0% | 100.0% |
