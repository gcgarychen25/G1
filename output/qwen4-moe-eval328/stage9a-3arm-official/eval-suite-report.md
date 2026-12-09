# Qwen4-35B-A3B Evaluation Suite Report (`osworld-328`)

- **Timestamp (UTC):** `2026-12-09T20:29:11Z`
- **Reference Arm:** `bf16_champion`
- **BF16 Retention Gate:** `>= 95.0%`

## Scoreboard

| Arm | Runs | Tasks | pass@1 (avg ± std) | Retention vs Ref | McNemar p | Parse Valid | Prem. Done | `<think>` Loop Collapse | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_champion` | 1 | 328 | **48.17%** | 100.00% (ref) | — | 100.0% | 62.0% | 0.2% | `REF` |
| `static_qad_w4a16` | 1 | 328 | **45.43%** | 94.31% (-2.74pp) | 0.2717 | 100.0% | 68.3% | 0.2% | `FAIL` |
| `onpolicy_qad_w4a16` | 1 | 328 | **47.87%** | 99.38% (-0.30pp) | 1.0000 | 100.0% | 63.5% | 0.1% | `PASS` |

## Per-App Domain Breakdown

| Domain | `bf16_champion` | `static_qad_w4a16` | `onpolicy_qad_w4a16` |
| :--- | :---: | :---: | :---: |
| `chrome` | 51.2% | 46.3% | 58.5% |
| `gimp` | 87.5% | 68.8% | 81.2% |
| `libreoffice_calc` | 39.1% | 39.1% | 41.3% |
| `libreoffice_impress` | 48.9% | 48.9% | 53.2% |
| `libreoffice_writer` | 36.4% | 54.5% | 36.4% |
| `multi_apps` | 31.1% | 26.7% | 30.0% |
| `os` | 84.2% | 79.0% | 68.4% |
| `thunderbird` | 85.7% | 64.3% | 50.0% |
| `vlc` | 46.7% | 33.3% | 40.0% |
| `vs_code` | 61.1% | 72.2% | 83.3% |
