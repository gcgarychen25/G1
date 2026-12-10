# Qwen4-35B-A3B Evaluation Suite Report (`osworld-328`)

- **Timestamp (UTC):** `2026-12-10T15:00:59Z`
- **Reference Arm:** `onpolicy_qad_w2a16`
- **BF16 Retention Gate:** `>= 95.0%`

## Scoreboard

| Arm | Runs | Tasks | pass@1 (avg ± std) | Retention vs Ref | McNemar p | Parse Valid | Prem. Done | `<think>` Loop Collapse | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `onpolicy_qad_w2a16` | 1 | 328 | **41.46%** | 100.00% (ref) | — | 100.0% | 65.3% | 0.1% | `REF` |

## Per-App Domain Breakdown

| Domain | `onpolicy_qad_w2a16` |
| :--- | :---: |
| `chrome` | 43.9% |
| `gimp` | 56.2% |
| `libreoffice_calc` | 34.8% |
| `libreoffice_impress` | 40.4% |
| `libreoffice_writer` | 54.5% |
| `multi_apps` | 24.4% |
| `os` | 79.0% |
| `thunderbird` | 50.0% |
| `vlc` | 40.0% |
| `vs_code` | 66.7% |
