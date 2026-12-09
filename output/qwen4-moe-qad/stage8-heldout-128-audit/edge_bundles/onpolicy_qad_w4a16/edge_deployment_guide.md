# Stage 9B Edge Deployment Guide — `Qwen/Qwen4-35B-A3B` (W4A16 g64)

- **Generated (UTC):** `2026-12-09T09:36:06Z`
- **Source Export Dir:** `/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8_sft_ep025_onpolicy_qad_g64/export_w4a16_g64`
- **Verification Status:** `PASS` (`30720` W4A16 routed-expert triplets, `1258` BF16-preserved tensors, `0` sensitive-layer violations)
- **Locked Quantization Grid:** `bits=4`, `group_size=64`, `mode=affine` (`biases = -zeros * scales`)

## 1. Mixed-Precision Footprint (Canonical Qwen4-35B-A3B)

| Tier | Precision | Full-Scale Footprint |
| :--- | :--- | ---: |
| Active GPU Weights (Routed Experts W4 + Sensitive BF16) | W4A16 + BF16 | **24.60 GiB** (26.41 GB) |
| Layer-2 PLE / Engram Table (Host / Unified RAM) | W4A16 Offload | **10.74 GiB** (11.53 GB) |
| Combined Weights (Unified Memory) | Mixed W4/BF16 | **35.34 GiB** |
| GPU Compression vs BF16 (`72.70 GB`) | — | **2.75x** |

### Edge Hardware Readiness

| Target Device | Fits | Recommended Backend |
| :--- | :---: | :--- |
| `apple_silicon_48gb_unified` | `PASS` | `mlx_4bit` |
| `apple_silicon_64gb_unified` | `PASS` | `mlx_4bit` |
| `workstation_32gb_vram_plus_32gb_ram` | `PASS` | `vllm_marlin_or_llama_cpp` |
| `consumer_24gb_vram_plus_32gb_ram` | `TIGHT / OFFLOAD` | `llama_cpp_hybrid_offload` |

## 2. Apple Silicon MLX 4-Bit Workflow (0-ULP Grid Parity)

- Config file: `/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/mlx_edge_config.json`
- Affine bias mapping: `biases = -zeros * scales`
- BF16-preserved families: `visual`, `mlp.gate`, `linear_attn`, `self_attn`, `shared_expert`, `lm_head`, `embed_tokens`, `norms`, `mtp`

```bash
# Reference MLX conversion (locked group_size & 4-bit affine grid)
python -m mlx_lm.convert --hf-path /pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8_sft_ep025_onpolicy_qad_g64/export_w4a16_g64 --mlx-path /pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/mlx_qwen4_w4a16_g64 -q --q-bits 4 --q-group-size 64

# Reproducible local MLX smoke generation
python -m mlx_lm.generate --model /pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/mlx_qwen4_w4a16_g64 --max-tokens 512 --temp 0.0 --prompt '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nList the desktop steps to open LibreOffice Calc.<|im_end|>\n<|im_start|>assistant\n<think>'
```

## 3. Workstation `llama.cpp` GGUF Workflow

- Recipe file: `/pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/llama_cpp_conversion_recipe.json`
- Recommended GGUF quant: `Q4_K_M` with explicit `--tensor-type` BF16 overrides

```bash
# 1_convert_dequantized_hf_to_bf16_gguf: First materialize Stage 8 QAD weights in HF layout (or unpack W4A16 routed experts to BF16 before GGUF conversion if llama.cpp lacks direct Marlin-packed import).
python convert_hf_to_gguf.py /pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8_sft_ep025_onpolicy_qad_g64/export_w4a16_g64 --outfile /pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/qwen4-35b-a3b-bf16-stage8-g64.gguf --outtype bf16

# 2_mixed_precision_gguf_quantize: Quantizes routed MoE experts to Q4_K_M while keeping Vision, Router, DeltaNet, QSA, Shared Expert, and LM Head in BF16.
llama-quantize --tensor-type 'blk\.\d+\.ffn_gate_inp\.weight=bf16' --tensor-type 'blk\.\d+\.attn_.*=bf16' --tensor-type 'blk\.\d+\.ssm_.*=bf16' --tensor-type 'blk\.\d+\.ffn_.*_shexp\.weight=bf16' --tensor-type 'output\.weight=bf16' --tensor-type 'mmproj\..*=bf16' /pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/qwen4-35b-a3b-bf16-stage8-g64.gguf /pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/qwen4-35b-a3b-qad-w4a16-g64.Q4_K_M.gguf Q4_K_M

# 3_special_token_and_think_smoke_verify: Verify --special preserves <think>, </think>, <tool_call>, and </tool_call> without EOS leakage.
llama-cli -m /pscratch/sd/u/YOUR_NERSC_USER/g1-qwen4/qad/stage8-heldout-128-audit/edge_bundles/onpolicy_qad_w4a16/qwen4-35b-a3b-qad-w4a16-g64.Q4_K_M.gguf -ngl 99 -c 32768 --temp 0.0 --special -n 256 -p '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nPing.<|im_end|>\n<|im_start|>assistant\n<think>'

```

## 4. Qwen4 Special-Token Decode Invariants

- Set `skip_special_tokens=False` (`--special` in `llama.cpp`) so `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` are never stripped.
- Stop ONLY on EOS token IDs `[248046, 248044]` (`<|im_end|>`, `<|endoftext|>`).
- Strip trailing `<|im_end|>` / `<|endoftext|>` cleanly without touching XML tool tags.
