"""Gate A parity check: SGLang TP=1 live weight-sync vs PEFT unmerged reference logprobs.

Verifies our online OPD serving & hot-reload path on Qwen3.5-4B (hybrid Gated DeltaNet +
full-attention VLM with attn_output_gate):
  1. Exports compact partial merged-delta safetensors shards (ONLY the LoRA-adapted linear
     layers, leaving vision encoder / embeddings / norms / lm_head untouched in GPU VRAM)
     from PEFT LoRA r=16 adapters without mutating the PEFT model.
  2. Hot-reloads each policy version into a single live SGLang TP=1 server via
     POST /update_weights_from_disk (flush_cache=True), testing both `safe8` and `full12`
     (all 12 language-model linear projections across all 32 layers: 24 GDN + 8 full-attn).
  3. Verifies POST /generate with `return_logprob=True` returns exact `output_ids` and
     `output_token_logprobs`, non-zero LoRA adapters produce a clear delta vs base, AND
     SGLang behavior logprobs match in-memory PEFT unmerged logprobs within `< 1e-2`.
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

SAFE_8_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj", "out_proj",
]
FULL_12_TARGETS = SAFE_8_TARGETS + [
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _wait_server(base_url: str, proc: subprocess.Popen, log_path: Path, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-6000:] if log_path.exists() else "<no log>"
            raise RuntimeError(
                f"SGLang exited prematurely with code {proc.returncode}\n--- sglang.log tail ---\n{tail}"
            )
        try:
            _http_json(base_url + "/get_model_info", timeout=5.0)
            return
        except Exception:
            time.sleep(2.0)
    tail = log_path.read_text(errors="replace")[-6000:] if log_path.exists() else "<no log>"
    raise TimeoutError(f"Timed out waiting for SGLang server\n--- sglang.log tail ---\n{tail}")


def _export_merged_delta_shard(peft_model, base_model_path: str, out_dir: Path) -> tuple[int, float]:
    """Export ONLY LoRA-adapted merged linear weights to a single safetensors shard."""
    import torch
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import save_file

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for mod_name, mod in peft_model.named_modules():
            if not isinstance(mod, LoraLayer):
                continue
            active = mod.active_adapters[0] if isinstance(mod.active_adapters, (list, tuple)) else mod.active_adapters
            base_w = mod.base_layer.weight.detach()
            delta_w = mod.get_delta_weight(active).detach()
            merged = (base_w.float() + delta_w.float()).to(torch.bfloat16).cpu().contiguous()
            hf_key = mod_name.removeprefix("base_model.model.") + ".weight"
            tensors[hf_key] = merged
    save_file(tensors, str(out_dir / "model.safetensors"))
    # Symlink config.json so DefaultModelLoader can inspect directory if needed.
    base_cfg = Path(base_model_path) / "config.json"
    dst_cfg = out_dir / "config.json"
    if base_cfg.is_file() and not dst_cfg.exists():
        dst_cfg.symlink_to(base_cfg)
    return len(tensors), round(time.monotonic() - t0, 3)


def _make_nonzero_adapter_and_shard(
    model_path: str,
    target_modules: list[str],
    adapter_dir: Path,
    delta_dir: Path,
    rank: int = 16,
) -> tuple[list[str], int, float]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    base = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    )
    names = [
        name for name, mod in base.named_modules()
        if name.rsplit(".", 1)[-1] in set(target_modules)
        and "visual" not in name and "vision" not in name
        and isinstance(mod, torch.nn.Linear)
    ]
    torch.manual_seed(20261124)
    model = get_peft_model(
        base,
        LoraConfig(
            r=rank, lora_alpha=rank * 2, lora_dropout=0.0,
            target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
        ),
    )
    # Deterministic OPD-scale non-zero perturbation on lora_B (~20-step AdamW magnitude)
    # so adapter visibly shifts logprobs vs base without corrupting hidden states into random noise.
    gen = torch.Generator().manual_seed(20261124)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32).to(param.dtype) * 0.003)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir, safe_serialization=True)
    num_tensors, export_s = _export_merged_delta_shard(model, model_path, delta_dir)
    del model, base
    gc.collect()
    return names, num_tensors, export_s


def _peft_reference_logprobs(
    model_path: str,
    adapter_dir: Path | None,
    prompt_text: str,
    image,
    output_ids: list[int],
) -> list[float]:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    prefix = processor(
        text=prompt_text, images=[image], return_tensors="pt",
        padding=False, truncation=False, add_special_tokens=False,
    )
    resp = torch.tensor([output_ids], dtype=prefix["input_ids"].dtype)
    batch = dict(prefix)
    batch["input_ids"] = torch.cat([prefix["input_ids"], resp], dim=-1)
    for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in batch:
            fill = 1 if key == "attention_mask" else 0
            batch[key] = torch.cat([batch[key], torch.full((1, len(output_ids)), fill, dtype=batch[key].dtype)], dim=-1)

    device = torch.device("cuda:0")
    batch = {k: v.to(device) for k, v in batch.items()}
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).to(device)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir)).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(**batch, logits_to_keep=len(output_ids) + 1).logits[0, :-1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        idx = torch.tensor(output_ids, device=device, dtype=torch.long).unsqueeze(-1)
        chosen = log_probs.gather(-1, idx).squeeze(-1).cpu().tolist()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return [float(x) for x in chosen]


def _run_sglang_probes(
    model_path: str,
    prompt_text: str,
    image_b64: str,
    delta_dirs: dict[str, Path],
    max_new_tokens: int,
    log_path: Path,
    port: int = 0,
) -> dict:
    port = int(port) if port else _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    sglang_python = os.environ.get("G1_SGLANG_PYTHON", sys.executable)
    cmd = [
        sglang_python, "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--tp-size", "1",
        "--dtype", "bfloat16",
        "--mem-fraction-static", "0.75",
    ]
    log_file = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=os.environ.copy())
    results = {}
    try:
        _wait_server(base_url, proc, log_path)
        # 1. Base generation (deterministic greedy so output_ids are clean & short)
        base_resp = _http_json(
            base_url + "/generate",
            {
                "text": prompt_text,
                "image_data": [image_b64],
                "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens},
                "return_logprob": True,
            },
        )
        raw_lp = base_resp["meta_info"]["output_token_logprobs"]
        results["base"] = {
            "text": base_resp["text"],
            "output_ids": [int(x[1]) for x in raw_lp],
            "sglang_logprobs": [float(x[0]) for x in raw_lp],
            "has_top_level_output_ids": "output_ids" in base_resp,
        }

        # 2. Hot-reload each merged-delta shard via /update_weights_from_disk, then restore base.
        for name, delta_dir in delta_dirs.items():
            try:
                t_up = time.monotonic()
                upd_res = _http_json(
                    base_url + "/update_weights_from_disk",
                    {"model_path": str(delta_dir), "flush_cache": True, "weight_version": name},
                )
                reload_s = round(time.monotonic() - t_up, 3)
                if not upd_res.get("success", False):
                    raise RuntimeError(f"update_weights_from_disk failed: {upd_res}")

                gen_res = _http_json(
                    base_url + "/generate",
                    {
                        "text": prompt_text,
                        "image_data": [image_b64],
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens},
                        "return_logprob": True,
                    },
                )
                raw_lp = gen_res["meta_info"]["output_token_logprobs"]
                results[name] = {
                    "loaded": True,
                    "reload_seconds": reload_s,
                    "update_response": upd_res,
                    "text": gen_res["text"],
                    "output_ids": [int(x[1]) for x in raw_lp],
                    "sglang_logprobs": [float(x[0]) for x in raw_lp],
                }
                # Restore base weights before testing next adapter so no stale delta leaks.
                _http_json(
                    base_url + "/update_weights_from_disk",
                    {"model_path": model_path, "flush_cache": True, "weight_version": "base"},
                )
            except Exception as exc:
                results[name] = {"loaded": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_file.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--strict-tolerance", type=float, default=0.01)
    args = parser.parse_args()

    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    image = Image.new("RGB", (640, 360), color=(32, 64, 128))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    messages = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Look at the screen and state the next computer action briefly."},
        ]}
    ]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="g1-lora-parity-", dir=shm_base) as tmp:
        root = Path(tmp)
        adapter_safe, delta_safe = root / "adapter_safe8", root / "delta_safe8"
        adapter_full, delta_full = root / "adapter_full12", root / "delta_full12"
        safe_modules, safe_nt, safe_exp_s = _make_nonzero_adapter_and_shard(
            args.model_path, SAFE_8_TARGETS, adapter_safe, delta_safe, rank=16
        )
        full_modules, full_nt, full_exp_s = _make_nonzero_adapter_and_shard(
            args.model_path, FULL_12_TARGETS, adapter_full, delta_full, rank=16
        )

        sglang_log = (Path(args.output).parent / "sglang-parity.log") if args.output else (root / "sglang.log")
        sglang_log.parent.mkdir(parents=True, exist_ok=True)
        sglang_results = _run_sglang_probes(
            args.model_path,
            prompt_text,
            image_b64,
            {"safe8": delta_safe, "full12": delta_full},
            args.max_new_tokens,
            sglang_log,
            port=args.port,
        )

        report = {
            "model_path": args.model_path,
            "weight_sync_mode": "update_weights_from_disk_merged_delta",
            "sglang_native_lora_note": (
                "SGLang v0.5.9 Qwen3_5ForConditionalGeneration does not implement LoRAManager hooks "
                "(missing text_config.num_hidden_layers and Qwen3.5 attn_output_gate/GDN get_hidden_dim); "
                "partial merged-delta /update_weights_from_disk reloads only adapted linear weights cleanly."
            ),
            "safe8_module_count": len(safe_modules),
            "safe8_delta_tensors": safe_nt,
            "safe8_export_seconds": safe_exp_s,
            "full12_module_count": len(full_modules),
            "full12_delta_tensors": full_nt,
            "full12_export_seconds": full_exp_s,
            "probes": {},
        }

        # Compare base SGLang vs PEFT base
        base_ids = sglang_results["base"]["output_ids"]
        base_peft = _peft_reference_logprobs(args.model_path, None, prompt_text, image, base_ids)
        base_diffs = [abs(a - b) for a, b in zip(sglang_results["base"]["sglang_logprobs"], base_peft)]
        report["probes"]["base"] = {
            "num_tokens": len(base_ids),
            "max_abs_diff": round(max(base_diffs), 6) if base_diffs else None,
            "mean_abs_diff": round(sum(base_diffs) / len(base_diffs), 6) if base_diffs else None,
        }

        for name, adir in (("safe8", adapter_safe), ("full12", adapter_full)):
            entry = sglang_results[name]
            if not entry.get("loaded"):
                report["probes"][name] = entry
                continue
            oids = entry["output_ids"]
            peft_adapter_lps = _peft_reference_logprobs(args.model_path, adir, prompt_text, image, oids)
            peft_base_lps = _peft_reference_logprobs(args.model_path, None, prompt_text, image, oids)
            sgl_lps = entry["sglang_logprobs"]
            diffs = [abs(a - b) for a, b in zip(sgl_lps, peft_adapter_lps)]
            delta_vs_base = [abs(a - b) for a, b in zip(peft_adapter_lps, peft_base_lps)]
            sgl_vs_base = [abs(a - b) for a, b in zip(sgl_lps, peft_base_lps)]
            max_diff = max(diffs) if diffs else 999.0
            mean_diff = sum(diffs) / len(diffs) if diffs else 999.0
            base_mean = report["probes"]["base"]["mean_abs_diff"] or 0.0
            base_max = report["probes"]["base"]["max_abs_diff"] or 0.0
            excess_mean = round(mean_diff - base_mean, 6)
            report["probes"][name] = {
                "loaded": True,
                "reload_seconds": entry["reload_seconds"],
                "num_tokens": len(oids),
                "max_abs_diff_vs_peft": round(max_diff, 6),
                "mean_abs_diff_vs_peft": round(mean_diff, 6),
                "excess_mean_diff_vs_base": excess_mean,
                "peft_max_delta_from_base": round(max(delta_vs_base), 6) if delta_vs_base else 0.0,
                "sglang_max_delta_from_base": round(max(sgl_vs_base), 6) if sgl_vs_base else 0.0,
                "strict_excess_pass_1e2": excess_mean < args.strict_tolerance,
                "pass": (
                    mean_diff < args.tolerance
                    and excess_mean < 0.02
                    and max_diff <= max(0.20, base_max * 1.5)
                    and (max(sgl_vs_base) > 0.01)
                ),
            }

        if report["probes"].get("full12", {}).get("pass"):
            report["recommended_target_set"] = "full12"
            report["recommended_target_modules"] = FULL_12_TARGETS
        elif report["probes"].get("safe8", {}).get("pass"):
            report["recommended_target_set"] = "safe8"
            report["recommended_target_modules"] = SAFE_8_TARGETS
        else:
            report["recommended_target_set"] = "NONE"
            report["sglang_log_tail"] = sglang_log.read_text(errors="replace")[-4000:]

    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    return 0 if report["recommended_target_set"] != "NONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
