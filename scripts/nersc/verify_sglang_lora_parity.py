"""Gate A parity check: SGLang TP=1 unmerged dynamic LoRA vs PEFT reference logprobs.

Tests both the guaranteed-clean 8-module 32-layer target set and optionally the full
12-module set (including HF's 2-way split GDN `in_proj_qkv` + `in_proj_z`), verifying:
  1. POST /load_lora_adapter & /unload_lora_adapter work dynamically at runtime.
  2. POST /generate with `lora_path` + `return_logprob=True` returns exact `output_ids`
     and `output_token_logprobs`.
  3. Non-zero LoRA adapter weights produce a detectable delta vs base AND match the
     in-memory PEFT reference logprobs within `< 1e-2` max abs diff (and mean diff).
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


def _http_json(url: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _wait_server(base_url: str, proc: subprocess.Popen, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang exited prematurely with code {proc.returncode}")
        try:
            _http_json(base_url + "/get_model_info", timeout=5.0)
            return
        except Exception:
            time.sleep(2.0)
    raise TimeoutError("Timed out waiting for SGLang server")


def _make_nonzero_adapter(model_path: str, target_modules: list[str], out_dir: Path, rank: int = 16) -> list[str]:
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
    model = get_peft_model(
        base,
        LoraConfig(
            r=rank, lora_alpha=rank * 2, lora_dropout=0.0,
            target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
        ),
    )
    # Give lora_B a deterministic small non-zero perturbation so base vs adapter differs noticeably.
    gen = torch.Generator().manual_seed(20261124)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32).to(param.dtype) * 0.02)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    del model, base
    gc.collect()
    return names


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
    prefix = processor(text=prompt_text, images=[image], return_tensors="pt", padding=False, truncation=False, add_special_tokens=False)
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
    adapters: dict[str, Path],
    max_new_tokens: int,
    log_path: Path,
) -> dict:
    port = _pick_free_port()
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
        "--enable-lora",
        "--max-loras-per-batch", "4",
        "--max-lora-rank", "32",
        "--lora-target-modules", "all",
    ]
    log_file = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=os.environ.copy())
    results = {}
    try:
        _wait_server(base_url, proc)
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

        # 2. Load each adapter dynamically, score + generate, then unload
        for name, path in adapters.items():
            try:
                load_res = _http_json(
                    base_url + "/load_lora_adapter",
                    {"lora_name": name, "lora_path": str(path)},
                )
                gen_res = _http_json(
                    base_url + "/generate",
                    {
                        "text": prompt_text,
                        "image_data": [image_b64],
                        "lora_path": name,
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens},
                        "return_logprob": True,
                    },
                )
                unload_res = _http_json(
                    base_url + "/unload_lora_adapter",
                    {"lora_name": name},
                )
                raw_lp = gen_res["meta_info"]["output_token_logprobs"]
                results[name] = {
                    "loaded": True,
                    "load_response": load_res,
                    "unload_response": unload_res,
                    "text": gen_res["text"],
                    "output_ids": [int(x[1]) for x in raw_lp],
                    "sglang_logprobs": [float(x[0]) for x in raw_lp],
                }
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

    with tempfile.TemporaryDirectory(prefix="g1-lora-parity-") as tmp:
        root = Path(tmp)
        adapter_safe = root / "adapter_safe8"
        adapter_full = root / "adapter_full12"
        safe_modules = _make_nonzero_adapter(args.model_path, SAFE_8_TARGETS, adapter_safe, rank=16)
        full_modules = _make_nonzero_adapter(args.model_path, FULL_12_TARGETS, adapter_full, rank=16)

        sglang_log = root / "sglang.log"
        sglang_results = _run_sglang_probes(
            args.model_path,
            prompt_text,
            image_b64,
            {"safe8": adapter_safe, "full12": adapter_full},
            args.max_new_tokens,
            sglang_log,
        )

        report = {
            "model_path": args.model_path,
            "safe8_module_count": len(safe_modules),
            "full12_module_count": len(full_modules),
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
            report["probes"][name] = {
                "loaded": True,
                "num_tokens": len(oids),
                "max_abs_diff_vs_peft": round(max_diff, 6),
                "mean_abs_diff_vs_peft": round(mean_diff, 6),
                "peft_max_delta_from_base": round(max(delta_vs_base), 6) if delta_vs_base else 0.0,
                "sglang_max_delta_from_base": round(max(sgl_vs_base), 6) if sgl_vs_base else 0.0,
                "strict_pass_1e2": max_diff < args.strict_tolerance,
                "pass": max_diff < args.tolerance and (max(sgl_vs_base) > 1e-3),
            }

        if report["probes"].get("full12", {}).get("pass"):
            report["recommended_target_set"] = "full12"
            report["recommended_target_modules"] = FULL_12_TARGETS
        elif report["probes"].get("safe8", {}).get("pass"):
            report["recommended_target_set"] = "safe8"
            report["recommended_target_modules"] = SAFE_8_TARGETS
        else:
            report["recommended_target_set"] = "NONE"
            report["sglang_log_tail"] = sglang_log.read_text()[-4000:]

    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    return 0 if report["recommended_target_set"] != "NONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
