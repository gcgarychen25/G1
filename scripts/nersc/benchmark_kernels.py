"""Gate A A100 kernel throughput benchmark for Qwen3.5-4B (and optional 9B).

Verifies that fused Gated DeltaNet (`fla`, `causal_conv1d`) and `sdpa` attention
fast paths are active without falling back to the 74 tok/s pure-PyTorch path.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import logging
from pathlib import Path
import time
import warnings


SAFE_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj", "out_proj",
]


class _FallbackLogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if "fast path is not available" in text.lower() or "falling back to torch" in text.lower():
            self.messages.append(text)


def _make_sample_batch(processor, prompt_text_tokens: int = 1200, response_tokens: int = 256):
    import torch
    from PIL import Image

    image = Image.new("RGB", (1920, 1080), color=(24, 48, 96))
    filler = " click open browser tab address bar search result " * max(1, prompt_text_tokens // 8)
    messages = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": f"Complete the desktop task. History:{filler}"},
        ]}
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix = processor(text=prompt, images=[image], return_tensors="pt", padding=False, truncation=False)
    prefix_len = int(prefix["input_ids"].shape[-1])
    vocab_id = int(processor.tokenizer.encode(" action", add_special_tokens=False)[0])
    resp = torch.full((1, response_tokens), vocab_id, dtype=prefix["input_ids"].dtype)
    batch = dict(prefix)
    batch["input_ids"] = torch.cat([prefix["input_ids"], resp], dim=-1)
    for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in batch:
            fill = 1 if key == "attention_mask" else 0
            batch[key] = torch.cat([batch[key], torch.full((1, response_tokens), fill, dtype=batch[key].dtype)], dim=-1)
    return batch, prefix_len, response_tokens


def _bench_student(model_path: str, attn_impl: str, warmup: int, iters: int) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    batch, prefix_len, resp_len = _make_sample_batch(processor)
    total_tokens = int(batch["input_ids"].shape[-1])
    device = torch.device("cuda:0")
    batch = {k: v.to(device) for k, v in batch.items()}

    capture = _FallbackLogCapture()
    tf_logger = logging.getLogger("transformers")
    tf_logger.addHandler(capture)
    caught_warnings: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            base = AutoModelForImageTextToText.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                trust_remote_code=False,
                attn_implementation=attn_impl,
            ).to(device)
            base.config.use_cache = False
            model = get_peft_model(
                base,
                LoraConfig(
                    r=16, lora_alpha=32, lora_dropout=0.0,
                    target_modules=SAFE_LORA_TARGETS, bias="none", task_type="CAUSAL_LM",
                ),
            )
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            model.train()

            # Forward-only benchmark
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(**batch, logits_to_keep=resp_len + 1)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = model(**batch, logits_to_keep=resp_len + 1)
                torch.cuda.synchronize(device)
                fwd_elapsed = time.perf_counter() - t0

            # Forward + backward LoRA benchmark (with response-only logits_to_keep)
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(warmup):
                model.zero_grad(set_to_none=True)
                out = model(**batch, logits_to_keep=resp_len + 1)
                loss = out.logits[:, :-1, :].float().pow(2).mean()
                loss.backward()
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            for _ in range(iters):
                model.zero_grad(set_to_none=True)
                out = model(**batch, logits_to_keep=resp_len + 1)
                loss = out.logits[:, :-1, :].float().pow(2).mean()
                loss.backward()
            torch.cuda.synchronize(device)
            fwdbwd_elapsed = time.perf_counter() - t1
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            for item in wlist:
                msg = str(item.message)
                if "fast path" in msg.lower() or "falling back" in msg.lower():
                    caught_warnings.append(msg)
    finally:
        tf_logger.removeHandler(capture)

    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model_path": model_path,
        "attn_implementation": attn_impl,
        "prefix_tokens": prefix_len,
        "response_tokens": resp_len,
        "total_tokens": total_tokens,
        "forward_tok_per_s": round((total_tokens * iters) / fwd_elapsed, 2),
        "forward_backward_tok_per_s": round((total_tokens * iters) / fwdbwd_elapsed, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "fallback_detected": bool(capture.messages or caught_warnings),
        "fallback_messages": capture.messages + caught_warnings,
    }


def _bench_teacher(model_path: str, attn_impl: str, topk: int, warmup: int, iters: int) -> dict:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    batch, prefix_len, resp_len = _make_sample_batch(processor)
    total_tokens = int(batch["input_ids"].shape[-1])
    device = torch.device("cuda:0")
    batch = {k: v.to(device) for k, v in batch.items()}

    capture = _FallbackLogCapture()
    tf_logger = logging.getLogger("transformers")
    tf_logger.addHandler(capture)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation=attn_impl,
        ).to(device)
        model.eval()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for _ in range(warmup):
                logits = model(**batch, logits_to_keep=resp_len + 1).logits[:, :-1, :].float()
                log_p = F.log_softmax(logits, dim=-1)
                _ = torch.topk(log_p, k=topk, dim=-1)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                logits = model(**batch, logits_to_keep=resp_len + 1).logits[:, :-1, :].float()
                log_p = F.log_softmax(logits, dim=-1)
                _ = torch.topk(log_p, k=topk, dim=-1)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    finally:
        tf_logger.removeHandler(capture)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model_path": model_path,
        "attn_implementation": attn_impl,
        "total_tokens": total_tokens,
        "topk": topk,
        "teacher_score_tok_per_s": round((total_tokens * iters) / elapsed, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "fallback_detected": bool(capture.messages),
        "fallback_messages": capture.messages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-path", required=True)
    parser.add_argument("--teacher-path", default=None)
    parser.add_argument("--compare-eager", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--min-tok-s", type=float, default=740.0)
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-assert", action="store_true")
    args = parser.parse_args()

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required")

    report = {
        "device": torch.cuda.get_device_name(0),
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "kernels_installed": {
            "fla": importlib.util.find_spec("fla") is not None,
            "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
        },
        "student_sdpa": _bench_student(args.student_path, "sdpa", args.warmup, args.iters),
    }
    if args.compare_eager:
        report["student_eager"] = _bench_student(args.student_path, "eager", args.warmup, args.iters)
    if args.teacher_path:
        report["teacher_sdpa"] = _bench_teacher(args.teacher_path, "sdpa", 64, args.warmup, args.iters)

    speedup_vs_74 = round(report["student_sdpa"]["forward_backward_tok_per_s"] / 74.0, 2)
    report["speedup_vs_74_tok_s_baseline"] = speedup_vs_74
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")

    if not args.no_assert:
        if report["student_sdpa"]["fallback_detected"]:
            raise SystemExit("FAIL: Gated DeltaNet fell back to pure PyTorch path")
        if report["student_sdpa"]["forward_backward_tok_per_s"] < args.min_tok_s:
            raise SystemExit(
                f"FAIL: student fwd+bwd {report['student_sdpa']['forward_backward_tok_per_s']} tok/s < {args.min_tok_s}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
