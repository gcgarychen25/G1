#!/usr/bin/env python3
"""Qwen4-35B-A3B SGLang-compatible vLLM AsyncLLM server for Perlmutter 4x A100-80GB (sm_80).

Designed to run inside `podman-hpc run --rm --gpu --net=host --ipc=host --entrypoint ""
docker.io/vllm/vllm-openai:qwen4 python3 serve_qwen4_vllm.py ...`.

Key Qwen4-35B-A3B invariants:
  1. `trust_remote_code=True` (Qwen4Tokenizer + Qwen4VLProcessor live in repo auto_map).
  2. `kv_cache_dtype="auto"` (never Blackwell-only `nvfp4` on A100 sm_80) and explicit
     `engram_config=EngramConfig(cpu_offload=True)` so the 41 GB / 20.5 GB PLE table
     stays in Perlmutter's 256 GB host RAM.
  3. CRITICAL decode fix: `<tool_call>` (248058), `</tool_call>` (248059), `<think>` (248068),
     and `</think>` (248069) have `special: true` in Qwen4's tokenizer_config.json!
     Therefore `SamplingParams` sets `skip_special_tokens=False` AND
     `spaces_between_special_tokens=False` (preventing vLLM from injecting stray `" "` spaces
     around `</think>`, `<tool_call>`, `</tool_call>` that compound across multi-turn history
     and break SFT/RL tool-call termination), while `strip_qwen4_eos_tokens()` strips ONLY
     trailing `<|im_end|>` / `<|endoftext|>`.
  4. Optional `normalize_qwen4_prompt()` injects Qwen4's native `Reasoning effort is set to <level>.`
     system block and trims stray padding newline after trailing `<think>\n` to match
     `encoding_qwen4.py`.
  5. Full turn & latency telemetry capture (`ttft_s`, `latency_s`, `tpot_ms`, `inflight_at_start`,
     exact `prompt_token_ids`, `output_token_ids`, `output_logprobs`, content-addressed PNGs)
     for R4 offline replay and R5 parity.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass, fields as dataclass_fields
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, Response
except ImportError:  # pragma: no cover - local CPU test environments without fastapi
    FastAPI = Any  # type: ignore[misc, assignment]
    HTTPException = Exception  # type: ignore[misc, assignment]
    Request = Any  # type: ignore[misc, assignment]
    JSONResponse = Any  # type: ignore[misc, assignment]
    Response = Any  # type: ignore[misc, assignment]

STOP_TOKEN_IDS = [248046, 248044]  # <|im_end|>, <|endoftext|>
EOS_SUFFIX_TOKENS = ("<|im_end|>", "<|endoftext|>")
SUPPORTED_REASONING_EFFORTS = frozenset({"xhigh", "high", "low", "off", "none", ""})


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decode_image_bytes(item: str) -> bytes:
    s = item.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return base64.b64decode(s)


def strip_qwen4_eos_tokens(text: str) -> str:
    """Strip ONLY trailing `<|im_end|>` / `<|endoftext|>` while preserving `<think>` & `<tool_call>`."""
    out = text
    while True:
        changed = False
        for tok in EOS_SUFFIX_TOKENS:
            if out.endswith(tok):
                out = out[: -len(tok)]
                changed = True
        if not changed:
            break
    return out


def normalize_qwen4_prompt(prompt_text: str, reasoning_effort: str = "high") -> str:
    """Align CUA-Lite ChatML prompt strings with Qwen4's `encoding_qwen4.py` protocol.

    - Prepends `<|im_start|>system\\nReasoning effort is set to <level>.<|im_end|>\\n` when
      `reasoning_effort` is one of `xhigh`/`high`/`low` and not already present.
    - Trims the extra newline after trailing `<|im_start|>assistant\\n<think>\\n` ->
      `<|im_start|>assistant\\n<think>` (matching `encoding_qwen4.py` L315).
    - Idempotent across repeated calls.
    """
    effort = (reasoning_effort or "").strip().lower()
    if effort not in SUPPORTED_REASONING_EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort={reasoning_effort!r}")
    out = prompt_text
    if effort in {"xhigh", "high", "low"} and "Reasoning effort is set to " not in out:
        header = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        out = header + out
    if out.endswith("<|im_start|>assistant\n<think>\n"):
        out = out[:-1]
    return out


def extract_token_logprobs(token_ids: list[int], raw_logprobs: Any) -> list[float]:
    if not token_ids or not raw_logprobs or len(raw_logprobs) != len(token_ids):
        return []
    out: list[float] = []
    for tid, step_lp in zip(token_ids, raw_logprobs):
        if step_lp is None:
            return []
        if isinstance(step_lp, (int, float)):
            out.append(float(step_lp))
            continue
        entry = step_lp.get(tid)
        if entry is None:
            entry = step_lp.get(str(tid))
        if entry is None:
            return []
        out.append(float(getattr(entry, "logprob", entry)))
    return out


@dataclass(frozen=True)
class ResolvedAdapter:
    name: str
    path: str | None
    lora_int_id: int | None
    lora_request: Any | None  # vllm.lora.request.LoRARequest | None


BASE_ADAPTER = ResolvedAdapter(name="base", path=None, lora_int_id=None, lora_request=None)


class DynamicAdapterRegistry:
    """Thread-safe LoRA adapter registry supporting static names and live 0s hot-swap directives.

    Directive formats supported in ``active_file`` or per-request ``adapter`` field:
      - ``base``                         -> frozen base model (lora_request=None)
      - ``sft_ep1``                      -> pre-registered adapter
      - ``rl_step_1=/abs/path/adapter``  -> dynamically loads / hot-swaps a LoRA adapter
                                            (allocates a fresh monotonic lora_int_id whenever
                                            the path or adapter_model.safetensors mtime changes)

    Backward-compatible when ``active_file`` is ``None`` (defaults to ``base`` while still
    accepting pre-registered ``--lora-module`` names and per-request ``name=/abs/path``).
    """

    def __init__(
        self,
        initial_specs: list[str] | None = None,
        active_file: Path | str | None = None,
        *,
        lora_request_factory: Any = None,
    ) -> None:
        self._active_file: Path | None = (
            Path(active_file) if active_file is not None and str(active_file).strip() else None
        )
        self._factory = lora_request_factory
        self._lock = threading.Lock()
        self._next_id = 1
        self._by_name: dict[str, ResolvedAdapter] = {"base": BASE_ADAPTER}
        self._mtime_by_name: dict[str, int] = {}

        for spec in initial_specs or []:
            if "=" not in spec:
                raise ValueError(f"Expected --lora-module name=path, got {spec!r}")
            name, path_str = spec.split("=", 1)
            self._register_locked(name.strip(), path_str.strip())

    def _validate_adapter_dir(self, path_str: str) -> tuple[str, int]:
        p = Path(path_str).expanduser().resolve()
        weights = p / "adapter_model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing adapter_model.safetensors in {p}")
        return str(p), weights.stat().st_mtime_ns

    def _register_locked(self, name: str, path_str: str) -> ResolvedAdapter:
        if not name or name == "base":
            raise ValueError(f"Invalid adapter name {name!r}")
        resolved_path, mtime_ns = self._validate_adapter_dir(path_str)
        existing = self._by_name.get(name)
        if (
            existing is not None
            and existing.path == resolved_path
            and self._mtime_by_name.get(name) == mtime_ns
        ):
            return existing

        int_id = self._next_id
        self._next_id += 1
        is_3d = False
        cfg_file = Path(resolved_path) / "adapter_config.json"
        if cfg_file.is_file():
            try:
                cfg_obj = json.loads(cfg_file.read_text(encoding="utf-8"))
                tp_list = cfg_obj.get("target_parameters")
                is_3d = isinstance(tp_list, list) and len(tp_list) > 0
            except Exception:
                is_3d = False

        if self._factory is not None:
            if is_3d:
                try:
                    req = self._factory(name, int_id, resolved_path, is_3d_lora_weight=True)
                except TypeError:
                    req = self._factory(name, int_id, resolved_path)
            else:
                req = self._factory(name, int_id, resolved_path)
        else:
            req = {
                "lora_name": name,
                "lora_int_id": int_id,
                "lora_path": resolved_path,
                "is_3d_lora_weight": is_3d,
            }
        entry = ResolvedAdapter(name=name, path=resolved_path, lora_int_id=int_id, lora_request=req)
        self._by_name[name] = entry
        self._mtime_by_name[name] = mtime_ns
        return entry

    def resolve(self, explicit: str | None = None) -> ResolvedAdapter:
        directive = (explicit or "").strip()
        if not directive and self._active_file is not None:
            try:
                directive = self._active_file.read_text(encoding="utf-8").strip()
            except OSError:
                directive = "base"
        if not directive:
            directive = "base"

        with self._lock:
            if "=" in directive:
                name, path_str = directive.split("=", 1)
                return self._register_locked(name.strip(), path_str.strip())
            if directive not in self._by_name:
                raise KeyError(
                    f"Unknown adapter {directive!r}; registered={sorted(self._by_name)}. "
                    "Pass 'name=/path/to/adapter' for live hot-swap."
                )
            existing = self._by_name[directive]
            # Refresh mtime if an already-registered adapter's safetensors changed on disk
            if existing.path is not None:
                weights = Path(existing.path) / "adapter_model.safetensors"
                if weights.is_file():
                    cur_mtime = weights.stat().st_mtime_ns
                    if cur_mtime != self._mtime_by_name.get(directive):
                        return self._register_locked(directive, existing.path)
            return existing

    def list_names(self) -> list[str]:
        with self._lock:
            return sorted(self._by_name)


def parse_prompt_token_ids(raw_ids: Any) -> list[int] | None:
    """Validate optional `prompt_token_ids` field; returns `None` when absent or empty."""
    if raw_ids is None:
        return None
    if not isinstance(raw_ids, list):
        raise ValueError("'prompt_token_ids' must be a list of integers")
    if not raw_ids:
        return None
    out: list[int] = []
    for idx, tok in enumerate(raw_ids):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(f"'prompt_token_ids[{idx}]' must be an int, got {type(tok).__name__}")
        out.append(int(tok))
    return out


def build_prompt_payload(
    body: dict[str, Any],
    *,
    reasoning_effort: str = "high",
    normalize: bool = True,
    pil_images: list[Any] | None = None,
) -> tuple[str, str, Any, bool]:
    """Build vLLM prompt payload supporting exact `prompt_token_ids` or ChatML `text`.

    Returns `(raw_prompt, norm_prompt, payload, used_prompt_token_ids)`.
    When non-empty `prompt_token_ids` is provided, vLLM receives a `TokensPrompt` dict
    (`{"prompt_token_ids": [...], ...}`) so ZERO string re-tokenization occurs.
    """
    token_ids = parse_prompt_token_ids(body.get("prompt_token_ids"))
    imgs = list(pil_images or [])
    if token_ids is not None:
        raw_prompt = body.get("text") if isinstance(body.get("text"), str) else ""
        if imgs:
            payload: Any = {
                "prompt_token_ids": token_ids,
                "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]},
            }
        else:
            payload = {"prompt_token_ids": token_ids}
        return raw_prompt, raw_prompt, payload, True

    raw_prompt = body.get("text")
    if not isinstance(raw_prompt, str):
        raise ValueError("Missing 'text' or non-empty 'prompt_token_ids' field")
    norm_prompt = (
        normalize_qwen4_prompt(raw_prompt, reasoning_effort)
        if normalize and reasoning_effort
        else raw_prompt
    )
    if imgs:
        payload = {
            "prompt": norm_prompt,
            "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]},
        }
    else:
        payload = norm_prompt
    return raw_prompt, norm_prompt, payload, False


def extract_routed_experts(final_out: Any, comp: Any = None) -> Any | None:
    """Extract vLLM `routed_experts` from either `CompletionOutput` or `RequestOutput`."""
    if comp is not None:
        val = getattr(comp, "routed_experts", None)
        if val is not None:
            return val
    return getattr(final_out, "routed_experts", None)


def _infer_nested_list_shape(obj: Any) -> list[int]:
    shape: list[int] = []
    cur = obj
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return shape


def _coerce_routed_experts(routed_experts: Any) -> tuple[Any, list[int], str]:
    """Normalize tensor/ndarray/list routed_experts into a serializable object + `(shape, dtype)`."""
    obj = routed_experts
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        obj = obj.detach().cpu()
        if hasattr(obj, "numpy"):
            try:
                obj = obj.numpy()
            except Exception:
                obj = obj.tolist()
        elif hasattr(obj, "tolist"):
            obj = obj.tolist()

    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return obj, [int(d) for d in obj.shape], str(obj.dtype)
    if isinstance(obj, (list, tuple)):
        return obj, _infer_nested_list_shape(obj), "list"
    if isinstance(obj, dict):
        return obj, [], "dict"
    return obj, [], type(obj).__name__


def summarize_routed_experts(
    routed_experts: Any,
    *,
    artifact_path: str | None = None,
    sha256: str | None = None,
    size_bytes: int | None = None,
) -> dict[str, Any]:
    """Produce a compact JSON-serializable summary for captured R3 `routed_experts`."""
    _, shape, dtype = _coerce_routed_experts(routed_experts)
    summary: dict[str, Any] = {
        "shape": shape,
        "dtype": dtype,
        "num_tokens": shape[0] if len(shape) >= 1 else None,
        "num_layers": shape[1] if len(shape) >= 2 else None,
        "top_k": shape[2] if len(shape) >= 3 else None,
    }
    if artifact_path is not None:
        summary["path"] = artifact_path
    if sha256 is not None:
        summary["sha256"] = sha256
    if size_bytes is not None:
        summary["size_bytes"] = size_bytes
    return summary


class Qwen4TurnRecorder:
    """Append-only JSONL turn recorder + content-addressed PNG & R3 routed-experts store on $PSCRATCH."""

    def __init__(self, capture_dir: Path, replica_tag: str = "qwen4") -> None:
        self.capture_dir = capture_dir
        self.images_dir = capture_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.routed_experts_dir = capture_dir / "routed_experts"
        self.turns_path = capture_dir / f"turns-{replica_tag}.jsonl"
        self._lock = threading.Lock()
        self._seen_images: set[str] = set()

    def store_images(self, raw_image_bytes: list[bytes]) -> list[str]:
        shas: list[str] = []
        for raw in raw_image_bytes:
            h = sha256_bytes(raw)
            shas.append(h)
            if h in self._seen_images:
                continue
            dst = self.images_dir / f"{h}.png"
            if not dst.exists():
                tmp = self.images_dir / f".{h}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
                tmp.write_bytes(raw)
                os.replace(tmp, dst)
            self._seen_images.add(h)
        return shas

    def store_routed_experts(self, request_id: str, routed_experts: Any) -> dict[str, Any]:
        """Atomically persist `routed_experts` (`.npy` if ndarray, else `.json`) and return summary."""
        self.routed_experts_dir.mkdir(parents=True, exist_ok=True)
        norm_obj, shape, dtype = _coerce_routed_experts(routed_experts)
        safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in request_id) or uuid.uuid4().hex

        raw_bytes: bytes
        ext: str
        if hasattr(norm_obj, "shape") and hasattr(norm_obj, "dtype"):
            try:
                import numpy as np

                buf = io.BytesIO()
                np.save(buf, np.asarray(norm_obj), allow_pickle=False)
                raw_bytes = buf.getvalue()
                ext = "npy"
            except Exception:
                payload = norm_obj.tolist() if hasattr(norm_obj, "tolist") else norm_obj
                raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                ext = "json"
        else:
            raw_bytes = json.dumps(norm_obj, separators=(",", ":")).encode("utf-8")
            ext = "json"

        dst = self.routed_experts_dir / f"{safe_id}.{ext}"
        tmp = self.routed_experts_dir / f".{safe_id}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, dst)
        return {
            "shape": shape,
            "dtype": dtype,
            "num_tokens": shape[0] if len(shape) >= 1 else None,
            "num_layers": shape[1] if len(shape) >= 2 else None,
            "top_k": shape[2] if len(shape) >= 3 else None,
            "path": str(dst),
            "sha256": sha256_bytes(raw_bytes),
            "size_bytes": len(raw_bytes),
        }

    def record_turn(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with self.turns_path.open("a", encoding="utf-8") as f:
                f.write(line)


def build_engine_kwargs(
    args: argparse.Namespace,
    *,
    supported_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Construct AsyncEngineArgs kwargs enforcing all Qwen4 + A100 sm_80 invariants."""
    kv_dtype = str(getattr(args, "kv_cache_dtype", "auto") or "auto")
    if kv_dtype.lower() == "nvfp4":
        raise ValueError("nvfp4 KV cache is Blackwell-only and unsupported on Perlmutter A100 sm_80")

    spec_raw = str(getattr(args, "speculative_config", "") or "").strip()
    spec_obj = json.loads(spec_raw) if spec_raw else None
    mtp_tokens = int(getattr(args, "mtp_tokens", 0) or 0)
    enable_routed_experts = bool(getattr(args, "enable_return_routed_experts", False))
    if enable_routed_experts and (mtp_tokens > 0 or bool(spec_obj)):
        raise ValueError(
            "enable_return_routed_experts (vLLM R3 routed-experts capture) is incompatible with "
            f"MTP speculative decoding (mtp_tokens={mtp_tokens}, speculative_config={bool(spec_obj)}); "
            "disable MTP / speculative_config when capturing routed experts."
        )

    kwargs: dict[str, Any] = {
        "model": args.model,
        "dtype": args.dtype,
        "trust_remote_code": True,
        "tensor_parallel_size": int(args.tp),
        "max_model_len": int(args.max_model_len),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "max_num_seqs": int(args.max_num_seqs),
        "kv_cache_dtype": kv_dtype,
        "enable_prefix_caching": bool(args.enable_prefix_caching),
        "enforce_eager": bool(args.enforce_eager),
        "disable_log_stats": False,
        "limit_mm_per_prompt": {"image": int(args.limit_mm_image), "video": 0},
    }
    if int(getattr(args, "max_num_batched_tokens", 0)) > 0:
        kwargs["max_num_batched_tokens"] = int(args.max_num_batched_tokens)
    if bool(getattr(args, "enable_expert_parallel", False)):
        kwargs["enable_expert_parallel"] = True
    quantization = str(getattr(args, "quantization", "") or "").strip()
    if quantization and quantization.lower() != "auto":
        kwargs["quantization"] = quantization
    moe_backend = str(getattr(args, "moe_backend", "") or "").strip()
    if moe_backend and moe_backend != "auto":
        kwargs["moe_backend"] = moe_backend
    if bool(getattr(args, "disable_custom_all_reduce", False)) and int(args.tp) > 1:
        kwargs["disable_custom_all_reduce"] = True
    if bool(getattr(args, "engram_cpu_offload", True)):
        kwargs["engram_config"] = {"cpu_offload": True}

    if spec_obj:
        kwargs["speculative_config"] = spec_obj
    elif mtp_tokens > 0:
        kwargs["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": mtp_tokens,
            "index_share_for_mtp_iteration": True,
        }

    if enable_routed_experts:
        kwargs["enable_return_routed_experts"] = True

    if bool(getattr(args, "enable_lora", False)):
        lora_modules = list(getattr(args, "lora_module", []) or [])
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = int(getattr(args, "max_lora_rank", 64))
        kwargs["max_loras"] = max(int(getattr(args, "max_loras", 1)), len(lora_modules))
        kwargs["enable_mixed_moe_lora_format"] = True

    if supported_fields is not None:
        kwargs = {k: v for k, v in kwargs.items() if k in supported_fields}
    return kwargs


def build_app(
    args: argparse.Namespace,
    *,
    engine: Any | None = None,
    sampling_params_cls: Any | None = None,
    lora_request_factory: Any | None = None,
):
    from PIL import Image

    enable_lora = bool(getattr(args, "enable_lora", False))
    enable_routed_experts = bool(getattr(args, "enable_return_routed_experts", False))
    token = Path(args.token_file).read_text(encoding="utf-8").strip() if getattr(args, "token_file", "") else ""
    recorder: Qwen4TurnRecorder | None = None
    if getattr(args, "capture_dir", ""):
        tag = f"{args.served_name}-gpu{os.environ.get('CUDA_VISIBLE_DEVICES', 'all').replace(',', '_')}-p{args.port}"
        recorder = Qwen4TurnRecorder(Path(args.capture_dir), replica_tag=tag)

    registry: DynamicAdapterRegistry | None = None
    if engine is None:
        from vllm import SamplingParams as VllmSamplingParams
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        sampling_params_cls = sampling_params_cls or VllmSamplingParams
        if enable_lora:
            if lora_request_factory is None:
                from vllm.lora.request import LoRARequest

                lora_request_factory = LoRARequest
            active_file = getattr(args, "active_adapter_file", "") or None
            registry = DynamicAdapterRegistry(
                list(getattr(args, "lora_module", []) or []),
                active_file,
                lora_request_factory=lora_request_factory,
            )

        supported = {f.name for f in dataclass_fields(AsyncEngineArgs)}
        eng_kwargs = build_engine_kwargs(args, supported_fields=supported)
        # Coerce engram_config dict to EngramConfig if present and importable
        if "engram_config" in eng_kwargs and isinstance(eng_kwargs["engram_config"], dict):
            try:
                from vllm.config.engram import EngramConfig

                eng_kwargs["engram_config"] = EngramConfig(**eng_kwargs["engram_config"])
            except Exception:
                pass

        engine_args = AsyncEngineArgs(**eng_kwargs)
        engine = AsyncLLM.from_engine_args(engine_args)
    else:
        # Validate engine invariants even when running with an injected mock engine in CPU tests
        build_engine_kwargs(args)
        if sampling_params_cls is None:
            sampling_params_cls = lambda **kw: kw
        if enable_lora:
            active_file = getattr(args, "active_adapter_file", "") or None
            registry = DynamicAdapterRegistry(
                list(getattr(args, "lora_module", []) or []),
                active_file,
                lora_request_factory=lora_request_factory,
            )

    app = FastAPI()
    stats_state: dict[str, Any] = {
        "inflight": 0,
        "peak_inflight": 0,
        "inflight_sum": 0,
        "total_reqs": 0,
        "total_prompt_tok": 0,
        "total_gen_tok": 0,
        "ttft_sum_s": 0.0,
        "tpot_sum_ms": 0.0,
        "tpot_count": 0,
        "recorded_turns": 0,
        "started_at": time.time(),
    }

    def check_auth(req: Request) -> None:
        if not token:
            return
        if req.headers.get("authorization", "") != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    def resolve_adapter_or_400(explicit: str | None = None) -> ResolvedAdapter:
        if registry is None:
            if explicit is not None and str(explicit).strip() not in ("", "base"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Adapter {explicit!r} requested but server was launched without --enable-lora",
                )
            return BASE_ADAPTER
        try:
            return registry.resolve(explicit)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _run_engine_generate(prompt_payload: Any, sp: Any, request_id: str, ad: ResolvedAdapter):
        if enable_lora:
            return engine.generate(prompt_payload, sp, request_id=request_id, lora_request=ad.lora_request)
        return engine.generate(prompt_payload, sp, request_id=request_id)

    @app.get("/health")
    async def health():
        ad = resolve_adapter_or_400()
        return {
            "status": "ok",
            "served_name": args.served_name,
            "model": args.model,
            "tp": args.tp,
            "ep": bool(args.enable_expert_parallel),
            "mtp_tokens": int(args.mtp_tokens),
            "enable_lora": enable_lora,
            "enable_return_routed_experts": enable_routed_experts,
            "active_adapter": ad.name,
            "active_adapter_path": ad.path,
            "active_adapter_int_id": ad.lora_int_id,
            "registered_adapters": registry.list_names() if registry is not None else ["base"],
            "inflight": stats_state["inflight"],
        }

    @app.get("/v1/models")
    async def models(req: Request):
        check_auth(req)
        ad = resolve_adapter_or_400()
        if registry is None:
            return {
                "object": "list",
                "served_name": args.served_name,
                "active_adapter": args.served_name,
                "active_adapter_path": None,
                "active_adapter_int_id": None,
                "registered_adapters": ["base"],
                "data": [{"id": args.served_name, "object": "model", "active": True}],
            }
        data: list[dict[str, Any]] = [
            {
                "id": args.served_name,
                "object": "model",
                "active": True,
                "adapter": ad.name,
                "adapter_path": ad.path,
                "adapter_int_id": ad.lora_int_id,
            }
        ]
        for name in registry.list_names():
            if name != args.served_name:
                data.append({"id": name, "object": "model", "active": name == ad.name})
        return {
            "object": "list",
            "served_name": args.served_name,
            "active_adapter": ad.name,
            "active_adapter_path": ad.path,
            "active_adapter_int_id": ad.lora_int_id,
            "registered_adapters": registry.list_names(),
            "data": data,
        }

    @app.get("/metrics")
    async def metrics():
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
        from vllm.v1.metrics.prometheus import get_prometheus_registry

        return Response(
            content=generate_latest(get_prometheus_registry()),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.post("/reset_prefix_cache")
    async def reset_prefix_cache(req: Request):
        check_auth(req)
        ok_pc = await engine.reset_prefix_cache()
        try:
            await engine.reset_mm_cache()
        except Exception:
            pass
        return JSONResponse({"ok": bool(ok_pc)})

    @app.get("/stats")
    async def stats():
        ad = resolve_adapter_or_400()
        n = max(1, stats_state["total_reqs"])
        tc = max(1, stats_state["tpot_count"])
        return {
            "served_name": args.served_name,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
            "active_adapter": ad.name,
            "active_adapter_path": ad.path,
            "active_adapter_int_id": ad.lora_int_id,
            "registered_adapters": registry.list_names() if registry is not None else ["base"],
            "inflight": stats_state["inflight"],
            "peak_inflight": stats_state["peak_inflight"],
            "mean_inflight_at_start": round(stats_state["inflight_sum"] / n, 3),
            "total_reqs": stats_state["total_reqs"],
            "total_prompt_tok": stats_state["total_prompt_tok"],
            "total_gen_tok": stats_state["total_gen_tok"],
            "mean_ttft_s": round(stats_state["ttft_sum_s"] / n, 4),
            "mean_tpot_ms": round(stats_state["tpot_sum_ms"] / tc, 3) if stats_state["tpot_count"] else None,
            "recorded_turns": stats_state["recorded_turns"],
            "uptime_s": round(time.time() - stats_state["started_at"], 1),
        }

    async def _prep_prompt(
        body: dict[str, Any], *, normalize: bool = True
    ) -> tuple[str, str, list[bytes], Any, bool]:
        raw_imgs = body.get("image_data") or []
        if isinstance(raw_imgs, str):
            raw_imgs = [raw_imgs]
        raw_img_bytes: list[bytes] = []
        pil_images = []
        if raw_imgs:
            raw_img_bytes = await asyncio.gather(*[asyncio.to_thread(decode_image_bytes, x) for x in raw_imgs])
            pil_images = await asyncio.gather(
                *[asyncio.to_thread(lambda b: Image.open(io.BytesIO(b)).convert("RGB"), b) for b in raw_img_bytes]
            )
        try:
            raw_prompt, norm_prompt, payload, used_token_ids = build_prompt_payload(
                body,
                reasoning_effort=getattr(args, "reasoning_effort", ""),
                normalize=normalize,
                pil_images=pil_images,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return raw_prompt, norm_prompt, raw_img_bytes, payload, used_token_ids

    @app.post("/generate")
    async def generate(req: Request):
        check_auth(req)
        body = await req.json()
        normalize = bool(body.get("normalize", True))
        raw_prompt, norm_prompt, raw_img_bytes, prompt_payload, used_token_ids = await _prep_prompt(
            body, normalize=normalize
        )
        ad = resolve_adapter_or_400(body.get("adapter"))

        sp_in = body.get("sampling_params") or {}
        temperature = float(sp_in.get("temperature", 0.0))
        top_p = float(sp_in.get("top_p", 1.0)) if temperature > 0.0 else 1.0
        max_tokens = int(sp_in.get("max_new_tokens", sp_in.get("max_tokens", 2048)))
        ignore_eos = bool(sp_in.get("ignore_eos", False))
        seed = sp_in.get("sampling_seed", sp_in.get("seed"))
        stop_strs = None if ignore_eos else sp_in.get("stop")
        want_logprobs = bool(args.capture_logprobs or body.get("return_logprob"))

        # CRITICAL: skip_special_tokens=False AND spaces_between_special_tokens=False so Qwen4
        # <think>, </think>, <tool_call>, </tool_call> survive with ZERO injected whitespace!
        sp = sampling_params_cls(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
            stop=stop_strs,
            stop_token_ids=None if ignore_eos else STOP_TOKEN_IDS,
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
            seed=int(seed) if seed is not None else None,
            logprobs=1 if want_logprobs else None,
        )

        request_id = f"req-{uuid.uuid4().hex}"
        t0 = time.monotonic()
        t_first: float | None = None
        stats_state["inflight"] += 1
        inflight_at_start = stats_state["inflight"]
        if inflight_at_start > stats_state["peak_inflight"]:
            stats_state["peak_inflight"] = inflight_at_start
        try:
            final_out = None
            async for out in _run_engine_generate(prompt_payload, sp, request_id, ad):
                if t_first is None and out.outputs and len(out.outputs[0].token_ids or []) > 0:
                    t_first = time.monotonic()
                final_out = out
        finally:
            stats_state["inflight"] -= 1

        if final_out is None or not final_out.outputs:
            raise HTTPException(status_code=500, detail="Empty generation output")

        t_end = time.monotonic()
        comp = final_out.outputs[0]
        raw_text = comp.text or ""
        clean_text = strip_qwen4_eos_tokens(raw_text)
        fr_raw = (comp.finish_reason or "stop").lower()
        fr_type = "length" if "length" in fr_raw else "stop"
        prompt_token_ids = list(final_out.prompt_token_ids or [])
        output_token_ids = list(comp.token_ids or [])
        output_logprobs = extract_token_logprobs(output_token_ids, comp.logprobs) if want_logprobs else []
        routed_experts_raw = extract_routed_experts(final_out, comp) if enable_routed_experts else None
        routed_experts_summary: dict[str, Any] | None = None

        latency_s = round(t_end - t0, 4)
        ttft_s = round((t_first - t0) if t_first is not None else (t_end - t0), 4)
        n_out = len(output_token_ids)
        tpot_ms: float | None = None
        if n_out > 1 and t_first is not None:
            tpot_ms = round(((t_end - t_first) / (n_out - 1)) * 1000.0, 3)

        stats_state["total_reqs"] += 1
        stats_state["inflight_sum"] += inflight_at_start
        stats_state["total_prompt_tok"] += len(prompt_token_ids)
        stats_state["total_gen_tok"] += n_out
        stats_state["ttft_sum_s"] += ttft_s
        if tpot_ms is not None:
            stats_state["tpot_sum_ms"] += tpot_ms
            stats_state["tpot_count"] += 1

        if recorder is not None:
            image_shas = await asyncio.to_thread(recorder.store_images, raw_img_bytes) if raw_img_bytes else []
            if routed_experts_raw is not None:
                routed_experts_summary = await asyncio.to_thread(
                    recorder.store_routed_experts, request_id, routed_experts_raw
                )
            turn_rec: dict[str, Any] = {
                "ts": time.time(),
                "served_name": args.served_name,
                "request_id": request_id,
                "adapter": ad.name,
                "adapter_path": ad.path,
                "adapter_int_id": ad.lora_int_id,
                "used_prompt_token_ids": used_token_ids,
                "temperature": temperature,
                "top_p": top_p,
                "sampling_seed": int(seed) if seed is not None else None,
                "finish_reason": fr_type,
                "latency_s": latency_s,
                "ttft_s": ttft_s,
                "tpot_ms": tpot_ms,
                "inflight_at_start": inflight_at_start,
                "prompt_sha256": sha256_text(norm_prompt),
                "raw_prompt_sha256": sha256_text(raw_prompt),
                "response_sha256": sha256_text(clean_text),
                "image_sha256s": image_shas,
                "prompt_text": norm_prompt,
                "response_text": clean_text,
                "prompt_token_ids": prompt_token_ids,
                "output_token_ids": output_token_ids,
                "output_logprobs": output_logprobs,
            }
            if routed_experts_summary is not None:
                turn_rec["routed_experts"] = routed_experts_summary
            await asyncio.to_thread(recorder.record_turn, turn_rec)
            stats_state["recorded_turns"] += 1
        elif routed_experts_raw is not None:
            routed_experts_summary = summarize_routed_experts(routed_experts_raw)

        meta_info: dict[str, Any] = {
            "request_id": request_id,
            "finish_reason": {"type": fr_type},
            "prompt_tokens": len(prompt_token_ids),
            "completion_tokens": n_out,
            "served_name": args.served_name,
            "adapter": ad.name,
            "adapter_int_id": ad.lora_int_id,
            "used_prompt_token_ids": used_token_ids,
            "latency_s": latency_s,
            "ttft_s": ttft_s,
            "tpot_ms": tpot_ms,
            "inflight_at_start": inflight_at_start,
            "has_logprobs": bool(output_logprobs),
            "has_routed_experts": routed_experts_summary is not None,
        }
        if routed_experts_summary is not None:
            meta_info["routed_experts"] = routed_experts_summary
        if body.get("return_logprob") and output_logprobs:
            meta_info["output_token_logprobs"] = [
                [lp, tid] for lp, tid in zip(output_logprobs, output_token_ids)
            ]
        return JSONResponse({"text": clean_text, "meta_info": meta_info})

    @app.post("/prompt_logprobs")
    async def prompt_logprobs(req: Request):
        check_auth(req)
        body = await req.json()
        normalize = bool(body.get("normalize", False))
        _, _, _, prompt_payload, used_token_ids = await _prep_prompt(body, normalize=normalize)
        ad = resolve_adapter_or_400(body.get("adapter"))
        k = int(body.get("prompt_logprobs", 1))
        tail_n = int(body.get("tail_tokens", 0))
        sp = sampling_params_cls(
            temperature=0.0,
            max_tokens=1,
            prompt_logprobs=k,
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
        )
        request_id = f"plp-{uuid.uuid4().hex}"
        t0 = time.monotonic()
        final_out = None
        async for out in _run_engine_generate(prompt_payload, sp, request_id, ad):
            final_out = out
        dt = round(time.monotonic() - t0, 4)
        if final_out is None:
            raise HTTPException(status_code=500, detail="Empty prompt_logprobs output")
        p_ids = list(final_out.prompt_token_ids or [])
        plps = final_out.prompt_logprobs or []
        token_lps: list[float | None] = []
        for tid, step_lp in zip(p_ids, plps):
            if step_lp is None:
                token_lps.append(None)
                continue
            entry = step_lp.get(tid)
            if entry is None:
                entry = step_lp.get(str(tid))
            token_lps.append(float(getattr(entry, "logprob", entry)) if entry is not None else None)
        non_none = [x for x in token_lps if x is not None]
        resp: dict[str, Any] = {
            "ok": bool(non_none),
            "served_name": args.served_name,
            "adapter": ad.name,
            "adapter_path": ad.path,
            "adapter_int_id": ad.lora_int_id,
            "used_prompt_token_ids": used_token_ids,
            "prompt_tokens": len(p_ids),
            "scored_positions": len(non_none),
            "latency_s": dt,
            "prefill_tok_per_s": round(len(p_ids) / max(dt, 1e-3), 1),
        }
        if tail_n > 0:
            resp["tail_token_ids"] = p_ids[-tail_n:]
            resp["tail_logprobs"] = token_lps[-tail_n:]
        if enable_routed_experts:
            comp0 = final_out.outputs[0] if getattr(final_out, "outputs", None) else None
            re_raw = extract_routed_experts(final_out, comp0)
            if re_raw is not None:
                if recorder is not None and bool(body.get("record_routed_experts", False)):
                    resp["routed_experts"] = await asyncio.to_thread(
                        recorder.store_routed_experts, request_id, re_raw
                    )
                else:
                    resp["routed_experts"] = summarize_routed_experts(re_raw)
        return JSONResponse(resp)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B vLLM SGLang-compat server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--quantization", default="")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-seqs", type=int, default=48)
    parser.add_argument("--max-num-batched-tokens", type=int, default=0)
    parser.add_argument("--limit-mm-image", type=int, default=1)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--moe-backend", default="auto")
    parser.add_argument("--engram-cpu-offload", action="store_true", default=True)
    parser.add_argument("--no-engram-cpu-offload", dest="engram_cpu_offload", action="store_false")
    parser.add_argument("--mtp-tokens", type=int, default=0)
    parser.add_argument("--speculative-config", default="")
    parser.add_argument("--enable-lora", action="store_true")
    parser.add_argument("--max-lora-rank", type=int, default=64)
    parser.add_argument("--max-loras", type=int, default=2)
    parser.add_argument(
        "--lora-module",
        action="append",
        default=[],
        help="Optional pre-registered LoRA adapter(s) as name=/abs/path",
    )
    parser.add_argument(
        "--active-adapter-file",
        default="",
        help="Optional file containing active adapter directive ('base', 'name', or 'name=/abs/path') for 0s hot-swap",
    )
    parser.add_argument(
        "--enable-return-routed-experts",
        action="store_true",
        help="Capture MoE routed_experts (R3); fail-closed if MTP/speculative decoding is enabled",
    )
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--token-file", default="")
    parser.add_argument("--capture-dir", default="")
    parser.add_argument("--capture-logprobs", action="store_true")
    args = parser.parse_args()

    import uvicorn

    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
