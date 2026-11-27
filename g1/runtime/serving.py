"""Bounded SGLang /generate client retaining the exact multimodal input."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from g1.contracts import write_json


class InfrastructureError(RuntimeError):
    pass


class ModelActionError(ValueError):
    pass


class EnvironmentError(RuntimeError):
    pass


def redact(text: str) -> str:
    """Remove known external secret values from text before writing diagnostics."""
    for key, value in os.environ.items():
        if len(value) >= 8 and re.search(r"TOKEN|SECRET|PASSWORD|API_KEY|ACCESS_KEY", key, re.I):
            text = text.replace(value, "[REDACTED]")
    return text


def safe_value(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_value(v) for v in value]
    return value


class SGLangClient:
    def __init__(self, config: dict, output_dir: str | Path, seed: int):
        self.config = config
        self.output_dir = Path(output_dir)
        self.seed = seed
        self.turn = 0
        self.input_tokens: int | None = 0
        self.output_tokens: int | None = 0
        self.turn_records: list[dict] = []

    def _request(self, route, data=None):
        headers = {"Content-Type": "application/json"}
        key_env = self.config.get("credential_env")
        if key_env:
            credential = os.environ.get(key_env)
            if not credential:
                raise InfrastructureError("configured inference credential environment variable is missing")
            headers["Authorization"] = "Bearer " + credential
        base_url = self.config.get("url") or self.config.get("base_url")
        if not base_url:
            raise InfrastructureError("SGLangClient config requires 'url' or 'base_url'")
        timeout = float(self.config.get("request_timeout_seconds", self.config.get("timeout_seconds", 180.0)))
        request = urllib.request.Request(base_url.rstrip("/") + route,
                                         data=json.dumps(data).encode() if data is not None else None,
                                         headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            raise InfrastructureError(f"SGLang request failed ({type(exc).__name__})") from exc

    async def verify_model(self, expected_path: str):
        info = await asyncio.to_thread(self._request, "/get_model_info")
        actual = info.get("model_path")
        if actual != expected_path:
            raise InfrastructureError("SGLang model_path does not match the registered served_checkpoint_path")
        write_json(self.output_dir / "server-model.json", safe_value(info))
        return info

    async def load_lora_adapter(self, lora_name: str, lora_path: str):
        payload = {"lora_name": lora_name, "lora_path": str(lora_path)}
        return await asyncio.to_thread(self._request, "/load_lora_adapter", payload)

    async def unload_lora_adapter(self, lora_name: str):
        payload = {"lora_name": lora_name}
        return await asyncio.to_thread(self._request, "/unload_lora_adapter", payload)

    async def update_weights_from_disk(
        self,
        model_path: str,
        *,
        flush_cache: bool = True,
        weight_version: str | None = None,
    ):
        payload: dict = {"model_path": str(model_path), "flush_cache": bool(flush_cache)}
        if weight_version is not None:
            payload["weight_version"] = str(weight_version)
        return await asyncio.to_thread(self._request, "/update_weights_from_disk", payload)

    async def __call__(self, *, prompt, images, messages=None, lora_path=None, return_logprob=None, **_):
        turn_dir = self.output_dir / "requests" / f"{self.turn:04d}"
        turn_dir.mkdir(parents=True, exist_ok=False)
        self.turn += 1
        encoded = []
        image_files = []
        for index, image in enumerate(images):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            raw = buffer.getvalue()
            name = f"image-{index:03d}.png"
            (turn_dir / name).write_bytes(raw)
            image_files.append(name)
            encoded.append(base64.b64encode(raw).decode("ascii"))
        sampling = {"temperature": self.config["temperature"],
                    "max_new_tokens": self.config["max_new_tokens"],
                    "sampling_seed": self.seed}
        for opt_key in ("top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"):
            if opt_key in self.config and self.config[opt_key] is not None:
                sampling[opt_key] = self.config[opt_key]
        payload = {"text": prompt, "sampling_params": sampling}
        if encoded:
            payload["image_data"] = encoded
        active_lora = lora_path if lora_path is not None else self.config.get("lora_path")
        if active_lora:
            payload["lora_path"] = active_lora
        want_logprob = bool(self.config.get("return_logprob", False) if return_logprob is None else return_logprob)
        if want_logprob:
            payload["return_logprob"] = True
        # Image bytes live once; input paths preserve request image order.
        write_json(turn_dir / "request.json", safe_value({"text": prompt,
                   "sampling_params": sampling, "image_files": image_files,
                   "messages": messages,
                   **({"lora_path": active_lora} if active_lora else {}),
                   **({"return_logprob": True} if want_logprob else {})}))
        request_started = time.monotonic()
        result = await asyncio.to_thread(self._request, "/generate", payload)
        gen_wall_seconds = time.monotonic() - request_started
        write_json(turn_dir / "response.json", safe_value(result))
        try:
            text = result["text"]
            meta = result["meta_info"]
            finish = meta["finish_reason"]["type"]
            if not isinstance(text, str) or not isinstance(finish, str):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise InfrastructureError("SGLang returned an invalid generation envelope") from exc
        for field, key in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
            value = meta.get(key)
            previous = getattr(self, field)
            setattr(self, field, previous + value if previous is not None and type(value) is int and value >= 0 else None)
        output_ids = result.get("output_ids")
        behavior_logprobs = None
        raw_logprobs = meta.get("output_token_logprobs")
        if isinstance(raw_logprobs, list) and raw_logprobs:
            parsed_ids = []
            parsed_lps = []
            for entry in raw_logprobs:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    lp, tok_id = entry[0], entry[1]
                    if lp is None or type(tok_id) is not int:
                        parsed_ids, parsed_lps = [], []
                        break
                    parsed_lps.append(float(lp))
                    parsed_ids.append(tok_id)
            if parsed_ids:
                if output_ids is None:
                    output_ids = parsed_ids
                behavior_logprobs = parsed_lps
        out = {"response": text, "finish_reason": finish}
        if isinstance(output_ids, list):
            out["output_ids"] = output_ids
        if isinstance(behavior_logprobs, list):
            out["behavior_logprobs"] = behavior_logprobs
        self.turn_records.append({
            "turn_index": self.turn,
            "prompt_text": prompt,
            "image_paths": [str((turn_dir / name).relative_to(self.output_dir)) for name in image_files],
            "response_text": text,
            "finish_reason": finish,
            "output_ids": output_ids or [],
            "behavior_logprobs": behavior_logprobs or [],
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": meta.get("completion_tokens"),
            "gen_wall_seconds": gen_wall_seconds,
        })
        return out
