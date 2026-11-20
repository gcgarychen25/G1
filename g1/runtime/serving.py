"""Bounded SGLang /generate client retaining the exact multimodal input."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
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

    def _request(self, route, data=None):
        headers = {"Content-Type": "application/json"}
        key_env = self.config.get("credential_env")
        if key_env:
            credential = os.environ.get(key_env)
            if not credential:
                raise InfrastructureError("configured inference credential environment variable is missing")
            headers["Authorization"] = "Bearer " + credential
        request = urllib.request.Request(self.config["url"].rstrip("/") + route,
                                         data=json.dumps(data).encode() if data is not None else None,
                                         headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.config["request_timeout_seconds"]) as response:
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

    async def __call__(self, *, prompt, images, messages=None, **_):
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
        payload = {"text": prompt, "sampling_params": sampling}
        if encoded:
            payload["image_data"] = encoded
        # Image bytes live once; input paths preserve request image order.
        write_json(turn_dir / "request.json", safe_value({"text": prompt,
                   "sampling_params": sampling, "image_files": image_files,
                   "messages": messages}))
        result = await asyncio.to_thread(self._request, "/generate", payload)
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
        return {"response": text, "finish_reason": finish}
