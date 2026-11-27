"""Frozen Qwen3.5-9B teacher scorer and shared exact prompt+output_ids turn encoder."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import time
from typing import Any

from PIL import Image
import torch

from g1.runtime.rollouts.records import EpisodeRecord, TurnRecord
from .objective import TeacherTopKTargets, pack_teacher_topk


def build_turn_model_inputs(
    processor: Any,
    turn: TurnRecord,
    episode_dir: str | Path,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Build exact multimodal model inputs for [prompt + output_ids[:-1]] predicting output_ids.

    Matches g1/data/native.py: processes prompt + images via AutoProcessor, then
    appends exact SGLang output_ids without re-tokenizing prompt+response together.
    Returns (model_inputs_for_prefix_plus_response_minus_1, target_ids_1d).
    """
    if not turn.output_ids:
        raise ValueError(f"Turn {turn.turn_index} has empty output_ids")

    ep_dir = Path(episode_dir)
    images = []
    for rel in turn.image_paths:
        p = Path(rel)
        img_path = p if p.is_absolute() else (ep_dir / rel)
        with Image.open(img_path) as im:
            images.append(im.convert("RGB"))

    kwargs: dict[str, Any] = {
        "text": [turn.prompt_text],
        "return_tensors": "pt",
        "padding": False,
        "truncation": False,
        "add_special_tokens": False,
    }
    if images:
        kwargs["images"] = images

    prefix = processor(**kwargs)
    prompt_ids = prefix["input_ids"]                       # [1, P]
    target_ids = torch.tensor(turn.output_ids, dtype=torch.long)  # [L]
    resp_ids = target_ids.unsqueeze(0)                     # [1, L]

    full_ids = torch.cat([prompt_ids, resp_ids], dim=1)    # [1, P + L]
    full_mask = torch.cat([prefix["attention_mask"], torch.ones_like(resp_ids)], dim=1)

    # Shift by 1 for next-token prediction: feed positions 0 .. P+L-2;
    # the last L positions (P-1 .. P+L-2) predict target_ids[0 .. L-1].
    inputs: dict[str, torch.Tensor] = {
        "input_ids": full_ids[:, :-1],
        "attention_mask": full_mask[:, :-1],
    }
    for key, val in prefix.items():
        if key in {"input_ids", "attention_mask"}:
            continue
        if key == "mm_token_type_ids":
            pad_zeros = torch.zeros_like(resp_ids, dtype=val.dtype)
            inputs[key] = torch.cat([val, pad_zeros], dim=1)[:, :-1]
        elif key == "token_type_ids":
            pad_zeros = torch.zeros_like(resp_ids, dtype=val.dtype)
            inputs[key] = torch.cat([val, pad_zeros], dim=1)[:, :-1]
        else:
            inputs[key] = val
    return inputs, target_ids


def forward_response_logits(
    model: Any,
    inputs: dict[str, torch.Tensor],
    num_response_tokens: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Run forward pass and return ONLY the last L response logits [L, V]."""
    moved = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    try:
        out = model(**moved, logits_to_keep=int(num_response_tokens), use_cache=False)
    except TypeError:
        out = model(**moved, use_cache=False)
    logits = out.logits
    if logits.shape[1] != num_response_tokens:
        logits = logits[:, -num_response_tokens:, :]
    return logits[0]  # [L, V]


class TeacherScorer(ABC):
    """Pluggable teacher scoring interface (local 9B HF, future 27B/remote vLLM/SGLang)."""

    @abstractmethod
    def score_episode(self, episode: EpisodeRecord) -> tuple[list[TeacherTopKTargets], dict[str, Any]]:
        """Score every trainable turn of an episode and return CPU-resident TeacherTopKTargets + stats."""


class LocalHFTopKTeacher(TeacherScorer):
    """Frozen local HuggingFace Qwen3.5-9B scorer producing compact Top-K + OTHER targets."""

    def __init__(
        self,
        model_path: str | Path,
        processor: Any,
        device: str = "cuda:0",
        *,
        k: int = 64,
        tau: float = 1.0,
        attn_implementation: str = "sdpa",
        model: Any | None = None,
    ):
        self.model_path = str(model_path)
        self.processor = processor
        self.device = torch.device(device)
        self.k = int(k)
        self.tau = float(tau)
        self.attn_implementation = attn_implementation
        self._on_gpu = True

        if model is not None:
            self.model = model
        else:
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_implementation,
                local_files_only=True,
                trust_remote_code=False,
            )
            self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def offload_to_cpu(self) -> None:
        if self._on_gpu and self.device.type == "cuda":
            self.model.to("cpu")
            torch.cuda.empty_cache()
            self._on_gpu = False

    def reload_to_gpu(self) -> None:
        if not self._on_gpu and self.device.type == "cuda":
            self.model.to(self.device)
            self._on_gpu = True

    @torch.inference_mode()
    def score_episode(self, episode: EpisodeRecord) -> tuple[list[TeacherTopKTargets], dict[str, Any]]:
        reload_started = time.monotonic()
        self.reload_to_gpu()
        t0 = time.monotonic()
        targets: list[TeacherTopKTargets] = []
        total_tokens = 0
        total_input_tokens = 0
        for turn in episode.trainable_turns:
            inputs, target_ids = build_turn_model_inputs(self.processor, turn, episode.episode_dir)
            logits = forward_response_logits(self.model, inputs, len(turn.output_ids), self.device)
            tgt = pack_teacher_topk(logits, target_ids, k=self.k, tau=self.tau).cpu()
            targets.append(tgt)
            total_tokens += len(turn.output_ids)
            total_input_tokens += inputs["input_ids"].shape[-1]
        wall = time.monotonic() - t0
        stats = {
            "episode_id": episode.episode_id,
            "scored_turns": len(targets),
            "scored_tokens": total_tokens,
            "input_tokens": total_input_tokens,
            "reload_seconds": t0 - reload_started,
            "wall_seconds": round(wall, 3),
            "tokens_per_sec": round(total_tokens / max(wall, 1e-6), 1),
        }
        return targets, stats
