"""Universal, algorithm-agnostic rollout records for OPD / RL / evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def extract_think_chars(response_text: str) -> int:
    """Count reasoning characters for Qwen3.5 thinking responses.

    Supports both full `<think>...</think>` blocks and chat-template prompts where
    `<think>\\n` ends the prompt so `response_text` begins with reasoning and ends
    with `</think>`.
    """
    matches = _THINK_RE.findall(response_text)
    if matches:
        return sum(len(m) for m in matches)
    if "<think>" in response_text:
        return len(response_text.split("<think>", 1)[1])
    if "</think>" in response_text:
        return len(response_text.split("</think>", 1)[0])
    return 0


@dataclass
class TurnRecord:
    turn_index: int
    prompt_text: str
    image_paths: list[str]
    response_text: str
    output_ids: list[int]
    behavior_logprobs: list[float]
    finish_reason: str
    think_chars: int
    parsed_actions: list[str] = field(default_factory=list)
    model_output_error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    gen_wall_seconds: float = 0.0
    step_wall_seconds: float = 0.0
    step_rpc_seconds: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurnRecord":
        return cls(**data)


@dataclass
class EpisodeRecord:
    episode_id: str
    run_id: str
    task_id: str
    application: str
    split: str
    seed: int
    policy_version: int
    lora_path: str | None
    status: str
    reward: float | None
    success: bool | None
    instruction: str
    turns: list[TurnRecord]
    reset_seconds: float = 0.0
    wait_standby_seconds: float = 0.0
    verify_seconds: float = 0.0
    wall_seconds: float = 0.0
    error_type: str | None = None
    error_detail: str | None = None
    episode_dir: str = ""
    loop_stopped: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["turns"] = [asdict(t) for t in self.turns]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeRecord":
        turns = [TurnRecord.from_dict(t) for t in data.get("turns", [])]
        copied = {k: v for k, v in data.items() if k != "turns"}
        return cls(turns=turns, **copied)

    @property
    def trainable_turns(self) -> list[TurnRecord]:
        return [t for t in self.turns if t.output_ids]

    @property
    def mean_think_chars(self) -> float:
        if not self.turns:
            return 0.0
        return sum(t.think_chars for t in self.turns) / len(self.turns)

    @property
    def total_output_tokens(self) -> int:
        return sum(len(t.output_ids) for t in self.turns)


def save_episode_record(record: EpisodeRecord, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(record.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def load_episode_record(path: str | Path) -> EpisodeRecord:
    return EpisodeRecord.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
