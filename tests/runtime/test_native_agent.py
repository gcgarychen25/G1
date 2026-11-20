"""Native CUA-Lite/processor integration with fixture inference and fixture VM.

Requires source checkout + optional multimodal dependencies. Never establishes
real task execution, serving compatibility, training, or benchmark performance.
"""
import asyncio
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
CUA = ROOT / ".upstream/cua-lite"
pytestmark = pytest.mark.skipif(not CUA.exists(), reason="pinned CUA-Lite source unavailable")


def test_native_parser_processor_history_and_official_bridge(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    sys.path.insert(0, str(CUA))
    from PIL import Image
    from transformers import AutoProcessor
    from lite.agents import make
    from lite.core.metadata import LiteCUAMetadata
    from lite.core.tools.calls import runtime_rejected_reason
    from lite.core.tools.extra_tools import LiteFinishToolSet
    from lite.core.tools.results import LiteToolResult
    from lite.gym.envs.osworld.main import to_pyautogui
    from lite.gym.types import LiteEnvObservation, LiteEnvStepResult
    from lite.gym.utils.feedback.ingress import prepare_env_tool_calls
    from g1.contracts import load_config
    from g1.runtime.runner import _execute
    from g1.runtime.serving import SGLangClient

    assert to_pyautogui("click", {"coordinate": [500, 500]}, 1920, 1080) == "pyautogui.click(960, 540, button='left')"
    output = io.BytesIO()
    Image.new("RGB", (320, 240), (35, 65, 90)).save(output, format="PNG")
    screenshot = output.getvalue()
    class FixtureDesktop:
        def __init__(self, **kwargs):
            self.calls = []
        def reset(self, **kwargs):
            return {"screenshot": screenshot, "instruction": "Click the middle of the fixture screen."}
        def step(self, command, pause):
            self.calls.append(command)
            return self.reset(), 0.0, command == "DONE", {}
        def evaluate(self):
            return 0.0
        def close(self):
            pass
    metadata = LiteCUAMetadata(dims=("desktop", "use"),
        extra_tool_schemas=LiteFinishToolSet.get_tool_schemas(include=["terminate"]),
        others={"env_id": "osworld", "task_id": "fixture", "domain": "os"})
    bindings = SimpleNamespace(make_agent=make, desktop_class=FixtureDesktop,
        processor_class=AutoProcessor, metadata=metadata, observation=LiteEnvObservation,
        step_result=LiteEnvStepResult, tool_result=LiteToolResult, prepare=prepare_env_tool_calls,
        rejected_reason=runtime_rejected_reason, to_pyautogui=to_pyautogui)
    responses = [
        '<tool_call>\n<function=computer_use>\n<parameter=action>left_click</parameter>\n<parameter=coordinate>[500, 500]</parameter>\n</function>\n</tool_call>',
        '<tool_call>\n<function=terminate>\n<parameter=status>success</parameter>\n</function>\n</tool_call>']
    payloads = []
    def request(self, route, data=None):
        if route == "/get_model_info":
            return {"model_path": "Qwen3.5-4B"}
        payloads.append(data)
        return {"text": responses.pop(0), "meta_info": {"finish_reason": {"type": "stop"},
                "prompt_tokens": 100, "completion_tokens": 30}}
    monkeypatch.setattr(SGLangClient, "_request", request)
    config = load_config(ROOT / "configs/runtime/g0.json")
    config["model"]["checkpoint_path"] = str(ROOT / "Qwen3.5-4B")
    record = asyncio.run(_execute({"task_id": "fixture", "application": "os"}, {}, config,
                                   tmp_path, "fixture-run", "fixture-attempt", 42, bindings))
    assert record["execution_mode"] == "fixture"
    assert record["status"] == "completed", (tmp_path / "error.json").read_text() if (tmp_path / "error.json").exists() else record
    assert record["success"] is False and record["reward"] == 0.0
    assert record["steps"] == 2
    assert len(payloads[0]["image_data"]) == 1
    assert len(payloads[1]["image_data"]) == 2
    assert "left_click" in payloads[1]["text"]
    sample = json.loads((tmp_path / "lite-sample.json").read_text())
    assert len(sample["images"]) == 3
    assert sample["metadata"]["others"]["task_id"] == "fixture"
    assert json.loads((tmp_path / "teardown.json").read_text())["status"] == "completed"


def test_native_malformed_xml_is_explicit_model_error():
    sys.path.insert(0, str(CUA))
    from lite.agents import make
    from lite.core.metadata import LiteCUAMetadata
    async def unused_generate(**kwargs):
        raise AssertionError("parser test never calls a model")
    agent = make("Qwen/Qwen3.5-4B", env=SimpleNamespace(metadata=LiteCUAMetadata(dims=("desktop", "use"))),
                 processor=None, generate_fn=unused_generate, enable_thinking=False)
    malformed = '<tool_call><function=computer_use><parameter=action>left_click</parameter></function></tool_call>'
    _, message, error = agent._parse_generation_response(malformed, call_id_start=0)
    assert error is not None
    assert not message.get("tool_calls")
