"""Portable contract tests; these are not model/environment benchmark evidence."""
import asyncio
import base64
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from g1.contracts import ContractError, hash_file, load_config
from g1.runtime.bridge import OfficialBridge
from g1.runtime.preflight import checkpoint_fingerprint, load_task, validate_config
from g1.runtime.serving import EnvironmentError, InfrastructureError, ModelActionError, SGLangClient, redact


@pytest.fixture
def config():
    return load_config(Path(__file__).resolve().parents[2] / "configs/runtime/g0.json")


@pytest.mark.parametrize("mutation", [
    lambda c: c["environment"].update(provider="aws"),
    lambda c: c["environment"].update(max_steps=0),
    lambda c: c["agent"].update(fold_size=5),
    lambda c: c["agent"].update(enable_thinking="false"),
    lambda c: c["server"].update(request_timeout_seconds=0),
    lambda c: c["server"].update(url="https://paid.example"),
    lambda c: c["server"].update(url="http://user:secret@localhost:30000"),
    lambda c: c["upstream"].update(cua_lite_revision="main"),
])
def test_config_rejects_unsafe_or_unbounded_inputs(config, mutation):
    mutation(config)
    with pytest.raises(ContractError):
        validate_config(config)


def test_default_config_valid(config):
    validate_config(config)


def test_checkpoint_detects_missing_and_modified_shard(tmp_path):
    for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json"):
        (tmp_path / name).write_text(json.dumps({"model_type": "qwen3_5"}))
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"tensor": "part.safetensors"}}))
    with pytest.raises(ContractError):
        checkpoint_fingerprint(tmp_path)
    (tmp_path / "part.safetensors").write_bytes(b"fixture-weights")
    first = checkpoint_fingerprint(tmp_path)
    (tmp_path / "part.safetensors").write_bytes(b"changed-fixture-weights")
    assert checkpoint_fingerprint(tmp_path)["checkpoint_hash"] != first["checkpoint_hash"]
    assert checkpoint_fingerprint(tmp_path, False)["checkpoint_hash"] is None


def test_task_bytes_and_location_frozen(config, tmp_path):
    config["upstream"]["osworld_path"] = str(tmp_path)
    path = tmp_path / "evaluation_examples/examples/os/task.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"id": "task", "instruction": "fixture"}))
    task = {"task_id": "task", "source": "https://github.com/xlang-ai/OSWorld", "source_revision": config["upstream"]["osworld_revision"],
            "split": "dev", "application": "os", "family_id": "root", "parent_ids": [],
            "task_hash": hash_file(path), "exclusion_reason": None}
    assert load_task(task, config)["id"] == "task"
    task["task_path"] = "../outside.json"
    with pytest.raises(ContractError):
        load_task(task, config)
    task.pop("task_path")
    path.write_text(json.dumps({"id": "task", "instruction": "changed"}))
    with pytest.raises(ContractError):
        load_task(task, config)


class FakeDesktop:
    def __init__(self):
        self.calls = []
        self.reward = 0.0
        self.evaluations = 0
        self.closed = False
    def reset(self, **kwargs):
        return {"screenshot": b"fixture PNG", "instruction": "fixture instruction"}
    def step(self, command, pause):
        self.calls.append(command)
        return self.reset(), 0, command in {"DONE", "FAIL"}, {}
    def _get_obs(self):
        return self.reset()
    def evaluate(self):
        self.evaluations += 1
        return self.reward
    def close(self):
        self.closed = True


def bridge(tmp_path, config, desktop=None, prepare=None):
    bindings = SimpleNamespace(metadata=SimpleNamespace(), observation=lambda **kw: SimpleNamespace(**kw),
        step_result=lambda **kw: SimpleNamespace(**kw), tool_result=lambda **kw: SimpleNamespace(**kw),
        prepare=prepare or (lambda calls, *a, **kw: ([(c, c.get("call_id")) for c in calls], {})),
        rejected_reason=lambda action: action.get("rejected"),
        to_pyautogui=lambda name, args, w, h: f"{name}({args})")
    return OfficialBridge(desktop or FakeDesktop(), {}, config["environment"], tmp_path, bindings, 42)


def test_official_reset_and_zero_score_are_completed_execution(config, tmp_path):
    env = bridge(tmp_path, config)
    observation = asyncio.run(env.reset())
    assert observation.image == b"fixture PNG"
    result = asyncio.run(env.step([{"name": "terminate", "arguments": {"status": "success"}, "call_id": "c"}]))
    assert result.reward == 0.0 and result.terminated
    assert env.desktop.evaluations == 1
    assert env.desktop.calls == ["DONE"]
    asyncio.run(env.close())
    assert env.desktop.closed


def test_evaluate_at_step_cap_and_pair_observations(config, tmp_path):
    config["environment"]["max_steps"] = 1
    env = bridge(tmp_path, config)
    result = asyncio.run(env.step([
        {"name": "click", "arguments": {}, "call_id": "batch"},
        {"name": "type", "arguments": {}, "call_id": "batch"}]))
    assert result.truncated and not result.terminated
    assert len(result.results) == 1 and len(result.results[0].images) == 2
    assert result.results[0].tool_call_id == "batch"
    assert env.desktop.evaluations == 1


def test_malformed_action_is_model_error(config, tmp_path):
    env = bridge(tmp_path, config, prepare=lambda *a, **k: ([], {"call": "invalid"}))
    with pytest.raises(ModelActionError):
        asyncio.run(env.step([{}]))
    assert env.desktop.evaluations == 0
    assert (tmp_path / "actions.jsonl").is_file()


def test_unknown_action_never_executes(config, tmp_path):
    env = bridge(tmp_path, config)
    with pytest.raises(ModelActionError):
        asyncio.run(env.step([{"name": "invented", "arguments": {}, "call_id": "c"}]))
    assert env.desktop.calls == []


def test_reset_failure_is_environment_error(config, tmp_path):
    class Broken(FakeDesktop):
        def reset(self, **kwargs):
            raise RuntimeError("fixture reset failure")
    env = bridge(tmp_path, config, Broken())
    with pytest.raises(EnvironmentError):
        asyncio.run(env.reset())
    assert json.loads((tmp_path / "reset.json").read_text())["status"] == "environment_error"


def test_bad_evaluator_score_is_environment_error(config, tmp_path):
    env = bridge(tmp_path, config)
    env.desktop.reward = float("nan")
    with pytest.raises(EnvironmentError):
        asyncio.run(env.step([{"name": "terminate", "arguments": {"status": "success"}, "call_id": "c"}]))
    assert json.loads((tmp_path / "evaluation.json").read_text())["reward"] is None


def test_sglang_preserves_image_order_and_counts(config, tmp_path):
    from PIL import Image
    client = SGLangClient(config["server"], tmp_path, 7)
    requests = []
    def request(route, payload):
        requests.append(payload)
        return {"text": "fixture response", "meta_info": {"finish_reason": {"type": "stop"}, "prompt_tokens": 11, "completion_tokens": 4}}
    client._request = request
    images = [Image.new("RGB", (3, 2), "red"), Image.new("RGB", (3, 2), "blue")]
    result = asyncio.run(client(prompt="two images", images=images, messages=[]))
    assert result == {"response": "fixture response", "finish_reason": "stop"}
    turn = tmp_path / "requests/0000"
    assert base64.b64decode(requests[0]["image_data"][0]) == (turn / "image-000.png").read_bytes()
    assert requests[0]["sampling_params"]["sampling_seed"] == 7
    assert client.input_tokens == 11 and client.output_tokens == 4
    saved = json.loads((turn / "request.json").read_text())
    assert saved["image_files"] == ["image-000.png", "image-001.png"]
    assert "image_data" not in saved


def test_server_checkpoint_mismatch_rejected(config, tmp_path):
    client = SGLangClient(config["server"], tmp_path, 7)
    client._request = lambda *a: {"model_path": "wrong-model"}
    with pytest.raises(InfrastructureError):
        asyncio.run(client.verify_model("expected-model"))


def test_secret_value_redacted(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "private-fixture-value")
    assert redact("error private-fixture-value") == "error [REDACTED]"


def test_independent_development_task_has_separate_version_and_containment(config, tmp_path):
    root = tmp_path / "development"
    root.mkdir()
    path = root / "independent.json"
    path.write_text(json.dumps({"id": "independent", "instruction": "an independently authored fixture"}))
    digest = hash_file(path)
    config["environment"]["development_task_root"] = str(root)
    row = {"task_id": "independent", "source": "g1://development", "source_revision": digest,
           "split": "dev", "application": "os", "family_id": "independent", "parent_ids": [],
           "task_hash": digest, "exclusion_reason": None, "task_path": "independent.json",
           "lineage_review_evidence": "Authored independently; no official task parent."}
    assert load_task(row, config)["id"] == "independent"
    row["split"] = "final"
    with pytest.raises(ContractError, match="cannot belong to final"):
        load_task(row, config)
    row["split"] = "dev"
    row["task_path"] = "../development/../../escape.json"
    with pytest.raises(ContractError, match="contained"):
        load_task(row, config)
    row["task_path"] = "independent.json"
    row["lineage_review_evidence"] = None
    with pytest.raises(ContractError, match="lineage review"):
        load_task(row, config)
