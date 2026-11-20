"""Fail-closed checks for the pinned official benchmark and local checkpoint."""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from g1.contracts import ContractError, hash_config, hash_file

CUA_LITE_REVISION = "2af69268c0573f4c12aac391cc03125e6d5c7974"
OSWORLD_REVISION = "044bc33901cb893808e3f91ebc9a17ed8e54b44c"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def git_revision(path: str | Path) -> str | None:
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def validate_config(config: dict) -> None:
    hash_config(config)
    for field in ("model", "upstream", "server", "environment", "agent"):
        if not isinstance(config.get(field), dict):
            raise ContractError(f"runtime config requires {field} object")
    if config["environment"].get("provider") != "docker":
        raise ContractError("G0 runtime only uses the local Docker provider; it never provisions paid VMs")
    model = config["model"]
    if model.get("id") != "Qwen/Qwen3.5-4B":
        raise ContractError("G0 adapter identity must be Qwen/Qwen3.5-4B")
    for section, name in ((model, "revision"), (config["upstream"], "cua_lite_revision"),
                          (config["upstream"], "osworld_revision")):
        if not re.fullmatch(r"[0-9a-f]{40}", section.get(name, "")):
            raise ContractError(f"{name} must be an exact 40-character source revision")
    if config["upstream"]["cua_lite_revision"] != CUA_LITE_REVISION:
        raise ContractError("CUA-Lite adapter revision differs from inspected source")
    if config["upstream"]["osworld_revision"] != OSWORLD_REVISION:
        raise ContractError("official OSWorld revision differs from frozen runtime source")
    parsed = urlsplit(config["server"].get("url", ""))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
        raise ContractError("server.url must be an HTTP(S) base URL without query or fragment")
    if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        if not config["server"].get("authorization_ref"):
            raise ContractError("non-loopback inference requires a bounded authorization_ref")
    for section, key in (("environment", "max_steps"), ("server", "max_new_tokens"),
                         ("agent", "history_n"), ("agent", "image_max"), ("agent", "fold_size")):
        value = config[section].get(key)
        if type(value) is not int or value <= 0:
            raise ContractError(f"{section}.{key} must be a positive integer")
    if not re.fullmatch(r"happysixd/osworld-docker@sha256:[0-9a-f]{64}", config["environment"].get("docker_image", "")):
        raise ContractError("environment.docker_image must pin the official Docker image digest")
    if config["agent"]["fold_size"] > config["agent"]["image_max"]:
        raise ContractError("fold_size cannot exceed image_max")
    if type(config["agent"].get("enable_thinking")) is not bool:
        raise ContractError("enable_thinking must be a boolean")
    if not 0 < config["server"].get("request_timeout_seconds", 0) <= 600:
        raise ContractError("request timeout must be in (0, 600] seconds")
    if not 0 <= config["server"].get("temperature", -1) <= 2:
        raise ContractError("temperature must be in [0, 2]")
    if not 0 <= config["environment"].get("post_action_delay", -1) <= 30:
        raise ContractError("post_action_delay must be in [0, 30]")
    for key in ("screen_width", "screen_height"):
        if type(config["environment"].get(key)) is not int or config["environment"][key] <= 0:
            raise ContractError(f"{key} must be a positive integer")


def checkpoint_fingerprint(path: str | Path, verify_weights: bool = True) -> dict:
    """Hash exact local processor and weight bytes; no remote model downloads."""
    root = Path(path).resolve()
    required = ("config.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json")
    files = {}
    for name in required:
        if not (root / name).is_file():
            raise ContractError(f"checkpoint is missing {name}")
        files[name] = hash_file(root / name)
    model_config = json.loads((root / "config.json").read_text())
    if model_config.get("model_type") != "qwen3_5":
        raise ContractError("checkpoint config is not qwen3_5")
    if (root / "adapter_config.json").exists():
        raise ContractError("serving requires a merged/exported model checkpoint, not a bare PEFT adapter")
    for name in ("tokenizer.json", "vocab.json", "merges.txt", "video_preprocessor_config.json",
                 "generation_config.json"):
        if (root / name).is_file():
            files[name] = hash_file(root / name)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        weights = sorted(set(index["weight_map"].values()))
        files[index_path.name] = hash_file(index_path)
    elif (root / "model.safetensors").is_file():
        weights = ["model.safetensors"]
    else:
        raise ContractError("checkpoint has no safetensors weights")
    for name in weights:
        p = (root / name).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            raise ContractError("invalid or missing checkpoint shard")
        if verify_weights:
            files[name] = hash_file(p)
    return {"checkpoint_hash": hash_config(files) if verify_weights else None,
            "file_hashes": files, "weight_files": weights, "weights_verified": verify_weights}


def doctor(config: dict, verify_weights: bool = False) -> dict:
    validate_config(config)
    checks = []
    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
    add("python_3_12", sys.version_info[:2] == (3, 12), platform.python_version())
    add("linux", sys.platform == "linux", sys.platform)
    docker_cli = shutil.which("docker")
    add("docker_cli", docker_cli is not None, "Docker CLI must be installed on the environment host")
    if docker_cli:
        try:
            result = subprocess.run([docker_cli, "info", "--format", "{{.ServerVersion}}"],
                                    capture_output=True, text=True, timeout=10, check=False)
            add("docker_daemon", result.returncode == 0 and bool(result.stdout.strip()), result.stdout.strip() or "Docker daemon unavailable")
        except (OSError, subprocess.TimeoutExpired):
            add("docker_daemon", False, "Docker daemon probe failed or timed out")
    if docker_cli:
        try:
            image_result = subprocess.run([docker_cli, "image", "inspect", "happysixd/osworld-docker"],
                capture_output=True, text=True, timeout=10, check=False)
            images = json.loads(image_result.stdout) if image_result.returncode == 0 else []
            digests = images[0].get("RepoDigests", []) if images else []
            add("docker_image", config["environment"]["docker_image"] in digests,
                "upstream provider's local tag must resolve to the configured digest; no auto-pull")
        except (OSError, ValueError, subprocess.TimeoutExpired):
            add("docker_image", False, "pinned local image unavailable")
    vm_path = config["environment"].get("path_to_vm")
    vm_hash = config["environment"].get("vm_sha256")
    vm_ready = isinstance(vm_path, str) and Path(vm_path).is_file()
    vm_pinned = isinstance(vm_hash, str) and re.fullmatch(r"[0-9a-f]{64}", vm_hash)
    add("vm_disk", vm_ready, "provide the provisioned official Ubuntu.qcow2; automatic download is disabled")
    add("vm_pin", vm_pinned, "record exact VM disk SHA256 before execution")
    if vm_ready and vm_pinned and verify_weights:
        add("vm_integrity", hash_file(vm_path) == vm_hash, "exact VM disk bytes match registered digest")
    for device in ("/dev/kvm", "/dev/net/tun"):
        add(device, os.access(device, os.R_OK | os.W_OK), "read/write access required")
    for name, expected in (("cua_lite", CUA_LITE_REVISION), ("osworld", OSWORLD_REVISION)):
        path = Path(config["upstream"][f"{name}_path"])
        actual = git_revision(path)
        add(f"{name}_revision", actual == expected, actual or "checkout missing")
        if actual == expected:
            dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, check=False)
            add(f"{name}_clean", dirty.returncode == 0 and not dirty.stdout.strip(),
                "tracked upstream files must be unmodified")
    for name in ("PIL", "transformers"):
        add(name, importlib.util.find_spec(name) is not None, "required client dependency")
    if all(git_revision(config["upstream"][f"{name}_path"]) == expected
           for name, expected in (("cua_lite", CUA_LITE_REVISION), ("osworld", OSWORLD_REVISION))):
        probe = ("import sys; sys.path[:0]=" + repr([str(Path(config["upstream"][key]).resolve())
                 for key in ("cua_lite_path", "osworld_path")]) +
                 "; from lite.agents import make; from lite.gym.envs.osworld.main import to_pyautogui; "
                 "from desktop_env.desktop_env import DesktopEnv; from transformers import AutoProcessor; print('native-import-ok')")
        try:
            imported = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                                      text=True, timeout=60, check=False)
            missing = re.search(r"ModuleNotFoundError: No module named ['\"]([^'\"]+)", imported.stderr)
            detail = "native imports passed" if imported.returncode == 0 else (
                "missing native dependency: " + missing.group(1) if missing else "native imports failed; install pinned upstream runtime dependencies")
            add("native_imports", imported.returncode == 0 and "native-import-ok" in imported.stdout, detail)
        except (OSError, subprocess.TimeoutExpired):
            add("native_imports", False, "native import probe failed or timed out")
    else:
        add("native_imports", False, "pinned source checkouts required before import probe")
    checkpoint = None
    try:
        checkpoint = checkpoint_fingerprint(config["model"]["checkpoint_path"], verify_weights)
        expected = config["model"].get("checkpoint_hash")
        if verify_weights and expected and expected != checkpoint["checkpoint_hash"]:
            raise ContractError("checkpoint hash mismatch")
        add("checkpoint", True, "local model files present" + (" and hashed" if verify_weights else "; weights not hashed"))
    except (OSError, ValueError, KeyError) as exc:
        add("checkpoint", False, str(exc))
    return {"schema_version": 1, "status": "PASS" if all(c["ok"] for c in checks) else "BLOCKED",
            "checks": checks, "checkpoint": checkpoint, "config_hash": hash_config(config),
            "real_execution": "NOT_VERIFIED", "gpu_requirement": "SGLang server on separate Linux NVIDIA host; VRAM NOT_MEASURED"}


def load_task(task: dict, config: dict) -> dict:
    from g1.contracts import validate_record
    validate_record("task", task)
    if task["family_id"] is None or task["parent_ids"] is None:
        raise ContractError("unknown lineage cannot execute")
    if task["exclusion_reason"]:
        raise ContractError("quarantined/excluded tasks cannot execute")
    if task["source"] == "g1://development":
        if task["split"] not in {"dev", "train"}:
            raise ContractError("independent development tasks cannot belong to final evaluation")
        if not task.get("lineage_review_evidence"):
            raise ContractError("independent development tasks require explicit lineage review evidence")
        if task["source_revision"] != task["task_hash"]:
            raise ContractError("development task source_revision must be its exact content SHA256")
        configured_root = config["environment"].get("development_task_root")
        if not isinstance(configured_root, str) or not configured_root:
            raise ContractError("development_task_root must be explicitly configured")
        root = Path(configured_root).resolve()
        relative = task.get("task_path")
        if not isinstance(relative, str) or not relative:
            raise ContractError("independent development task requires task_path")
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(root):
            raise ContractError("development task_path must be contained within development_task_root")
    else:
        if task["source"] != "https://github.com/xlang-ai/OSWorld":
            raise ContractError("unsupported task source")
        if task["source_revision"] != config["upstream"]["osworld_revision"]:
            raise ContractError("task revision does not match official evaluator checkout")
        root = Path(config["upstream"]["osworld_path"]).resolve()
        relative = task.get("task_path", f"evaluation_examples/examples/{task['application']}/{task['task_id']}.json")
        path = (root / relative).resolve()
        if not path.is_relative_to(root / "evaluation_examples" / "examples"):
            raise ContractError("task_path must be inside official evaluation_examples/examples")
    if not task["task_hash"] or hash_file(path) != task["task_hash"]:
        raise ContractError("task bytes differ from frozen manifest")
    data = json.loads(path.read_text())
    if data.get("id") != task["task_id"]:
        raise ContractError("task identity mismatch")
    return data
