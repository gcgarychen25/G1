#!/usr/bin/env python3
"""Stage 4 hardened rollout runner extending run_rollout_hardened.py.

Adds one minimal, opt-in capability without touching pinned-cua or stage0/eval64:
- If env var `G1_EXTRA_TASKS_JSONL` points to an existing JSONL file (or colon-
  separated list of JSONL files) of verified synthetic tasks, registers them into
  `lite.osworld` under split="train" via `_register_jsonl_catalog(...)` before
  `run_infer(...)`. Zero impact on official `eval` or `catalog.lock.json`.
"""
from __future__ import annotations

import os
from pathlib import Path

for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import asyncio
import logging
import time

from lite.gym.envs.lite.osworld.main import LiteOsworldEnv, _register_jsonl_catalog
from lite.gym.envs.lite.osworld.src.utils import dispatch as osworld_dispatch
from lite.gym.envs.lite.osworld.src.utils import setup as osworld_setup
from lite.gym.errors import TrueInfraFailure
from lite.infer.cli import make_infer_parser, run_infer
from lite.utils.logging import setup_logging

setup_logging()
log = logging.getLogger("g1.stage4_rollout")

BOOT_PARALLELISM = int(os.environ.get("G1_BOOT_PARALLELISM", "4"))
CDP_MAX_ATTEMPTS = int(os.environ.get("G1_CDP_MAX_ATTEMPTS", "25"))
CDP_RETRY_SLEEP_S = float(os.environ.get("G1_CDP_RETRY_SLEEP_S", "2.0"))

_BOOT_SEM: asyncio.Semaphore | None = None
_ORIG_RESET = LiteOsworldEnv.reset
_ORIG_DISPATCH_ACTION = osworld_dispatch.dispatch_action


def _get_boot_sem() -> asyncio.Semaphore:
    global _BOOT_SEM
    if _BOOT_SEM is None:
        _BOOT_SEM = asyncio.Semaphore(BOOT_PARALLELISM)
    return _BOOT_SEM


async def _staggered_reset(self, *args, **kwargs):
    sem = _get_boot_sem()
    t0 = time.monotonic()
    async with sem:
        waited = time.monotonic() - t0
        t1 = time.monotonic()
        obs = await _ORIG_RESET(self, *args, **kwargs)
        boot_s = time.monotonic() - t1
        task_id = getattr(getattr(self, "_task", None), "task_id", "unknown")
        log.info(
            "[G1-BOOT] task=%s wait_s=%.1f reset_s=%.1f boot_cap=%d",
            task_id, waited, boot_s, BOOT_PARALLELISM,
        )
        return obs


async def _hardened_dispatch_action(computer, action: dict, cache_dir: str = "/tmp"):
    action_type = action.get("type", "") if isinstance(action, dict) else ""
    parameters = action.get("parameters", {}) if isinstance(action, dict) else {}
    if action_type in ("chrome_open_tabs", "chrome_close_tabs"):
        key = "urls_to_open" if action_type == "chrome_open_tabs" else "urls_to_close"
        urls = (parameters or {}).get(key) or []
        if urls:
            ready = False
            for attempt in range(CDP_MAX_ATTEMPTS):
                r = await computer.interface.run_command(
                    "curl -s -m 2 http://localhost:1337/json"
                )
                if r.stdout.strip().startswith("["):
                    ready = True
                    if attempt > 0:
                        log.info(
                            "[G1-CDP] ready for %s on attempt %d/%d",
                            action_type, attempt + 1, CDP_MAX_ATTEMPTS,
                        )
                    break
                if attempt > 0 and (attempt + 1) % 5 == 0:
                    log.warning(
                        "[G1-CDP] waiting for %s (attempt %d/%d)",
                        action_type, attempt + 1, CDP_MAX_ATTEMPTS,
                    )
                await asyncio.sleep(CDP_RETRY_SLEEP_S)
            if not ready:
                log.error(
                    "[G1-CDP] TIMEOUT for %s after %d attempts — raising retryable TrueInfraFailure",
                    action_type, CDP_MAX_ATTEMPTS,
                )
                raise TrueInfraFailure(
                    f"Chrome CDP not ready for {action_type} after {CDP_MAX_ATTEMPTS} attempts"
                )
    return await _ORIG_DISPATCH_ACTION(computer, action, cache_dir=cache_dir)


async def _hardened_dispatch_actions(computer, actions: list[dict], cache_dir: str = "/tmp") -> None:
    for i, action in enumerate(actions):
        try:
            await _hardened_dispatch_action(computer, action, cache_dir=cache_dir)
        except TrueInfraFailure:
            raise
        except Exception as e:
            log.warning("Action %d (%s) failed: %s", i, action.get("type", "?"), e)


def _register_extra_catalogs() -> None:
    raw = os.environ.get("G1_EXTRA_TASKS_JSONL", "").strip()
    if not raw:
        return
    for item in raw.split(":"):
        p = Path(item.strip())
        if p.is_file():
            log.info("[G1-STAGE4] Registering extra synthetic task catalog: %s", p)
            _register_jsonl_catalog(p, split="train")
        else:
            log.warning("[G1-STAGE4] Skipping missing extra catalog path: %s", p)


LiteOsworldEnv.reset = _staggered_reset
osworld_dispatch.dispatch_action = _hardened_dispatch_action
osworld_dispatch.dispatch_actions = _hardened_dispatch_actions
osworld_setup.dispatch_actions = _hardened_dispatch_actions


if __name__ == "__main__":
    _register_extra_catalogs()
    log.info(
        "[G1-STAGE4] boot_parallelism=%d cdp_max_attempts=%d cdp_sleep=%.1fs extra=%s",
        BOOT_PARALLELISM, CDP_MAX_ATTEMPTS, CDP_RETRY_SLEEP_S,
        os.environ.get("G1_EXTRA_TASKS_JSONL", ""),
    )
    asyncio.run(run_infer(make_infer_parser().parse_args()))
    # Flush stdio and force clean exit so orphaned background executor threads
    # from Docker/httpx pools never hang the process until `timeout 4800` (rc=124).
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
