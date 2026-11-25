"""CLI entrypoint for G1 On-Policy Distillation (Gate B serial MVP, Gate C eval/smoke, and full training)."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

from g1.training.opd.runner import run_serial_mvp


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to OPD JSON configuration")
    parser.add_argument("--output-dir", required=True, help="Directory for run artifacts, adapters, and checkpoints")
    parser.add_argument("--mode", choices=("serial-mvp", "wave-sync", "eval"), default="serial-mvp")
    parser.add_argument("--pool-url", action="append", default=None, help="Override pool_urls (repeatable)")
    parser.add_argument("--pool-ca-cert", default=None, help="Override pinned TLS CA cert path")
    parser.add_argument("--sglang-url", default=None, help="Override SGLang base_url")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from")
    parser.add_argument("--max-updates", type=int, default=None, help="Optional cap on optimizer waves this invocation")
    parser.add_argument("--weight-sync-mode", choices=("update_weights_from_disk", "lora_adapter"), default=None)
    parser.add_argument("--route-name", default=None, help="Override single eval route name")
    parser.add_argument("--agent-model-id", default=None, help="Override CUA-Lite agent model_id")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.pool_url:
        cfg["pool_urls"] = args.pool_url
    if args.pool_ca_cert:
        cfg["pool_ca_cert"] = args.pool_ca_cert
    if args.sglang_url:
        cfg.setdefault("server", {})["base_url"] = args.sglang_url
    if args.resume:
        cfg["resume_checkpoint"] = args.resume
    if args.max_updates is not None:
        cfg["max_updates"] = args.max_updates
    if args.weight_sync_mode is not None:
        cfg["weight_sync_mode"] = args.weight_sync_mode
    if args.route_name is not None:
        cfg["routes"] = [{"name": args.route_name, "lora_path": None}]
    if args.agent_model_id is not None:
        cfg.setdefault("agent", {})["model_id"] = args.agent_model_id

    if args.mode == "serial-mvp":
        summary = asyncio.run(run_serial_mvp(cfg, args.output_dir))
    elif args.mode == "wave-sync":
        from g1.training.opd.scheduler import run_wave_sync
        summary = asyncio.run(run_wave_sync(cfg, args.output_dir))
    elif args.mode == "eval":
        from g1.training.opd.scheduler import run_eval_matrix
        summary = asyncio.run(run_eval_matrix(cfg, args.output_dir))
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    print(json.dumps(summary, indent=2))
    return 0 if summary.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
