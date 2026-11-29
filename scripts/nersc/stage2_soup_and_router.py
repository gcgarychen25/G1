#!/usr/bin/env python3
"""Stage 2 Post-Training Diagnostics: LoRA Weight Souping (WiSE-FT) & Step-0 Base Router Val.

Two subcommands:
  1. `soup`: Interpolate `theta_soup(alpha) = (1 - alpha) * theta_ep2 + alpha * theta_spec`
     on CPU for each alpha (e.g., 0.5, 0.75, 1.0) and evaluate ALL candidates on all three
     family-disjoint Stage 2 validation sets (`val_office`, `val_multiapp`, `val_nontarget`)
     by loading `Qwen3.5-4B` ONCE and swapping LoRA weights in-place.
  2. `router`: Benchmark our Zero-Shot Step-0 `Qwen3.5-4B` Base Router (`enable_thinking=False`)
     on `router_val_300` (100 office / 100 multi_apps / 100 general, strictly unseen & disjoint
     from Stage 1 and Stage 2 train splits), outputting accuracy, 3x3 confusion matrix, F1,
     per-domain breakdown, and latency.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1.contracts import write_json
from g1.training.data import ActionCollator, load_examples
from g1.training.trajectory import group_trajectories

ROUTER_PROMPT_TEMPLATE = (
    "You are a desktop task router. Given the user's task instruction and the initial desktop screenshot, "
    "classify the task into EXACTLY ONE category:\n"
    "- office: The task is completed purely inside LibreOffice applications "
    "(LibreOffice Calc spreadsheets, LibreOffice Impress presentations/slides, or LibreOffice Writer documents).\n"
    "- multi_apps: The task requires coordinating across TWO OR MORE distinct applications "
    "(for example, browser + LibreOffice, email + document/spreadsheet, VS Code + browser/terminal, "
    "GIMP + LibreOffice, or transferring/combining data across different desktop apps).\n"
    "- general: The task is completed within a single non-LibreOffice application "
    "(such as Chrome browser only, VS Code only, GIMP only, VLC only, Thunderbird only, or OS/terminal/file manager only).\n\n"
    "Task instruction: {instruction}\n\n"
    "Respond with ONLY ONE label: office, multi_apps, or general."
)


def extract_clean_instruction(raw_text: str) -> str:
    txt = re.sub(r"<\|vision_start\|>.*?<\|vision_end\|>", "", raw_text, flags=re.DOTALL).strip()
    m = re.search(r"Instruction:\s*(.*?)(?:\n\nPrevious actions:|\Z)", txt, flags=re.DOTALL)
    return m.group(1).strip() if m else txt


def parse_router_label(raw_text: str) -> str:
    txt = raw_text.strip().lower()
    # Strip any accidental thinking tags or punctuation
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    first = re.split(r"[\s,.:;!?\n]+", txt)[0] if txt else ""
    if first in {"office", "multi_apps", "general"}:
        return first
    if "multi_apps" in txt or "multi-app" in txt or "multiapp" in txt or "multi app" in txt:
        return "multi_apps"
    if "office" in txt or "libreoffice" in txt:
        return "office"
    return "general"


def build_lora_soup(ep2_dir: Path, spec_dir: Path, out_dir: Path, alpha: float) -> Path:
    """CPU linear interpolation of two identical-schema safe8 LoRA adapters."""
    import torch
    from safetensors.torch import load_file, save_file

    w_base = load_file(str(ep2_dir / "adapter_model.safetensors"), device="cpu")
    w_spec = load_file(str(spec_dir / "adapter_model.safetensors"), device="cpu")
    if w_base.keys() != w_spec.keys():
        raise RuntimeError("Adapter key mismatch between ep2 and specialist!")

    blended = {}
    for k in w_base:
        t0 = w_base[k]
        t1 = w_spec[k]
        if t0.shape != t1.shape:
            raise RuntimeError(f"Shape mismatch on {k}: {t0.shape} vs {t1.shape}")
        merged = ((1.0 - alpha) * t0.float() + alpha * t1.float()).to(dtype=t0.dtype)
        blended[k] = merged.contiguous()

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in spec_dir.iterdir():
        if item.is_file() and item.name != "adapter_model.safetensors":
            shutil.copy2(item, out_dir / item.name)
    save_file(blended, str(out_dir / "adapter_model.safetensors"))
    write_json(out_dir / "g1-soup-meta.json", {
        "base_adapter": str(ep2_dir),
        "specialist_adapter": str(spec_dir),
        "alpha": alpha,
    })
    return out_dir


def cmd_soup(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ep2_dir = Path(args.ep2_adapter)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Parse candidate specs: name=path
    candidates: list[tuple[str, Path]] = [] if args.skip_baseline else [("ep2_baseline", ep2_dir)]
    for item in args.candidates:
        name, path_str = item.split("=", 1)
        spec_path = Path(path_str)
        for alpha in args.alphas:
            tag = f"{name}_a{int(round(alpha * 100)):03d}"
            if math.isclose(alpha, 1.0):
                candidates.append((tag, spec_path))
            else:
                soup_dir = out_root / "soups" / tag
                build_lora_soup(ep2_dir, spec_path, soup_dir, alpha)
                candidates.append((tag, soup_dir))

    data_root = Path(args.data_root)
    val_sets = {
        "val_office": group_trajectories(load_examples(data_root / "val_office/train.jsonl")),
        "val_multiapp": group_trajectories(load_examples(data_root / "val_multiapp/train.jsonl")),
        "val_nontarget": group_trajectories(load_examples(data_root / "val_nontarget/train.jsonl")),
    }

    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    collator = ActionCollator(processor, 32768)
    base = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).to(device)
    model = PeftModel.from_pretrained(base, str(ep2_dir)).to(device)
    model.eval()

    results = []
    for tag, adapter_dir in candidates:
        t0 = time.monotonic()
        weights = load_peft_weights(str(adapter_dir), device="cpu")
        set_peft_model_state_dict(model, weights)
        val_metrics = {}
        with torch.no_grad():
            for vname, trajs in val_sets.items():
                tot_nll = 0.0
                tot_tok = 0
                for traj in trajs:
                    for row in traj["steps"]:
                        batch = collator.batch_turns([row])
                        width = row["supervised_tokens"] + 1
                        labels = batch.pop("labels")[:, -width + 1:].to(device)
                        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
                        logits = model(**batch, logits_to_keep=width, use_cache=False).logits[:, :-1]
                        losses = F.cross_entropy(
                            logits.float().flatten(0, 1),
                            labels.flatten(),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        tot_nll += float(losses.item())
                        tot_tok += int((labels != -100).sum().item())
                        del logits, losses, batch, labels
                mean_nll = tot_nll / tot_tok
                val_metrics[vname] = {
                    "val_token_nll": round(mean_nll, 6),
                    "val_perplexity": round(math.exp(min(mean_nll, 20.0)), 4),
                    "val_tokens": tot_tok,
                }
        row_out = {
            "candidate": tag,
            "adapter_dir": str(adapter_dir),
            "eval_seconds": round(time.monotonic() - t0, 2),
            "val": val_metrics,
        }
        results.append(row_out)
        print(
            f"[Soup] {tag:28s} | office={val_metrics['val_office']['val_token_nll']:.5f} "
            f"| multiapp={val_metrics['val_multiapp']['val_token_nll']:.5f} "
            f"| nontarget={val_metrics['val_nontarget']['val_token_nll']:.5f} ({row_out['eval_seconds']}s)",
            flush=True,
        )

    if args.baseline_json and Path(args.baseline_json).is_file():
        base_ref = json.loads(Path(args.baseline_json).read_text())
    else:
        base_ref = results[0]["val"]
    for r in results:
        r["deltas_vs_ep2"] = {
            k: round(r["val"][k]["val_token_nll"] - base_ref[k]["val_token_nll"], 6)
            for k in val_sets
        }

    report = {"schema_version": 1, "ep2_adapter": str(ep2_dir), "alphas": args.alphas, "results": results}
    out_file = Path(args.output_json) if args.output_json else (out_root / "stage2-soup-results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_file, report)
    print(f"\nSaved soup report to {out_file}", flush=True)
    return 0


def cmd_router(args: argparse.Namespace) -> int:
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    router_dir = Path(args.router_dir)
    rows = [json.loads(line) for line in (router_dir / "router_eval.jsonl").read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]

    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).to(device)
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir).to(device)
    model.eval()

    classes = ("office", "multi_apps", "general")
    confusion: dict[str, Counter] = {c: Counter() for c in classes}
    dom_correct: Counter = Counter()
    dom_total: Counter = Counter()
    latencies_ms: list[float] = []
    errors: list[dict] = []

    with torch.no_grad():
        for idx, row in enumerate(rows, 1):
            img_path = router_dir / row["step0_image_path"]
            clean_instr = extract_clean_instruction(row["user_instruction"])
            prompt_text = ROUTER_PROMPT_TEMPLATE.format(instruction=clean_instr)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(img_path)},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            chat_prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            t0 = time.monotonic()
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                inputs = processor(text=[chat_prompt], images=[rgb], return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[-1]
            gen = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
            lat_ms = (time.monotonic() - t0) * 1000.0
            latencies_ms.append(lat_ms)
            raw_out = processor.tokenizer.decode(gen[0][prompt_len:], skip_special_tokens=True)
            pred = parse_router_label(raw_out)
            true = row["true_route"]
            confusion[true][pred] += 1
            dom_total[row["domain"]] += 1
            if pred == true:
                dom_correct[row["domain"]] += 1
            else:
                errors.append({
                    "trajectory_id": row["trajectory_id"],
                    "domain": row["domain"],
                    "true": true,
                    "pred": pred,
                    "raw_out": raw_out.strip(),
                    "instruction": row["user_instruction"][:220],
                })
            del inputs, gen
            if idx % 50 == 0 or idx == len(rows):
                correct_so_far = sum(confusion[c][c] for c in classes)
                print(f"[Router] {idx}/{len(rows)} acc={correct_so_far/idx:.3f} mean_ms={sum(latencies_ms)/len(latencies_ms):.1f}", flush=True)

    total = len(rows)
    correct = sum(confusion[c][c] for c in classes)
    per_class = {}
    for c in classes:
        tp = confusion[c][c]
        fn = sum(confusion[c].values()) - tp
        fp = sum(confusion[other][c] for other in classes if other != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[c] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    lat_sorted = sorted(latencies_ms)
    report = {
        "schema_version": 1,
        "router_kind": f"adapter_router:{Path(args.adapter_dir).name}" if args.adapter_dir else "zero_shot_qwen35_4b_base_nothink",
        "adapter_dir": args.adapter_dir,
        "count": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "passes_90pct_gate": (correct / total) >= 0.90,
        "confusion_matrix": {t: {p: confusion[t][p] for p in classes} for t in classes},
        "per_class": per_class,
        "per_domain_accuracy": {
            d: {"correct": dom_correct[d], "total": dom_total[d], "acc": round(dom_correct[d] / dom_total[d], 4)}
            for d in sorted(dom_total)
        },
        "latency_ms": {
            "mean": round(sum(latencies_ms) / len(latencies_ms), 1),
            "p50": round(lat_sorted[len(lat_sorted) // 2], 1),
            "p95": round(lat_sorted[int(0.95 * len(lat_sorted))], 1),
        },
        "sample_errors": errors[:30],
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, report)
    print("\n=== ZERO-SHOT STEP-0 BASE ROUTER SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "sample_errors"}, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_soup = sub.add_parser("soup")
    p_soup.add_argument("--model-path", required=True)
    p_soup.add_argument("--ep2-adapter", required=True)
    p_soup.add_argument("--data-root", required=True)
    p_soup.add_argument("--output-dir", required=True)
    p_soup.add_argument("--alphas", nargs="+", type=float, default=[0.5, 0.75, 1.0])
    p_soup.add_argument("--candidates", nargs="+", required=True, help="name=/path/to/adapter entries")
    p_soup.add_argument("--skip-baseline", action="store_true")
    p_soup.add_argument("--baseline-json", default=None)
    p_soup.add_argument("--output-json", default=None)

    p_router = sub.add_parser("router")
    p_router.add_argument("--model-path", required=True)
    p_router.add_argument("--router-dir", required=True)
    p_router.add_argument("--adapter-dir", default=None)
    p_router.add_argument("--output", required=True)
    p_router.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()
    if args.cmd == "soup":
        return cmd_soup(args)
    return cmd_router(args)


if __name__ == "__main__":
    raise SystemExit(main())
