#!/usr/bin/env python3
"""Build frozen R4 replay (64-turn) and R5 parity (16-turn) fixtures for Qwen4-35B-A3B.

Reads captured Perlmutter live traces (`turns-*.jsonl` + content-addressed `images/*.png`)
across one or more capture directories / arm subdirectories (e.g., `r1_bf16_half_a`,
`r2_bf16_mtp_half_b`) and deterministically produces:

  1. `replay-fixture-64.json`: 64 diverse 1920x1080 turns stratified across short, medium,
     and long prompt token length buckets (Turn 0 through late multi-turn rollouts).
  2. `parity-fixture-16.json`: 16 diverse 1920x1080 turns with non-empty `response_text`
     and `output_token_ids` for exact R5 `prompt_logprobs` comparison.

Also supports `--synthetic-fallback` to synthesize deterministic 1920x1080 PNG screenshots
and realistic Qwen4 multi-turn desktop GUI prompts when live captures are unavailable.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import zlib
from typing import Any


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
ALLOWED_HIGHR_DIMS = frozenset({(1920, 1080), (1920, 1088)})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_png_dimensions(path: Path) -> tuple[int, int] | None:
    """Fast header-only PNG dimension check without loading full pixel buffers."""
    try:
        with path.open("rb") as f:
            header = f.read(24)
        if len(header) < 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
            return None
        width, height = struct.unpack(">II", header[16:24])
        if width <= 0 or height <= 0:
            return None
        return int(width), int(height)
    except OSError:
        return None


def _write_minimal_png(path: Path, width: int, height: int, rgb: tuple[int, int, int]) -> None:
    """Pure-stdlib deterministic PNG writer fallback when Pillow is unavailable."""
    r, g, b = rgb
    row = bytes([0]) + bytes([r, g, b]) * width
    # Highly compressible solid/banded scanlines for fast generation
    raw = bytearray()
    for y in range(height):
        if y == 40:
            bar = bytes([0]) + bytes([235, 238, 242]) * width
            raw.extend(bar)
        elif y == 120:
            raw.extend(row)
        else:
            raw.extend(row if (y < 40 or y >= 120) else bytes([0]) + bytes([235, 238, 242]) * width)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=1)
    png_bytes = PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def make_synthetic_png(path: Path, variant: int, width: int = TARGET_WIDTH, height: int = TARGET_HEIGHT) -> Path:
    """Generate a deterministic 1920x1080 desktop-like PNG screenshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bg = (24 + (variant * 13) % 40, 34 + (variant * 17) % 45, 52 + (variant * 19) % 55)
    try:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (width, height), color=bg)
        draw = ImageDraw.Draw(img)
        # Top Ubuntu panel
        draw.rectangle([0, 0, width - 1, 32], fill=(32, 34, 38))
        # Left dock
        draw.rectangle([0, 32, 64, height - 1], fill=(42, 46, 54))
        # Application window shifted slightly by variant
        wx = 90 + (variant * 23) % 120
        wy = 60 + (variant * 19) % 80
        draw.rectangle([wx, wy, width - 120, height - 80], fill=(246, 247, 249), outline=(120, 128, 140), width=2)
        draw.rectangle([wx, wy, width - 120, wy + 40], fill=(64, 96, 152))
        # Toolbar & grid cells
        for row_idx in range(8):
            y0 = wy + 80 + row_idx * 85
            draw.line([(wx + 24, y0), (width - 150, y0)], fill=(210, 214, 222), width=1)
        for col_idx in range(6):
            x0 = wx + 24 + col_idx * 240
            draw.rectangle([x0, wy + 52, x0 + 180, wy + 74], fill=(224, 229, 238))
        img.save(path, format="PNG")
    except ImportError:
        _write_minimal_png(path, width, height, bg)
    return path


def _discover_turn_files(capture_dirs: list[Path], arms: list[str] | None = None) -> list[tuple[str, Path]]:
    """Find all `turns-*.jsonl` files deterministically across capture dirs / arm subdirs."""
    found: list[tuple[str, Path]] = []
    arm_filter = set(arms) if arms else None
    seen_paths: set[Path] = set()

    for root in capture_dirs:
        if not root.exists():
            continue
        if root.is_file() and root.name.endswith(".jsonl"):
            resolved = root.resolve()
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                found.append((root.parent.name, resolved))
            continue

        for p in sorted(root.rglob("turns-*.jsonl")):
            if not p.is_file():
                continue
            resolved = p.resolve()
            if resolved in seen_paths:
                continue
            rel = p.relative_to(root)
            arm_name = rel.parts[0] if len(rel.parts) > 1 else root.name
            if arm_filter is not None and arm_name not in arm_filter:
                continue
            seen_paths.add(resolved)
            found.append((arm_name, resolved))

    found.sort(key=lambda item: (item[0], str(item[1])))
    return found


def _resolve_image_paths(
    record: dict[str, Any],
    jsonl_path: Path,
    capture_roots: list[Path],
) -> tuple[list[Path], list[str], bool]:
    """Resolve every referenced PNG for a turn and verify it exists on disk.

    Returns `(resolved_paths, image_sha256s, all_present)`.
    """
    raw_paths = record.get("image_paths")
    raw_shas = record.get("image_sha256s") or []
    if isinstance(raw_shas, str):
        raw_shas = [raw_shas]
    if isinstance(raw_paths, str):
        raw_paths = [raw_paths]

    candidate_image_dirs: list[Path] = [
        jsonl_path.parent / "images",
        jsonl_path.parent.parent / "images",
    ]
    for root in capture_roots:
        if root.is_dir():
            candidate_image_dirs.append(root / "images")

    resolved: list[Path] = []
    shas: list[str] = []

    if raw_paths:
        for idx, p_str in enumerate(raw_paths):
            p = Path(str(p_str))
            if not p.is_absolute():
                for base in (jsonl_path.parent, *capture_roots):
                    cand = base / p
                    if cand.is_file():
                        p = cand
                        break
            if not p.is_file():
                return [], [], False
            resolved.append(p.resolve())
            if idx < len(raw_shas) and raw_shas[idx]:
                shas.append(str(raw_shas[idx]))
            else:
                shas.append(p.stem)
        return resolved, shas, True

    if raw_shas:
        for sha in raw_shas:
            sha_s = str(sha).strip()
            if not sha_s:
                return [], [], False
            hit: Path | None = None
            for img_dir in candidate_image_dirs:
                cand = img_dir / f"{sha_s}.png"
                if cand.is_file():
                    hit = cand.resolve()
                    break
            if hit is None:
                return [], [], False
            resolved.append(hit)
            shas.append(sha_s)
        return resolved, shas, True

    return [], [], True


def _infer_prompt_tokens(record: dict[str, Any], prompt_text: str) -> int:
    ptids = record.get("prompt_token_ids")
    if isinstance(ptids, list) and ptids:
        return len(ptids)
    if record.get("prompt_tokens") is not None:
        try:
            val = int(record["prompt_tokens"])
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    return max(1, len(prompt_text) // 4)


def _infer_completion_tokens(record: dict[str, Any], response_text: str) -> int:
    otids = record.get("output_token_ids")
    if isinstance(otids, list) and otids:
        return len(otids)
    if record.get("completion_tokens") is not None:
        try:
            val = int(record["completion_tokens"])
            if val >= 0:
                return val
        except (TypeError, ValueError):
            pass
    return len(response_text) // 4 if response_text else 0


def load_captured_turns(
    capture_dirs: list[Path],
    arms: list[str] | None = None,
    require_images: bool = True,
    require_1920x1080: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load, verify, and deduplicate captured turns from `turns-*.jsonl` files."""
    files = _discover_turn_files(capture_dirs, arms=arms)
    stats: Counter[str] = Counter()
    dedup: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}

    for arm_name, jsonl_path in files:
        stats["jsonl_files_scanned"] += 1
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                stats["raw_records"] += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    stats["dropped_invalid_json"] += 1
                    continue

                prompt_text = rec.get("prompt_text")
                if not isinstance(prompt_text, str) or not prompt_text.strip():
                    stats["dropped_missing_prompt"] += 1
                    continue

                img_paths, img_shas, all_present = _resolve_image_paths(rec, jsonl_path, capture_dirs)
                if not all_present:
                    stats["dropped_missing_png"] += 1
                    continue
                if require_images and not img_paths:
                    stats["dropped_no_images"] += 1
                    continue

                dims: list[list[int]] = []
                bad_png = False
                wrong_res = False
                for p in img_paths:
                    wh = read_png_dimensions(p)
                    if wh is None:
                        bad_png = True
                        break
                    if require_1920x1080 and wh not in ALLOWED_HIGHR_DIMS:
                        wrong_res = True
                    dims.append([wh[0], wh[1]])
                if bad_png:
                    stats["dropped_corrupt_png"] += 1
                    continue
                if require_1920x1080 and wrong_res:
                    stats["dropped_non_1920x1080"] += 1
                    continue

                prompt_sha = str(rec.get("prompt_sha256") or sha256_text(prompt_text))
                key = (prompt_sha, tuple(img_shas))
                response_text = str(rec.get("response_text") or "")
                raw_out_ids = rec.get("output_token_ids")
                output_token_ids = (
                    [int(x) for x in raw_out_ids]
                    if isinstance(raw_out_ids, list) and all(isinstance(x, int) for x in raw_out_ids)
                    else []
                )
                raw_out_lps = rec.get("output_logprobs")
                output_logprobs = (
                    [float(x) for x in raw_out_lps]
                    if isinstance(raw_out_lps, list) and len(raw_out_lps) == len(output_token_ids)
                    else []
                )

                entry: dict[str, Any] = {
                    "arm": str(rec.get("arm") or arm_name),
                    "served_name": str(rec.get("served_name") or arm_name),
                    "request_id": str(rec.get("request_id") or f"{arm_name}-L{line_no}"),
                    "source_file": str(jsonl_path),
                    "source_line": line_no,
                    "prompt_sha256": prompt_sha,
                    "prompt_text": prompt_text,
                    "image_paths": [str(p) for p in img_paths],
                    "image_sha256s": img_shas,
                    "image_dimensions": dims,
                    "prompt_tokens": _infer_prompt_tokens(rec, prompt_text),
                    "completion_tokens": _infer_completion_tokens(rec, response_text),
                    "response_text": response_text,
                    "output_token_ids": output_token_ids,
                    "output_logprobs": output_logprobs,
                    "finish_reason": str(rec.get("finish_reason") or "stop"),
                }
                if isinstance(rec.get("messages"), list):
                    entry["messages"] = rec["messages"]

                if key in dedup:
                    stats["dropped_duplicate"] += 1
                    # Prefer the copy that carries output_token_ids / response_text if previous lacked them
                    prev = dedup[key]
                    if (not prev["output_token_ids"] and entry["output_token_ids"]) or (
                        not prev["response_text"].strip() and entry["response_text"].strip()
                    ):
                        dedup[key] = entry
                    continue

                dedup[key] = entry

    candidates = sorted(
        dedup.values(),
        key=lambda r: (r["prompt_tokens"], r["prompt_sha256"], r["arm"], r["request_id"]),
    )
    stats["valid_unique_turns"] = len(candidates)
    return candidates, dict(stats)


def _even_select_indices(n: int, k: int) -> list[int]:
    """Deterministically pick `k` evenly spaced indices from `range(n)`."""
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n // 2]
    # Exact evenly spaced quantiles spanning 0 .. n-1
    chosen: list[int] = []
    used: set[int] = set()
    for i in range(k):
        idx = round(i * (n - 1) / (k - 1))
        while idx in used and idx + 1 < n:
            idx += 1
        while idx in used and idx - 1 >= 0:
            idx -= 1
        used.add(idx)
        chosen.append(idx)
    return sorted(chosen)


def _select_from_bucket(bucket_items: list[dict[str, Any]], quota: int) -> list[dict[str, Any]]:
    """Select `quota` turns spanning prompt lengths while balancing multiple arms."""
    n = len(bucket_items)
    if quota <= 0 or n == 0:
        return []
    if quota >= n:
        return list(bucket_items)

    # Group by arm preserving prompt-length order within each arm
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in bucket_items:
        by_arm[item["arm"]].append(item)

    arms = sorted(by_arm.keys())
    if len(arms) == 1:
        return [bucket_items[i] for i in _even_select_indices(n, quota)]

    # Allocate proportional quotas across arms (at least 1 if possible) and evenly space inside each arm
    arm_quotas: dict[str, int] = {}
    remaining = quota
    for arm in arms:
        share = int(quota * len(by_arm[arm]) / n)
        share = min(share, len(by_arm[arm]))
        arm_quotas[arm] = share
        remaining -= share

    # Distribute remaining quota to arms with spare capacity, preferring arms with smallest current share
    while remaining > 0:
        progressed = False
        for arm in sorted(arms, key=lambda a: (arm_quotas[a], -len(by_arm[a]), a)):
            if arm_quotas[arm] < len(by_arm[arm]):
                arm_quotas[arm] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break

    selected: list[dict[str, Any]] = []
    for arm in arms:
        items = by_arm[arm]
        idxs = _even_select_indices(len(items), arm_quotas[arm])
        selected.extend(items[i] for i in idxs)

    selected.sort(key=lambda r: (r["prompt_tokens"], r["prompt_sha256"], r["arm"], r["request_id"]))
    return selected


def stratify_turns(
    candidates: list[dict[str, Any]],
    target_count: int,
    id_prefix: str = "turn",
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    """Deterministically stratify sorted candidates across short/medium/long prompt-token buckets."""
    ordered = sorted(
        candidates,
        key=lambda r: (r["prompt_tokens"], r["prompt_sha256"], r["arm"], r["request_id"]),
    )
    n = len(ordered)
    if n == 0 or target_count <= 0:
        return [], {"short_max": 0, "medium_max": 0, "long_max": 0}, {"short": 0, "medium": 0, "long": 0}

    # Partition into 3 equal-sized tertile strata spanning Turn 0 (short) -> late turns (long)
    cut1 = max(1, n // 3)
    cut2 = max(cut1, (2 * n) // 3)
    strata: dict[str, list[dict[str, Any]]] = {
        "short": ordered[:cut1],
        "medium": ordered[cut1:cut2],
        "long": ordered[cut2:],
    }
    boundaries = {
        "short_max": strata["short"][-1]["prompt_tokens"] if strata["short"] else 0,
        "medium_max": strata["medium"][-1]["prompt_tokens"] if strata["medium"] else (
            strata["short"][-1]["prompt_tokens"] if strata["short"] else 0
        ),
        "long_max": ordered[-1]["prompt_tokens"],
    }

    actual_target = min(target_count, n)
    base_q = actual_target // 3
    rem = actual_target % 3
    # Order remainder across short, medium, long deterministically
    desired = {
        "short": base_q + (1 if rem >= 1 else 0),
        "medium": base_q + (1 if rem >= 2 else 0),
        "long": base_q,
    }
    quotas = {b: min(desired[b], len(strata[b])) for b in ("short", "medium", "long")}
    deficit = actual_target - sum(quotas.values())
    while deficit > 0:
        progressed = False
        for b in ("short", "medium", "long"):
            if quotas[b] < len(strata[b]):
                quotas[b] += 1
                deficit -= 1
                progressed = True
                if deficit == 0:
                    break
        if not progressed:
            break

    selected: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}
    for b in ("short", "medium", "long"):
        picks = _select_from_bucket(strata[b], quotas[b])
        bucket_counts[b] = len(picks)
        for item in picks:
            copy_item = dict(item)
            copy_item["bucket"] = b
            selected.append(copy_item)

    # Interleave short/medium/long deterministically so small concurrency slices (e.g. B=1, B=8)
    # see a representative mix of short, medium, and long prompts!
    by_bucket: dict[str, list[dict[str, Any]]] = {
        b: [x for x in selected if x["bucket"] == b] for b in ("short", "medium", "long")
    }
    interleaved: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_bucket.values()), default=0)
    for idx in range(max_len):
        for b in ("short", "medium", "long"):
            if idx < len(by_bucket[b]):
                interleaved.append(by_bucket[b][idx])

    for i, item in enumerate(interleaved):
        item["id"] = f"{id_prefix}-{i:03d}"

    return interleaved, boundaries, bucket_counts


def generate_synthetic_turns(
    output_dir: Path,
    count: int = 64,
    num_images: int = 8,
) -> list[dict[str, Any]]:
    """Synthesize deterministic 1920x1080 PNGs and realistic multi-turn Qwen4 desktop prompts."""
    img_dir = output_dir / "synthetic_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_paths: list[Path] = []
    img_shas: list[str] = []
    for idx in range(num_images):
        p = img_dir / f"synth_1920x1080_{idx:02d}.png"
        if not p.is_file() or read_png_dimensions(p) != (TARGET_WIDTH, TARGET_HEIGHT):
            make_synthetic_png(p, variant=idx)
        img_paths.append(p.resolve())
        img_shas.append(sha256_bytes(p.read_bytes()))

    apps = ["LibreOffice Calc", "VS Code", "Chromium", "GIMP", "Thunderbird", "Files", "Terminal", "LibreOffice Writer"]
    system_prompt = (
        "You are a desktop GUI agent operating an Ubuntu 1920x1080 display. "
        "Reason concisely inside <think>...</think> and emit exactly one XML tool call inside "
        "<tool_call><function=computer_use><parameter=action>...</parameter>"
        "<parameter=coordinate>[x, y]</parameter></function></tool_call>."
    )

    turns: list[dict[str, Any]] = []
    for i in range(count):
        app = apps[i % len(apps)]
        # Span Turn 0 (short) -> Turn 15 (long) cleanly across 64 synthetic turns
        turn_depth = i % 16  # 0..15
        arm = "synthetic_r1_bf16" if i % 2 == 0 else "synthetic_r2_bf16_mtp"
        img_idx = i % num_images

        parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>\n"]
        # Add prior text-only history turns to simulate realistic multi-turn context growth
        # (matching highr.i1 where only the latest observation carries the 1920x1080 screenshot)
        for h in range(turn_depth):
            hx = 180 + ((i * 37 + h * 71) % 1500)
            hy = 120 + ((i * 53 + h * 43) % 820)
            parts.append(
                f"<|im_start|>user\nStep {h}: Inspect the {app} window state, verify toolbar item #{h + 1}, "
                f"and continue completing task #{i:02d} (sub-goal {h + 1}/{turn_depth + 1}). "
                f"Context trace: panel_state=ready focus={app.lower().replace(' ', '_')} "
                f"history_checksum={(i * 997 + h * 31) % 10000:04d}. "
                + ("Detail log: cell/widget verification passed without modal dialog interruption. " * 4)
                + "<|im_end|>\n"
            )
            parts.append(
                f"<|im_start|>assistant\n<think>\nOn step {h} in {app}, the target control is visible around "
                f"[{hx}, {hy}]. Clicking it advances sub-goal {h + 1}.\n</think>\n"
                f"<tool_call><function=computer_use><parameter=action>left_click</parameter>"
                f"<parameter=coordinate>[{hx}, {hy}]</parameter></function></tool_call><|im_end|>\n"
            )

        tx = 220 + ((i * 61) % 1400)
        ty = 160 + ((i * 47) % 760)
        parts.append(
            f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            f"Current step {turn_depth} on Ubuntu desktop ({app}). "
            f"Task #{i:02d}: Locate the primary action control and click it cleanly.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        prompt_text = "".join(parts)

        response_text = (
            f"<think>\nLooking at the 1920x1080 {app} screenshot on turn {turn_depth}, "
            f"the target button is located at [{tx}, {ty}]. I will left-click it now.\n</think>\n"
            f"<tool_call><function=computer_use><parameter=action>left_click</parameter>"
            f"<parameter=coordinate>[{tx}, {ty}]</parameter></function></tool_call>"
        )
        # Approximate realistic vision (~1536 tokens for 1920x1080) + text tokens
        prompt_tokens = 1536 + max(64, len(prompt_text) // 4)
        # Deterministic synthetic token IDs (realistic positive vocab IDs)
        n_out = max(24, len(response_text) // 4)
        output_token_ids = [1000 + ((i * 131 + t * 17) % 120000) for t in range(n_out)]

        turns.append({
            "arm": arm,
            "served_name": arm,
            "request_id": f"synth-{i:03d}",
            "source_file": "synthetic",
            "source_line": i + 1,
            "prompt_sha256": sha256_text(prompt_text),
            "prompt_text": prompt_text,
            "image_paths": [str(img_paths[img_idx])],
            "image_sha256s": [img_shas[img_idx]],
            "image_dimensions": [[TARGET_WIDTH, TARGET_HEIGHT]],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(output_token_ids),
            "response_text": response_text,
            "output_token_ids": output_token_ids,
            "output_logprobs": [],
            "finish_reason": "stop",
        })

    return turns


def build_fixtures(
    capture_dirs: list[Path],
    output_dir: Path,
    arms: list[str] | None = None,
    replay_count: int = 64,
    parity_count: int = 16,
    min_parity_output_tokens: int = 1,
    require_1920x1080: bool = True,
    synthetic_fallback: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build replay and parity fixture dicts and write them to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates, scan_stats = load_captured_turns(
        capture_dirs=capture_dirs,
        arms=arms,
        require_images=True,
        require_1920x1080=require_1920x1080,
    )

    source_kind = "captured"
    if not candidates:
        if not synthetic_fallback:
            raise RuntimeError(
                f"No valid captured turns found under {[str(p) for p in capture_dirs]} "
                f"(scan_stats={scan_stats}). Pass --synthetic-fallback to synthesize fixtures."
            )
        source_kind = "synthetic"
        candidates = generate_synthetic_turns(output_dir=output_dir, count=max(replay_count, parity_count, 64))
        scan_stats["synthetic_generated"] = len(candidates)

    replay_turns, replay_bounds, replay_buckets = stratify_turns(
        candidates, target_count=replay_count, id_prefix="replay"
    )

    # Parity candidates MUST have non-empty response_text AND non-empty output_token_ids
    parity_pool = [
        c for c in candidates
        if c.get("response_text", "").strip()
        and isinstance(c.get("output_token_ids"), list)
        and len(c["output_token_ids"]) >= min_parity_output_tokens
    ]
    if not parity_pool and synthetic_fallback and source_kind == "captured":
        synth = generate_synthetic_turns(output_dir=output_dir, count=max(parity_count, 16))
        parity_pool = synth
        scan_stats["parity_synthetic_fallback"] = len(synth)

    parity_turns, parity_bounds, parity_buckets = stratify_turns(
        parity_pool, target_count=parity_count, id_prefix="parity"
    )

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _strip_internal_fields(items: list[dict[str, Any]], include_parity_fields: bool) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for item in items:
            rec: dict[str, Any] = {
                "id": item["id"],
                "bucket": item["bucket"],
                "arm": item["arm"],
                "request_id": item["request_id"],
                "prompt_sha256": item["prompt_sha256"],
                "prompt_text": item["prompt_text"],
                "image_paths": item["image_paths"],
                "image_sha256s": item["image_sha256s"],
                "image_dimensions": item["image_dimensions"],
                "prompt_tokens": item["prompt_tokens"],
                "completion_tokens": item["completion_tokens"],
                "response_text": item["response_text"],
                "finish_reason": item["finish_reason"],
            }
            if "messages" in item:
                rec["messages"] = item["messages"]
            if include_parity_fields or item.get("output_token_ids"):
                rec["output_token_ids"] = item.get("output_token_ids", [])
            if include_parity_fields and item.get("output_logprobs"):
                rec["output_logprobs"] = item["output_logprobs"]
            cleaned.append(rec)
        return cleaned

    replay_clean = _strip_internal_fields(replay_turns, include_parity_fields=False)
    parity_clean = _strip_internal_fields(parity_turns, include_parity_fields=True)

    replay_fixture: dict[str, Any] = {
        "schema_version": "qwen4_replay_fixture_v1",
        "created_at_utc": now_utc,
        "source": source_kind,
        "capture_dirs": [str(p) for p in capture_dirs],
        "arms_filter": arms or [],
        "requested_count": replay_count,
        "count": len(replay_clean),
        "bucket_boundaries": replay_bounds,
        "bucket_counts": replay_buckets,
        "arm_counts": dict(Counter(t["arm"] for t in replay_clean)),
        "scan_stats": scan_stats,
        "turns": replay_clean,
    }

    parity_fixture: dict[str, Any] = {
        "schema_version": "qwen4_parity_fixture_v1",
        "created_at_utc": now_utc,
        "source": source_kind if parity_pool and not scan_stats.get("parity_synthetic_fallback") else "synthetic",
        "capture_dirs": [str(p) for p in capture_dirs],
        "arms_filter": arms or [],
        "requested_count": parity_count,
        "count": len(parity_clean),
        "bucket_boundaries": parity_bounds,
        "bucket_counts": parity_buckets,
        "arm_counts": dict(Counter(t["arm"] for t in parity_clean)),
        "scan_stats": scan_stats,
        "turns": parity_clean,
    }

    replay_path = output_dir / f"replay-fixture-{replay_count}.json"
    parity_path = output_dir / f"parity-fixture-{parity_count}.json"
    replay_path.write_text(json.dumps(replay_fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    parity_path.write_text(json.dumps(parity_fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return replay_fixture, parity_fixture


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture-dir",
        action="append",
        dest="capture_dirs",
        default=[],
        help="Capture directory containing turns-*.jsonl and images/*.png (repeatable; supports arm subdirs).",
    )
    parser.add_argument(
        "--arms",
        nargs="*",
        default=None,
        help="Optional list of arm subdirectory names to include (e.g., r1_bf16_half_a r2_bf16_mtp_half_b).",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to write replay and parity JSON fixtures.")
    parser.add_argument("--replay-count", type=int, default=64)
    parser.add_argument("--parity-count", type=int, default=16)
    parser.add_argument("--min-parity-output-tokens", type=int, default=1)
    parser.add_argument(
        "--allow-any-resolution",
        action="store_true",
        help="Allow PNG resolutions other than 1920x1080.",
    )
    parser.add_argument(
        "--synthetic-fallback",
        action="store_true",
        help="Generate deterministic 1920x1080 synthetic PNGs + Qwen4 turns if no valid captured turns are found.",
    )
    args = parser.parse_args()

    capture_dirs = [Path(p) for p in args.capture_dirs]
    replay, parity = build_fixtures(
        capture_dirs=capture_dirs,
        output_dir=Path(args.output_dir),
        arms=args.arms,
        replay_count=args.replay_count,
        parity_count=args.parity_count,
        min_parity_output_tokens=args.min_parity_output_tokens,
        require_1920x1080=not args.allow_any_resolution,
        synthetic_fallback=args.synthetic_fallback,
    )
    summary = {
        "replay_path": str(Path(args.output_dir) / f"replay-fixture-{args.replay_count}.json"),
        "replay_count": replay["count"],
        "replay_buckets": replay["bucket_counts"],
        "replay_bounds": replay["bucket_boundaries"],
        "parity_path": str(Path(args.output_dir) / f"parity-fixture-{args.parity_count}.json"),
        "parity_count": parity["count"],
        "parity_buckets": parity["bucket_counts"],
        "source": replay["source"],
        "scan_stats": replay["scan_stats"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
