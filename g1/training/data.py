"""Strict processor boundary for already-rendered CUA-Lite SFT examples."""
from pathlib import Path

from g1.contracts import ContractError, hash_file, read_jsonl


def supervised_labels(prompt_ids, full_ids, max_length):
    """Mask prompt tokens; reject boundary drift and silent truncation."""
    if not prompt_ids or len(full_ids) <= len(prompt_ids):
        raise ContractError("Example has no supervised continuation")
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ContractError("Processor prompt/response token boundary differs; re-export")
    if len(full_ids) > max_length:
        raise ContractError("Example exceeds max_length; re-export with a smaller history, never truncate")
    return [-100] * len(prompt_ids) + list(full_ids[len(prompt_ids):])


def load_examples(path):
    path = Path(path)
    rows = read_jsonl(path)
    if not rows:
        raise ContractError("Training export is empty")
    seen = set()
    for row in rows:
        for key in ("sample_id", "prompt", "response"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ContractError(f"Missing nonempty export field: {key}")
        if row["sample_id"] in seen:
            raise ContractError("Duplicate exported sample_id")
        seen.add(row["sample_id"])
        paths = row.get("image_paths")
        hashes = row.get("image_hashes")
        if not isinstance(paths, list) or not paths:
            raise ContractError("Visual SFT requires ordered image_paths")
        if not isinstance(hashes, list) or len(hashes) != len(paths):
            raise ContractError("Every exported image requires an aligned SHA256")
        resolved = []
        for image_path, digest in zip(paths, hashes):
            image = Path(image_path)
            if not image.is_absolute():
                image = path.parent / image
            if not image.is_file() or hash_file(image) != digest:
                raise ContractError("Exported image missing or hash mismatch")
            resolved.append(str(image.resolve()))
        row["image_paths"] = resolved
    return rows


class ActionCollator:
    """One trajectory step per microbatch; accumulation controls effective batch.

    This avoids incorrect padding/stacking of flattened variable-size visual
    grids. Both passes use the same ordered images and disable special-token
    injection because prompts already contain the upstream chat template.
    """
    def __init__(self, processor, max_length=8192):
        self.processor = processor
        self.max_length = max_length
        self.supervised_tokens = 0
        self.visual_inputs = 0

    def batch_turns(self, rows):
        """Left-pad text and concatenate Qwen's flattened visual inputs in row order."""
        import torch
        from torch.nn.functional import pad

        examples = [self([row]) for row in rows]
        width = max(example["input_ids"].shape[-1] for example in examples)
        pad_values = {"input_ids": self.processor.tokenizer.pad_token_id,
                      "labels": -100, "attention_mask": 0,
                      "token_type_ids": 0, "mm_token_type_ids": 0}
        batch = {}
        for key in examples[0]:
            tensors = [example[key] for example in examples]
            if key in pad_values:
                tensors = [pad(tensor, (width - tensor.shape[-1], 0), value=pad_values[key])
                           for tensor in tensors]
            elif key not in {"pixel_values", "image_grid_thw"}:
                raise ContractError(f"Unsupported batched Qwen processor output: {key}")
            batch[key] = torch.cat(tensors, dim=0)
        return batch

    def __call__(self, examples):
        if len(examples) != 1:
            raise ContractError("G0 supports microbatch_size=1; use gradient accumulation")
        from PIL import Image
        import torch
        row = examples[0]
        images = []
        try:
            for path in row["image_paths"]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            common = dict(images=images, return_tensors="pt", padding=False,
                          truncation=False, add_special_tokens=False)
            prefix = self.processor(text=row["prompt"], **common)
            if row.get("tokenization") == "native_prompt_response_concat_v1":
                # Match CUA-Lite's segmenter: prompt and continuation are
                # separate autoregressive segments. Retokenizing their joined
                # strings can merge boundary whitespace (including the final
                # empty-reasoning turn) and invalidate a correct target.
                response_tokens = row.get("response_tokens")
                if not isinstance(response_tokens, list) or not response_tokens or any(type(token) is not int or token < 0 for token in response_tokens):
                    raise ContractError("Native response tokens are missing or malformed")
                tokenizer = self.processor.tokenizer
                if tokenizer.encode(row["response"], add_special_tokens=False) != response_tokens:
                    raise ContractError("Native response token IDs differ from pinned tokenizer")
                if tokenizer.decode(response_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False) != row["response"]:
                    raise ContractError("Native response tokens do not roundtrip to target text")
                prefix_ids = prefix["input_ids"][0].tolist()
                full_ids = prefix_ids + response_tokens
                labels = supervised_labels(prefix_ids, full_ids, self.max_length)
                batch = dict(prefix)
                batch["input_ids"] = torch.tensor([full_ids], dtype=prefix["input_ids"].dtype)
                for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
                    if key in batch:
                        fill = 1 if key == "attention_mask" else 0
                        tail = torch.full((1, len(response_tokens)), fill, dtype=batch[key].dtype)
                        batch[key] = torch.cat([batch[key], tail], dim=-1)
                batch["labels"] = torch.tensor([labels], dtype=torch.long)
                self.supervised_tokens += len(response_tokens)
                self.visual_inputs += len(images)
                return batch
            if row.get("tokenization") is not None:
                raise ContractError("Unknown exported tokenization boundary")
            batch = self.processor(text=row["prompt"] + row["response"], **common)
            prefix_ids = prefix["input_ids"][0].tolist()
            full_ids = batch["input_ids"][0].tolist()
            labels = supervised_labels(prefix_ids, full_ids, self.max_length)
            # Image grid must be identical across prompt/full renders.
            for key in ("image_grid_thw", "pixel_values"):
                if key not in prefix or key not in batch or not torch.equal(prefix[key], batch[key]):
                    raise ContractError(f"Processor visual alignment failed: {key}")
            batch["labels"] = torch.tensor([labels], dtype=torch.long)
            self.supervised_tokens += sum(x != -100 for x in labels)
            self.visual_inputs += len(images)
            return batch
        finally:
            for image in images:
                image.close()
