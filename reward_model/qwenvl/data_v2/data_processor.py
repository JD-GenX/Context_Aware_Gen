import hashlib
import json
import random
import re
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import Dataset


def read_samples(annotations, data_root=None):
    for path in map(Path, annotations):
        with path.open(encoding="utf-8") as stream:
            if path.suffix == ".jsonl":
                rows = (json.loads(line) for line in stream if line.strip())
            else:
                rows = json.load(stream)
            for row in rows:
                yield row, Path(data_root) if data_root else path.parent


def configure_processor(processor):
    processor.tokenizer.padding_side = "right"
    image = processor.image_processor
    image.min_pixels, image.max_pixels = 784, 50176
    image.size.update(shortest_edge=image.min_pixels, longest_edge=image.max_pixels)


def sample_key(row):
    value = row.get("id")
    return str(row["sku_id"] if value is None or value == "" else value)


def cache_path_for_id(cache_dir, sample_id):
    key = re.sub(r"[/\\\x00]", "_", str(sample_id))
    digest = hashlib.sha1(key.encode()).hexdigest()
    return Path(cache_dir) / digest[:2] / digest[2:4] / f"{key}.safetensors"


def build_stage1_context_source_indices(
    *, text_values, top_k, random_sample=False, random_pool_size=0,
    random_seed=0, random_per_epoch=True, epoch=0, sample_id="",
):
    if not random_sample:
        return list(range(top_k))
    pool = text_values[:random_pool_size] if random_pool_size > 0 else text_values
    valid = [i for i, text in enumerate(pool) if text is not None and str(text).strip()]
    if len(valid) <= top_k:
        return valid or list(range(top_k))
    seed = f"{random_seed}:{epoch if random_per_epoch else 0}:{sample_id}"
    return random.Random(seed).sample(valid, top_k)


def load_cache(cache_dir, row, top_k, *, exact_id=False):
    sample_id = str(row["id"])
    candidates = [sample_id]
    if not exact_id:
        base = sample_id.split("_ctx_", 1)[0]
        candidates.append(base)
        candidates.extend(f"{base}_{split}_{i}" for i in (1, 2) for split in (4, 3, 2))
    for key in candidates:
        path = cache_path_for_id(cache_dir, key)
        if path.is_file():
            break
    else:
        raise FileNotFoundError(cache_path_for_id(cache_dir, sample_id))
    data = load_file(str(path))
    indices = build_stage1_context_source_indices(
        text_values=row.get("parse_des") or [], top_k=top_k, random_sample=True,
        random_pool_size=128, random_seed=42, sample_id=sample_id,
    )
    result = {"target_text_embed": data["target_text_embed"]}
    for name in ("context_text_embeds", "context_image_embeds", "context_probs",
                 "context_sku_mask", "context_image_sku_mask"):
        source = data[name]
        selected = source.new_zeros((top_k, *source.shape[1:]))
        slots = [i for i, idx in enumerate(indices) if idx < source.shape[0]]
        selected[slots] = source[[indices[i] for i in slots]]
        result[name] = selected.float() if selected.ndim == 1 else selected
    return result


def context_prompt(text, prefix):
    text = re.sub(r"\n\n共现商品(?:偏好)?(?:信息|描述)：.*?(?=\n\n任务：)", "", text, flags=re.S)
    text = re.sub(
        r"候选商品图像(?:(?:和|、|以及)共现商品描述|和共现商品(?:偏好)?信息)",
        "候选商品图像和上下文信息", text,
    )
    return f"{prefix}\n{text}"


def build_messages(row, prefix):
    messages = []
    for turn in row["conversations"]:
        text = turn["value"]
        if turn["from"] == "human":
            if prefix:
                text = context_prompt(text, prefix)
                prefix = None
            content = [
                {"type": "image"} if part == "<image>" else {"type": "text", "text": part.strip()}
                for part in re.split(r"(<image>)", text) if part.strip()
            ]
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
    return messages


def assistant_labels(ids):
    labels = torch.full_like(ids, -100)
    tokens = ids.tolist()
    pos = 0
    while pos < len(tokens) - 2:
        if tokens[pos:pos + 3] == [151644, 77091, 198]:
            start = pos + 3
            pos = tokens.index(151645, start)
            labels[start:pos + 2] = ids[start:pos + 2]
        pos += 1
    return labels


def image_positions(ids, grid, merge_size):
    tokens = ids.tolist()
    chunks = []
    start = offset = 0
    for frames, height, width in grid.tolist() if grid is not None else []:
        height, width = height // merge_size, width // merge_size
        end = tokens.index(151655, start)
        chunks.append(torch.arange(end - start).expand(3, -1) + offset)
        offset += end - start
        axes = torch.meshgrid(torch.arange(frames), torch.arange(height), torch.arange(width), indexing="ij")
        chunks.append(torch.stack(axes).flatten(1) + offset)
        offset += max(frames, height, width)
        start = end + frames * height * width
    chunks.append(torch.arange(len(tokens) - start).expand(3, -1) + offset)
    return torch.cat(chunks, dim=1)


class RankingDataset(Dataset):
    def __init__(self, processor, annotations, data_root, cache_dir, context_token, top_k):
        self.processor = processor
        self.rows = list(read_samples(annotations, data_root))
        self.cache_dir = cache_dir
        self.prefix = " ".join([context_token] * 4)
        self.top_k = top_k

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, root = self.rows[index]
        conditioned = self.cache_dir is not None and row.get("id") is not None
        messages = build_messages(row, self.prefix if conditioned else None)
        prompt = self.processor.apply_chat_template(messages, tokenize=False)
        paths = row.get("image") or []
        images = []
        for path in [paths] if isinstance(paths, str) else paths:
            with Image.open(root / path) as image:
                images.append(image.convert("RGB"))
        features = self.processor(text=[prompt], images=images or None, return_tensors="pt")
        ids = features["input_ids"][0]
        result = {"input_ids": ids, "labels": assistant_labels(ids)}
        for key in ("image_grid_thw", "pixel_values"):
            if key in features:
                result[key] = features[key]
        if conditioned:
            result["context"] = load_cache(self.cache_dir, row, self.top_k)
        return result


class Collator:
    def __init__(self, processor, packed):
        self.pad_id = processor.tokenizer.pad_token_id
        self.merge_size = processor.image_processor.merge_size
        self.packed = packed

    def __call__(self, rows):
        ids = [row["input_ids"] for row in rows]
        labels = [row["labels"] for row in rows]
        if self.packed:
            positions = [
                image_positions(row["input_ids"], row.get("image_grid_thw"), self.merge_size)
                for row in rows
            ]
            lengths = torch.tensor([0] + [len(item) for item in ids], dtype=torch.int32)
            batch = {
                "input_ids": torch.cat(ids).unsqueeze(0),
                "labels": torch.cat(labels).unsqueeze(0),
                "position_ids": torch.cat(positions, dim=1).unsqueeze(1),
                "attention_mask": lengths.cumsum(0, dtype=torch.int32),
            }
        else:
            pad = torch.nn.utils.rnn.pad_sequence
            tokens = pad(ids, batch_first=True, padding_value=self.pad_id)
            batch = {
                "input_ids": tokens,
                "labels": pad(labels, batch_first=True, padding_value=-100),
                "attention_mask": tokens.ne(self.pad_id).long(),
            }
        for key in ("pixel_values", "image_grid_thw"):
            tensors = [row[key] for row in rows if key in row]
            if tensors:
                batch[key] = torch.cat(tensors)
        groups = [row["context"] for row in rows if "context" in row]
        if groups:
            for name in groups[0]:
                batch[name] = torch.stack([group[name] for group in groups])
        return batch
