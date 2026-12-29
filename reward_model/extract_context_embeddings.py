import argparse
import os

import torch
from PIL import Image
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration

from qwenvl.data_v2.data_processor import cache_path_for_id, configure_processor, read_samples, sample_key
from qwenvl.train.z_context_stage1 import load_processor, pool_images, pool_text


def probability(value):
    text = str(value or 0).rsplit("=", 1)[-1].strip()
    if "/" in text:
        numerator, denominator = text.split("/")
        return float(numerator) / float(denominator)
    return float(text)


def encode_sample(model, processor, row, root, max_context, image_batch_size):
    raw = row["parse_des"]
    descriptions = [str(text or "").strip() for text in raw[:max_context]]
    if not any(descriptions):
        raise ValueError(f"{sample_key(row)} needs at least one context description")
    target = row["sku_des"]
    if isinstance(target, list):
        target = " ".join(str(text) for text in target if text is not None)
    tokens = processor.tokenizer(
        [target.strip(), *descriptions], padding="max_length", truncation=True,
        max_length=64, add_special_tokens=False, return_tensors="pt",
    ).to(model.device)
    features = pool_text(model, tokens.input_ids, tokens.attention_mask)
    text_mask = torch.tensor([bool(text) for text in descriptions])
    scores = row.get("true_parse_probability") or []
    probabilities = torch.tensor([
        probability(scores[i]) if text and i < len(scores) else 0.0
        for i, text in enumerate(descriptions)
    ])
    image_mask = torch.zeros_like(text_mask)
    image_features = torch.zeros_like(features[1:])
    paths = row.get("parse_image") or []
    for start in range(0, len(descriptions), image_batch_size):
        images, slots = [], []
        stop = min(start + image_batch_size, len(descriptions), len(paths))
        for slot in range(start, stop):
            if paths[slot]:
                with Image.open(root / paths[slot]) as image:
                    images.append(image.convert("RGB"))
                slots.append(slot)
        if images:
            inputs = processor.image_processor(images=images, return_tensors="pt")
            image_features[slots] = pool_images(model, inputs.pixel_values, inputs.image_grid_thw)
            image_mask[slots] = True
    return {
        "target_text_embed": features[0].clone(),
        "context_text_embeds": features[1:].clone(),
        "context_image_embeds": image_features,
        "context_sku_mask": text_mask,
        "context_image_sku_mask": image_mask,
        "context_probs": probabilities,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--annotations", nargs="+", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--max-context", type=int, default=128)
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--attention", choices=["flash_attention_2", "sdpa"], default="flash_attention_2")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    processor = load_processor(args.model, "<CTX>")
    configure_processor(processor)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attention,
    ).to(device).eval()
    metadata = {
        "hidden_size": str(model.config.text_config.hidden_size), "max_context": str(args.max_context),
        "has_image": "1", "has_target": "1", "has_ocr": "0",
    }
    seen = set()
    for row, root in tqdm(read_samples(args.annotations, args.data_root), disable=rank != 0):
        path = cache_path_for_id(args.cache_dir, sample_key(row))
        if path in seen:
            continue
        seen.add(path)
        if (len(seen) - 1) % world_size != rank or (path.exists() and not args.overwrite):
            continue
        result = encode_sample(model, processor, row, root, args.max_context, args.image_batch_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        save_file({name: value.cpu().bfloat16() for name, value in result.items()}, str(tmp), metadata)
        tmp.replace(path)


if __name__ == "__main__":
    main()
