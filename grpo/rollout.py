import json
import re
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset

from conditioning import (
    ContextEmbeddingCacheReader,
    ar_generate,
    build_context_inputs_for_ar,
    load_context_vlm,
    pil_to_tensor,
    vlm_forward_from_generated,
)
from qwenvl.train.z_context_stage1 import load_reward
from zimage import encode_overlay, extract_overlay_text_from_prompt, load_dm, run_zimage_inference


LABELS = "ABCD"
INSTRUCTION = "以下是四张电商广告图A、B、C和D，请按照CTR从高到低排序。只输出排名，格式如：A>B>C>D。"
SIZE = 800


def rank_rewards(text):
    match = re.search(r"[A-Z](?:>[A-Z])+", text.upper())
    order = match.group().split(">") if match else []
    if sorted(order) != list(LABELS):
        return [0.5] * len(LABELS)
    return [1 - order.index(label) / len(LABELS) for label in LABELS]


def condition_image(path):
    with Image.open(path) as image:
        if image.mode == "RGBA":
            rgb = Image.new("RGB", image.size, "white")
            rgb.paste(image, mask=image.getchannel("A"))
        else:
            rgb = image.convert("RGB")
    scale = SIZE / max(rgb.size)
    width, height = (int(side * scale) for side in rgb.size)
    canvas = Image.new("RGB", (SIZE, SIZE), "white")
    canvas.paste(rgb.resize((width, height), Image.Resampling.LANCZOS),
                 ((SIZE - width) // 2, (SIZE - height) // 2))
    return pil_to_tensor(canvas)


class Products(Dataset):
    def __init__(self, path, image_root):
        with open(path, encoding="utf-8") as stream:
            self.items = json.load(stream)
        self.root = Path(image_root) if image_root else Path(path).parent

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row = self.items[index]
        image = row["image"]
        path = str(self.root / (image[0] if isinstance(image, list) else image))
        human = next(turn for turn in row["conversations"] if turn["from"] == "human")
        sample_id = str(row["id"] if "id" in row else row["sku_id"])
        sample = {
            "id": sample_id,
            "sku_id": str(row.get("sku_id", sample_id)),
            "image": path,
            "conversations": [human],
            "parse_des": row["parse_des"],
        }
        return {"condition": condition_image(path), "sample": sample}


class Rollout:
    def __init__(self, args, device):
        self.device = device
        self.dtype = torch.bfloat16
        self.steps = args.denoising_steps
        self.temperature = args.temperature
        self.cache = ContextEmbeddingCacheReader(args.cache, context_top_k=128)
        self.ranker, self.rank_tokenizer, self.rank_processor = load_reward(
            args.ranking, args.base, device, self.dtype, attn_implementation=args.attention
        )
        self.planner, self.tokenizer, self.processor = load_context_vlm(
            args.ar, args.base, self.dtype, device,
            attn_implementation=args.attention, merge_dtype=self.dtype,
        )
        self.context_args = SimpleNamespace(
            context_cache_dir=args.cache,
            stage1_context_top_k=128, stage1_context_random_pool_size=128,
            context_seed=args.seed,
            stage1_context_token=self.planner.context_token,
            stage1_num_soft_tokens=self.planner.num_soft_tokens,
            min_pixels=100352, max_pixels=200704,
        )
        self.dm, self.vae, self.scheduler, self.projector, self.te, self.te_tokenizer = load_dm(
            args.dm, args.projector, device, self.dtype
        )
        self.vae.to(dtype=self.dtype)

    def render(self, plan, sample, context, condition, seed):
        hidden = vlm_forward_from_generated(
            self.planner, plan, sample, self.tokenizer, self.processor, context,
            self.device, self.dtype, self.context_args,
        )
        caption = self.projector(hidden).squeeze(0)
        if extract_overlay_text_from_prompt(plan)[0]:
            overlay = encode_overlay(plan, self.te, self.te_tokenizer, self.device)
            caption = torch.cat([caption, overlay.to(caption)], dim=0)
        return run_zimage_inference(
            self.dm, self.vae, self.scheduler, caption, condition, SIZE, SIZE,
            num_steps=self.steps, guidance_scale=2.0, cfg_text_scale=0.4, cfg_image_scale=0.8,
            device=self.device, dtype=self.dtype, seed=seed,
        )

    def rank(self, images, cached):
        prefix = " ".join([self.ranker.context_token] * self.ranker.num_soft_tokens)
        content = [{"type": "text", "text": prefix}]
        for label, image in zip(LABELS, images):
            content.append({"type": "text", "text": f"图{label}："})
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": INSTRUCTION})
        messages = [{"role": "user", "content": content}]
        text = self.rank_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        pixels, _ = process_vision_info(messages)
        inputs = self.rank_processor(text=[text], images=pixels, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        context = {
            k: v.unsqueeze(0).to(self.device) for k, v in cached.items()
            if k != "context_image_sku_mask"
        }
        self.ranker._active_soft_tokens = self.ranker.encode_context(**context)
        try:
            ids = self.ranker.qwen_model.generate(**inputs, max_new_tokens=32, do_sample=False)
        finally:
            self.ranker._active_soft_tokens = None
        answer = self.rank_tokenizer.decode(ids[0, inputs.input_ids.size(1):], skip_special_tokens=True)
        return torch.tensor(rank_rewards(answer), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def __call__(self, sample, condition):
        context, meta = build_context_inputs_for_ar(
            sample, self.tokenizer, self.processor, self.context_args, self.device,
            cache_reader=self.cache,
        )
        plans, images = [], []
        self.planner.eval()
        for index in range(len(LABELS)):
            text = ar_generate(
                self.planner, self.tokenizer, self.processor, sample, context,
                self.context_args, self.device, self.dtype, max_new_tokens=512,
                do_sample=True, temperature=self.temperature, top_p=1.0,
            )
            match = re.search(r"<prompt>(.*?)</prompt>", text, re.DOTALL)
            plan = (match.group(1) if match else text).strip()
            plans.append(plan)
            images.append(self.render(plan, sample, context, condition, seed=42 + index))
        self.planner.train()

        rewards = self.rank(images, meta["cached"])
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        human = sample["conversations"][0]["value"].replace("<image>", "").strip()
        sequences = [f"{human} {plan}" if plan else human for plan in plans]
        encoded = self.tokenizer(
            sequences, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(self.device)
        return dict(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            advantages=advantages,
        )
