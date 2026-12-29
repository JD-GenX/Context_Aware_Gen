import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from peft import (
    PeftConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize
from safetensors.torch import load_file
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reward_model"))
from qwenvl.data_v2.data_processor import build_stage1_context_source_indices, cache_path_for_id, sample_key
from qwenvl.train.z_context_stage1 import ContextSoftTokenQwenWrapper


def merge_ar_adapter(model, path):
    config = PeftConfig.from_pretrained(str(path))
    config.auto_mapping = None
    if isinstance(config.target_modules, (set, list)):
        config.target_modules = {name.removeprefix("ctx_vlm.qwen_model.") for name in config.target_modules}
    model = get_peft_model(model, config)
    state = load_file(str(Path(path) / "adapter_model.safetensors"))
    # GRPO saves the Qwen adapter inside the joint model.
    state = {k.replace("base_model.model.ctx_vlm.qwen_model.", "base_model.model."): v
             for k, v in state.items()}
    set_peft_model_state_dict(model, state)
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    if loaded.keys() != state.keys() or any(
        not torch.equal(v, state[k].to(v)) for k, v in loaded.items()
    ):
        raise ValueError(f"Adapter tensors do not match {path}")
    print(f"Merging {len(loaded)} AR adapter tensors from {path}")
    return model.merge_and_unload()


def load_context_vlm(
    vlm_ckpt, base_model, weight_dtype, device, grpo_ar_lora_path=None,
    use_context=True, attn_implementation="flash_attention_2", merge_dtype=torch.float32,
):
    processor = AutoProcessor.from_pretrained(base_model)
    tokenizer = AutoTokenizer.from_pretrained(vlm_ckpt, use_fast=False)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=merge_dtype, attn_implementation=attn_implementation
    )
    model = merge_ar_adapter(model, vlm_ckpt)
    if grpo_ar_lora_path:
        model = merge_ar_adapter(model, grpo_ar_lora_path)
    if use_context:
        config = json.loads((Path(vlm_ckpt) / "context_config.json").read_text())
        config.pop("context_token_id", None)
        config.pop("hidden_size", None)
        token = config["context_token"].strip("'\"")
        config["context_token"] = token
        config["prob_loss_weight"] = 0.0
        if token not in tokenizer.get_vocab():
            tokenizer.add_special_tokens({"additional_special_tokens": [token]})
            if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
                model.resize_token_embeddings(len(tokenizer))
        model = ContextSoftTokenQwenWrapper(qwen_model=model, tokenizer=tokenizer, **config)
        model.load_context_modules(vlm_ckpt)
    processor.tokenizer = tokenizer
    model.requires_grad_(False).eval().to(device=device, dtype=weight_dtype)
    return model, tokenizer, processor


KEY_TEXT = "context_text_embeds"
KEY_TEXT_MASK = "context_sku_mask"
KEY_PROBS = "context_probs"
KEY_IMAGE = "context_image_embeds"
KEY_IMAGE_MASK = "context_image_sku_mask"
KEY_TARGET = "target_text_embed"


def sanitize_sample_id(sample_id):
    return str(sample_id).replace("/", "_").replace("\\", "_").replace("\x00", "_")


def pad_or_trim_rows(tensor, target_rows):
    if tensor.shape[0] >= target_rows:
        return tensor[:target_rows]
    pad = tensor.new_zeros((target_rows - tensor.shape[0], *tensor.shape[1:]))
    return torch.cat([tensor, pad])


class ContextEmbeddingCacheReader:
    def __init__(self, cache_dir, context_top_k=128, use_context_image=True):
        self.cache_dir = cache_dir
        self.context_top_k = context_top_k
        self.keys = [KEY_TEXT, KEY_TEXT_MASK, KEY_PROBS]
        if use_context_image:
            self.keys.extend([KEY_IMAGE, KEY_IMAGE_MASK])

    def load(self, sample_id, sku_id=None):
        sku = sku_id or sample_id
        ids = [sample_id]
        if str(sku) != sample_id:
            ids.append(str(sku))
        ids.extend(f"{sku}_{i}_{j}" for j in (1, 2, 3) for i in (2, 3, 4))
        for sid in ids:
            path = cache_path_for_id(self.cache_dir, sid)
            if path.is_file():
                state = load_file(str(path))
                result = {
                    key: pad_or_trim_rows(state[key], self.context_top_k)
                    for key in self.keys if key in state
                }
                if KEY_TARGET in state:
                    result[KEY_TARGET] = state[KEY_TARGET]
                return result
        return None


def build_context_inputs_for_ar(item, tokenizer, processor, args, device, cache_reader=None):
    if not getattr(args, "use_context", True):
        return {}, {}
    top_k = args.stage1_context_top_k
    pool = args.stage1_context_random_pool_size
    sid = sample_key(item)
    indices = build_stage1_context_source_indices(
        text_values=item.get("parse_des", []), top_k=top_k,
        random_sample=pool > 0, random_pool_size=pool, random_seed=args.context_seed,
        random_per_epoch=False, epoch=0, sample_id=sid,
    )
    if cache_reader is None:
        cache_reader = ContextEmbeddingCacheReader(args.context_cache_dir, max(pool, top_k))
    cached = cache_reader.load(sid, item.get("sku_id", sid))
    if cached is None:
        raise FileNotFoundError(f"No context embeddings for {sid} in {args.context_cache_dir}")
    result = {}
    for key, tensor in cached.items():
        if key != KEY_TARGET:
            selected = tensor.new_zeros((top_k, *tensor.shape[1:]))
            selected[:len(indices)] = tensor[indices]
            tensor = selected
        if key in (KEY_TEXT_MASK, KEY_IMAGE_MASK):
            tensor = tensor.bool()
        elif key == KEY_PROBS:
            tensor = tensor.float()
        result[key] = tensor.unsqueeze(0).to(device)
    return result, {"source_indices": indices, "cached": cached}


def image_path(sample):
    value = sample["image"]
    return value[0] if isinstance(value, list) else value


def product_image(path):
    image = Image.open(path).convert("RGBA")
    rgba = np.array(image)
    y, x = np.where(rgba[:, :, 3] > 50)
    if x.size:
        box = (int(x.min()), int(y.min()), int(x.max()), int(y.max()))
        cropped = image.crop(box)
        image = Image.new("RGBA", image.size)
        image.paste(cropped, box[:2])
    rgba = np.array(image)
    rgba[rgba[:, :, 3] < 200, 3] = 0
    background = Image.new("RGBA", image.size)
    return Image.alpha_composite(background, Image.fromarray(rgba)).convert("RGB")


def load_and_resize_image(path, size):
    return product_image(path).resize((size, size), Image.Resampling.BICUBIC)


def pil_to_tensor(img):
    pixels = torch.from_numpy(np.array(img)).float() / 255
    return pixels.permute(2, 0, 1).unsqueeze(0) * 2 - 1


def teacher_inputs(sample, response, tokenizer, processor, min_pixels, max_pixels):
    human = sample["conversations"][0]["value"]
    segments = [
        f"<|im_start|>user\n{human}<|im_end|>", "\n",
        "<|im_start|>assistant\n", f"{response}<|im_end|>",
    ]
    token = "<|image_pad|>"
    ids = torch.cat([
        tokenizer(segment.replace("<image>", token).replace("<gen_image>", ""),
                  return_tensors="pt", truncation=True, max_length=1024).input_ids
        for segment in segments
    ], dim=1)
    image = product_image(image_path(sample))
    h, w = smart_resize(
        image.height, image.width, factor=56, min_pixels=min_pixels, max_pixels=max_pixels
    )
    image = image.resize((w, h), Image.Resampling.BICUBIC)
    vision = processor(text=[f"dummy {token}"], images=[image], return_tensors="pt")
    pad_id = tokenizer.convert_tokens_to_ids(token)
    count = (vision.input_ids[0] == pad_id).sum().item()
    idx = (ids[0] == pad_id).nonzero().item()
    visual_ids = [
        tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        *([pad_id] * count),
        tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    ]
    ids = torch.cat([ids[:, :idx], ids.new_tensor([visual_ids]), ids[:, idx + 1:]], dim=1)
    return {
        "input_ids": ids, "attention_mask": torch.ones_like(ids),
        "pixel_values": vision.pixel_values, "image_grid_thw": vision.image_grid_thw,
    }


@torch.no_grad()
def vlm_forward_from_generated(
    ctx_vlm, generated_text, sample, tokenizer, processor, cache_entry, device, weight_dtype, args
):
    inputs = teacher_inputs(
        sample, generated_text.strip(), tokenizer, processor, args.min_pixels, args.max_pixels
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(weight_dtype)
    training = ctx_vlm.training
    ctx_vlm.eval()
    try:
        return ctx_vlm(
            **inputs, **(cache_entry or {}), output_hidden_states=True, return_dict=True
        ).hidden_states[-2]
    finally:
        ctx_vlm.train(training)


@torch.no_grad()
def ar_generate(
    ctx_vlm, tokenizer, processor, sample, context_inputs, args, device, dtype,
    max_new_tokens=512, temperature=None, top_p=None, do_sample=False,
):
    text = next(t["value"] for t in sample["conversations"] if t["from"] == "human")
    if context_inputs and args.stage1_context_token not in text:
        prefix = " ".join([args.stage1_context_token] * args.stage1_num_soft_tokens)
        text = f"{prefix}\n{text}"
    image = Image.open(image_path(sample)).convert("RGB")
    content = [
        {"type": "image", "image": image} if part == "<image>" else {"type": "text", "text": part}
        for part in re.split(r"(<image>)", text) if part.strip()
    ]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[prompt], images=[image], return_tensors="pt", padding=True).to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
    model = ctx_vlm
    if context_inputs:
        model = ctx_vlm.qwen_model
        ctx_vlm._active_soft_tokens = ctx_vlm.encode_context(**context_inputs)
    try:
        tokens = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
            temperature=temperature, top_p=top_p, top_k=None,
        )
    finally:
        if context_inputs:
            ctx_vlm._active_soft_tokens = None
    return tokenizer.decode(tokens[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
