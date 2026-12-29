import argparse
import json
import re
from pathlib import Path

import torch

from conditioning import (
    ContextEmbeddingCacheReader,
    sanitize_sample_id,
    ar_generate,
    build_context_inputs_for_ar,
    image_path,
    load_and_resize_image,
    load_context_vlm,
    pil_to_tensor,
    sample_key,
    vlm_forward_from_generated,
)
from zimage import encode_overlay, load_dm, run_zimage_inference


def parse_args():
    p = argparse.ArgumentParser(description="Generate product advertising images with Context.")
    p.add_argument("--base_qwen_model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--vlm_checkpoint", required=True)
    p.add_argument("--grpo_ar_lora_path")
    p.add_argument("--zimage_path", required=True)
    p.add_argument("--mlp_path", required=True)
    p.add_argument("--data_json", required=True, type=Path)
    p.add_argument("--context_cache_dir", required=True)
    p.add_argument("--output_dir", type=Path, default=Path("eval_output"))
    p.add_argument("--num_samples", type=int, default=20)
    p.add_argument("--stage1_context_top_k", type=int, default=128)
    p.add_argument("--stage1_context_random_pool_size", type=int, default=128)
    p.add_argument("--stage1_context_token", default="<CTX>")
    p.add_argument("--stage1_num_soft_tokens", type=int, default=4)
    p.add_argument("--context_seed", type=int, default=42)
    p.add_argument("--image_size", type=int, default=800)
    p.add_argument("--min_pixels", type=int, default=200704)
    p.add_argument("--max_pixels", type=int, default=200704)
    p.add_argument("--num_steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=2.0)
    p.add_argument("--cfg_text_scale", type=float, default=0.5)
    p.add_argument("--cfg_image_scale", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dual_te_fusion", action="store_true")
    p.add_argument("--te_max_length", type=int, default=256)
    p.add_argument("--attn_implementation", default="flash_attention_2")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device, dtype = "cuda", torch.bfloat16
    samples = json.loads(args.data_json.read_text())[:args.num_samples]
    output = args.output_dir / "generated"
    output.mkdir(parents=True, exist_ok=True)
    cache = ContextEmbeddingCacheReader(
        args.context_cache_dir,
        max(args.stage1_context_top_k, args.stage1_context_random_pool_size),
    )
    model, tokenizer, processor = load_context_vlm(
        args.vlm_checkpoint, args.base_qwen_model, dtype, device,
        grpo_ar_lora_path=args.grpo_ar_lora_path, attn_implementation=args.attn_implementation,
    )
    transformer, vae, scheduler, projector, te, te_tokenizer = load_dm(
        args.zimage_path, args.mlp_path, device, dtype, args.dual_te_fusion
    )
    for idx, sample in enumerate(samples):
        sample["image"] = str(args.data_json.parent / image_path(sample))
        context, _ = build_context_inputs_for_ar(sample, tokenizer, processor, args, device, cache)
        answer = ar_generate(model, tokenizer, processor, sample, context, args, device, dtype)
        match = re.search(r"<prompt>(.*?)</prompt>", answer, re.DOTALL)
        prompt = match.group(1).strip() if match else answer
        hidden = vlm_forward_from_generated(
            model, prompt, sample, tokenizer, processor, context, device, dtype, args
        )
        features = projector(hidden)[0]
        if te is not None:
            overlay = encode_overlay(prompt, te, te_tokenizer, device, args.te_max_length)
            if overlay is not None:
                features = torch.cat([features, overlay.to(dtype)])
        product = load_and_resize_image(image_path(sample), args.image_size)
        image = run_zimage_inference(
            transformer, vae, scheduler, features, pil_to_tensor(product),
            height=args.image_size, width=args.image_size, num_steps=args.num_steps,
            guidance_scale=args.guidance_scale, cfg_text_scale=args.cfg_text_scale,
            cfg_image_scale=args.cfg_image_scale, device=device, dtype=dtype, seed=args.seed + idx,
        )
        stem = sanitize_sample_id(sample_key(sample))
        image.save(output / f"{stem}.png")
        (output / f"{stem}.txt").write_text(prompt + "\n", encoding="utf-8")
        print(output / f"{stem}.png")


if __name__ == "__main__":
    main()
