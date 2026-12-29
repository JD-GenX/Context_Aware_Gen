import argparse
import json
import math
import re
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageOps
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import get_scheduler

from conditioning import (
    ContextEmbeddingCacheReader,
    image_path,
    load_context_vlm,
    pil_to_tensor,
    sample_key,
    teacher_inputs,
)
from zimage import (
    encode_image,
    encode_overlay,
    extract_overlay_text_from_prompt,
    load_projector,
    load_text_encoder,
    load_transformer,
)


def training_image(path, size):
    with Image.open(path) as image:
        if image.mode == "RGBA":
            rgb = Image.new("RGB", image.size, (128, 128, 128))
            rgb.paste(image, mask=image.getchannel("A"))
        else:
            rgb = image.convert("RGB")
    w, h = rgb.size
    if abs(w / h - 1) > 0.02:
        pad = abs(w - h) // 2
        rgb = ImageOps.expand(rgb, (pad, 0, pad, 0) if h > w else (0, pad, 0, pad))
    return pil_to_tensor(rgb.resize((size, size), Image.Resampling.LANCZOS))[0]


def reference_prompt(row):
    scene = re.sub(r"^<prompt>\s*|\s*</prompt>$", "", row.get("prompt", "").strip(), flags=re.I)
    if not scene and len(row["conversations"]) > 1:
        answer = row["conversations"][1]["value"].replace("<gen_image>", "").strip()
        if answer:
            return answer
    if row.get("text_on_img"):
        titles = ",".join(f"'{title}'" for title in row["text_on_img"])
        scene += f"标题文字为{titles}。"
    return f"<prompt>{scene}</prompt>"


class ImagePairs(Dataset):
    def __init__(self, args, tokenizer, processor):
        self.args = args
        self.samples = json.loads(args.data_path.read_text())
        self.tokenizer = tokenizer
        self.processor = processor
        self.cache = ContextEmbeddingCacheReader(args.context_cache_dir, args.context_top_k)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        base = self.args.data_path.parent
        product = base / image_path(row)
        target = row["dm_gt_image"]
        target = base / (target[0] if isinstance(target, list) else target)
        prompt = reference_prompt(row)
        inputs = teacher_inputs(
            {**row, "image": product}, prompt + " ", self.tokenizer, self.processor,
            self.args.min_pixels, self.args.max_pixels,
        )
        sid = sample_key(row)
        context = self.cache.load(sid, row.get("sku_id"))
        if context is None:
            raise FileNotFoundError(f"No embeddings for {sid} in {self.cache.cache_dir}")
        return {
            **inputs, "context": context, "prompt": prompt,
            "product": training_image(product, self.args.image_size),
            "target": training_image(target, self.args.image_size),
        }

    def collate(self, rows):
        pad = self.tokenizer.pad_token_id
        ids = pad_sequence(
            [r["input_ids"][0].flip(0) for r in rows], batch_first=True, padding_value=pad
        ).flip(1)
        vlm = {
            "input_ids": ids, "attention_mask": ids.ne(pad),
            "pixel_values": torch.cat([r["pixel_values"] for r in rows]).bfloat16(),
            "image_grid_thw": torch.cat([r["image_grid_thw"] for r in rows]),
        }
        for key in rows[0]["context"]:
            vlm[key] = torch.stack([r["context"][key] for r in rows])
        return {
            "vlm": vlm, "prompts": [r["prompt"] for r in rows],
            "product": torch.stack([r["product"] for r in rows]),
            "target": torch.stack([r["target"] for r in rows]),
        }


def sample_flow(target, anchors):
    noise = torch.randn_like(target)
    batch = len(target)
    device = target.device
    n = len(anchors)
    if batch >= n:
        repeats, extra = divmod(batch, n)
        indices = torch.cat([
            torch.arange(n, device=device).repeat(repeats),
            torch.randperm(n, device=device)[:extra],
        ])[torch.randperm(batch, device=device)]
    else:
        indices = torch.randint(n, (batch,), device=device)
    sigma = anchors.to(target)[indices]
    sigma = (sigma + torch.randn_like(sigma) * 0.02).clamp(0.001, 0.999)
    s = sigma.view(batch, 1, 1, 1)
    return s * noise + (1 - s) * target, sigma * 1000, noise - target


class ImageGenerator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.denoiser = load_transformer(args.zimage_path, torch.bfloat16).requires_grad_(False)
        self.denoiser.enable_gradient_checkpointing()
        self.denoise_projector = load_projector(args.pretrained_mlp2_path).bfloat16()
        if args.stage == 2:
            adapter = LoraConfig(
                r=args.lora_r, lora_alpha=args.lora_alpha, init_lora_weights="gaussian",
                target_modules=["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"],
            )
            self.denoiser = get_peft_model(self.denoiser, adapter)
        scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
        scheduler.set_timesteps(10)
        self.register_buffer("anchors", scheduler.sigmas[:-1], persistent=False)

    def forward(self, hidden, overlays, product, target):
        features = self.denoise_projector(hidden)
        noisy, timesteps, velocity = sample_flow(target, self.anchors)
        images, captions = [], []
        for cond, latents, caption, overlay in zip(product, noisy, features, overlays):
            images.append([cond.unsqueeze(1).requires_grad_(), latents.unsqueeze(1).requires_grad_()])
            if overlay is not None:
                caption = torch.cat([caption, overlay.to(caption)])
            captions.append([caption, caption])
        result = self.denoiser(
            x=images, t=((1000 - timesteps) / 1000).bfloat16(), cap_feats=captions,
            image_noise_mask=[[0, 1]] * len(images), siglip_feats=[None] * len(images), return_dict=True,
        )
        prediction = -torch.stack(result.sample).squeeze(2)
        sigma = (timesteps.float() / 1000).clamp(0.001, 0.999)
        snr = ((1 - sigma) / sigma).square()
        weights = (snr.clamp(max=5) / (snr + 1)).clamp(min=0.1)
        return F.mse_loss(prediction.float(), velocity) * weights.mean()

    def save(self, path, stage):
        path.mkdir(parents=True, exist_ok=True)
        state = self.denoise_projector.state_dict(prefix="denoise_projector.")
        torch.save(state, path / "denoise_projector.bin")
        if stage == 2:
            self.denoiser.save_pretrained(path / "zimage_lora", save_embedding_layers=False)

    def export_pipeline(self, base, output):
        output.mkdir(parents=True, exist_ok=False)
        self.denoiser.merge_and_unload().save_pretrained(output / "transformer")
        for component in ("vae", "tokenizer", "scheduler", "text_encoder"):
            shutil.copytree(base / component, output / component)
        shutil.copyfile(base / "model_index.json", output / "model_index.json")


def parse_args():
    p = argparse.ArgumentParser(description="Train the projector and the Z-Image adapter.")
    p.add_argument("--stage", type=int, required=True, choices=(1, 2))
    p.add_argument("--vlm_checkpoint", required=True)
    p.add_argument("--base_qwen_model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--zimage_path", required=True, type=Path)
    p.add_argument("--data_path", required=True, type=Path)
    p.add_argument("--context_cache_dir", required=True)
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--pretrained_mlp2_path", type=Path)
    p.add_argument("--merged_output", type=Path)
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--max_train_steps", type=int)
    p.add_argument("--learning_rate", type=float)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=2)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpointing_steps", type=int, default=1000)
    p.add_argument("--image_size", type=int, default=800)
    p.add_argument("--min_pixels", type=int, default=200704)
    p.add_argument("--max_pixels", type=int, default=200704)
    p.add_argument("--lora_r", type=int, default=256)
    p.add_argument("--lora_alpha", type=int, default=256)
    p.add_argument("--context_top_k", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--attn_implementation", default="flash_attention_2")
    args = p.parse_args()
    if args.stage == 2 and not args.pretrained_mlp2_path:
        p.error("--stage 2 requires --pretrained_mlp2_path")
    if args.stage == 1 and args.merged_output:
        p.error("--merged_output requires --stage 2")
    if args.learning_rate is None:
        args.learning_rate = 2e-4 if args.stage == 1 else 5e-5
    return args


def main():
    args = parse_args()
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps, mixed_precision="bf16",
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    set_seed(args.seed, device_specific=True)
    device = accelerator.device
    vlm, tokenizer, processor = load_context_vlm(
        args.vlm_checkpoint, args.base_qwen_model, torch.bfloat16, device,
        attn_implementation=args.attn_implementation,
    )
    vae = AutoencoderKL.from_pretrained(args.zimage_path, subfolder="vae")
    vae.to(device, dtype=torch.float32).requires_grad_(False).eval()
    model = ImageGenerator(args)
    te, te_tokenizer = load_text_encoder(args.zimage_path, device, torch.bfloat16)

    dataset = ImagePairs(args, tokenizer, processor)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate,
        num_workers=args.num_workers, pin_memory=True,
    )
    loader = accelerator.prepare(loader)
    steps_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
    steps = args.max_train_steps or steps_per_epoch * args.num_train_epochs
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=args.weight_decay
    )
    schedule = get_scheduler(
        "cosine_with_restarts", optimizer=optimizer,
        num_warmup_steps=max(1, int(steps * args.warmup_ratio)), num_training_steps=steps,
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    model.train()
    output = args.output_dir / ("stage1_mlp" if args.stage == 1 else "stage2_mlp_dm_lora")
    step = 0
    for _ in range(math.ceil(steps / steps_per_epoch)):
        for batch in loader:
            with accelerator.accumulate(model):
                with torch.no_grad():
                    hidden = vlm(**batch["vlm"], output_hidden_states=True, return_dict=True).hidden_states[-2]
                    overlays = [
                        encode_overlay(text, te, te_tokenizer, device)
                        if extract_overlay_text_from_prompt(text)[0] else None
                        for text in batch["prompts"]
                    ]
                    product = encode_image(vae, batch["product"], torch.float32)
                    target = encode_image(vae, batch["target"], torch.float32)
                loss = model(hidden, overlays, product, target)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(parameters, args.max_grad_norm)
                optimizer.step()
                if accelerator.sync_gradients:
                    schedule.step()
                optimizer.zero_grad()
            if accelerator.sync_gradients:
                step += 1
                if step % 20 == 0 or step == 1:
                    accelerator.print(f"Step {step}/{steps} loss={loss.item():.6f}")
                if step % args.checkpointing_steps == 0 and accelerator.is_main_process:
                    accelerator.unwrap_model(model).save(output / f"checkpoint-{step}", args.stage)
                if step >= steps:
                    break
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        model = accelerator.unwrap_model(model)
        model.save(output / "final", args.stage)
        if args.merged_output:
            model.export_pipeline(args.zimage_path, args.merged_output)


if __name__ == "__main__":
    main()
