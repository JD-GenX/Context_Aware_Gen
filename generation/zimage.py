import re
from pathlib import Path

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from PIL import Image
from torch import nn
from transformers import AutoModel, AutoTokenizer

_NO_TEXT = re.compile(
    r"(不[添加显示渲染要]*[任何]*文字|无文字|不[要]*添加文字|"
    r"clean\s*background.*no\s*text|no\s*text)",
    re.IGNORECASE,
)
_OVERLAY = re.compile(
    r"(?:标题文字为[：:]?|标题文字[：:]|标题文本为[：:]?|图上文字为[：:]?|"
    r"图面文字为[：:]?|画面文字为[：:]?|广告文案为[：:]?|卖点文案为[：:]?|"
    r"文案为[：:]|文字内容为[：:]?|需要展示的文字为[：:]?|overlay.?text[：:]?|title.?text[：:]?)"
    r"(.+?)(?=[。\n]|</prompt>|$)",
    re.IGNORECASE | re.DOTALL,
)


def extract_overlay_text_from_prompt(prompt):
    match = re.search(r"<prompt>(.*?)</prompt>", prompt, re.IGNORECASE | re.DOTALL)
    text = match.group(1) if match else prompt
    if _NO_TEXT.search(text):
        return "", True
    match = _OVERLAY.search(text)
    if not match:
        return "", False
    raw = match.group(1).strip()
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", raw)
    return "、".join(quoted) if quoted else raw, True


def load_projector(path=None):
    projector = nn.Sequential(nn.Linear(4096, 7680), nn.SiLU(), nn.Linear(7680, 2560))
    if path:
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {k.removeprefix("denoise_projector."): v for k, v in state.items()}
        projector.load_state_dict(state)
    return projector


def load_transformer(path, dtype):
    model = ZImageTransformer2DModel.from_pretrained(
        str(Path(path) / "transformer"), torch_dtype=dtype
    )
    rope = model.rope_embedder
    if rope.axes_lens[0] < 4096:
        model.rope_embedder = type(rope)(
            theta=rope.theta, axes_dims=rope.axes_dims, axes_lens=[4096, *rope.axes_lens[1:]]
        )
    return model


def load_text_encoder(path, device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer")
    model = AutoModel.from_pretrained(path, subfolder="text_encoder", torch_dtype=dtype)
    return model.to(device).requires_grad_(False).eval(), tokenizer


def load_dm(zimage_path, mlp_path, device, dtype, dual_te_fusion=True):
    vae = AutoencoderKL.from_pretrained(zimage_path, subfolder="vae")
    vae.to(device, dtype=torch.float32).requires_grad_(False).eval()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(zimage_path, subfolder="scheduler")
    transformer = load_transformer(zimage_path, dtype).to(device).requires_grad_(False).eval()
    mlp = load_projector(mlp_path).to(device, dtype=dtype).requires_grad_(False).eval()
    te = tokenizer = None
    if dual_te_fusion:
        te, tokenizer = load_text_encoder(zimage_path, device, dtype)
    return transformer, vae, scheduler, mlp, te, tokenizer


@torch.no_grad()
def encode_overlay(text, te, te_tokenizer, device, max_length=256):
    quoted = re.findall(r"'([^']+)'", text)
    overlay = ",".join(f"'{t}'" for t in quoted) if quoted else extract_overlay_text_from_prompt(text)[0]
    if not overlay:
        return None
    prompt = te_tokenizer.apply_chat_template(
        [{"role": "user", "content": f"标题文字为{overlay}。"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    inputs = te_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    outputs = te(
        input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, output_hidden_states=True
    )
    return outputs.hidden_states[-2][0][inputs.attention_mask[0].bool()]


@torch.no_grad()
def encode_image(vae, image, dtype):
    latent = vae.encode(image.to(next(vae.parameters()))).latent_dist.mode()
    return ((latent - vae.config.shift_factor) * vae.config.scaling_factor).to(dtype=dtype)


@torch.no_grad()
def run_zimage_inference(
    transformer, vae, scheduler, cap_feats, cond_image_tensor, height, width,
    num_steps=30, guidance_scale=2.0, cfg_text_scale=0.4, cfg_image_scale=0.8,
    device="cuda", dtype=torch.bfloat16, seed=42,
):
    generator = torch.Generator(device=device).manual_seed(seed)
    cond = encode_image(vae, cond_image_tensor, dtype).transpose(0, 1)
    latents = torch.randn(1, 16, height // 8, width // 8, generator=generator, device=device, dtype=dtype)
    do_cfg = guidance_scale > 1.0
    captions = [[cap_feats, cap_feats]]
    if do_cfg:
        empty = torch.zeros_like(cap_feats)
        captions.extend([[empty, empty], [cap_feats, cap_feats]])

    scheduler.set_timesteps(num_steps, device=device)
    for t in scheduler.timesteps:
        noisy = latents.transpose(0, 1).to(dtype=dtype)
        images = [[cond, noisy]]
        if do_cfg:
            images.extend([[cond, noisy], [torch.zeros_like(cond), noisy]])
        time = torch.full((len(images),), (1000.0 - t.item()) / 1000.0, device=device, dtype=dtype)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = transformer(
                x=images, t=time, cap_feats=captions, image_noise_mask=[[0, 1]] * len(images),
                siglip_feats=[None] * len(images), return_dict=False,
            )[0]
        prediction = out[0].float()
        if do_cfg:
            prediction = (
                prediction
                + cfg_text_scale * (prediction - out[1].float())
                + cfg_image_scale * (prediction - out[2].float())
            )
        latents = scheduler.step(-prediction.transpose(0, 1), t, latents, return_dict=False)[0]

    latents = latents / vae.config.scaling_factor + vae.config.shift_factor
    image = vae.decode(latents.to(next(vae.parameters()))).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    return Image.fromarray((image[0].float().permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))
