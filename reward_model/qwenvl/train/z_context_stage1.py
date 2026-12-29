import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration


def new_adapter(qwen):
    return get_peft_model(qwen, LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type=TaskType.CAUSAL_LM,
    ))


def load_processor(base, context_token=None, tokenizer_path=None):
    processor = AutoProcessor.from_pretrained(base)
    processor.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or base, use_fast=False, padding_side="right")
    if context_token:
        processor.tokenizer.add_special_tokens({"additional_special_tokens": [context_token]})
    return processor


@torch.no_grad()
def pool_text(qwen, ids, mask):
    embeddings = qwen.get_input_embeddings()(ids)
    weights = mask.to(dtype=embeddings.dtype).unsqueeze(-1)
    return (embeddings * weights).sum(-2) / weights.sum(-2).clamp_min(1)


@torch.no_grad()
def pool_images(qwen, pixels, grid):
    base = qwen.get_base_model() if isinstance(qwen, PeftModel) else qwen
    visual = base.model.visual
    pixels = pixels.to(next(visual.parameters()))
    grid = grid.to(pixels.device)
    features, _ = visual(pixels, grid_thw=grid)
    merge = base.config.vision_config.spatial_merge_size
    lengths = (grid.prod(-1) // merge**2).tolist()
    return torch.stack([part.mean(0) for part in features.split(lengths)])


def projector(in_size, hidden_size, out_size):
    return nn.Sequential(
        nn.LayerNorm(in_size), nn.Linear(in_size, hidden_size),
        nn.GELU(), nn.Linear(hidden_size, out_size),
    )


class ContextSoftTokenQwenWrapper(nn.Module):
    accepts_loss_kwargs = False

    def __init__(
        self, qwen_model, tokenizer, context_token="<CTX>", num_soft_tokens=4,
        transformer_layers=2, transformer_heads=8, transformer_ffn_ratio=4.0,
        dropout=0.0, context_top_k=128, context_max_length=64, freeze_qwen=True,
        use_context_transformer=True, freeze_context_transformer=False,
        freeze_context_projector=False, freeze_context_query_tokens=False,
        freeze_context_layernorm=False, use_context_prob_weight=False,
        use_predicted_prob_weight=True, enable_prob_prediction=True,
        prob_loss_weight=0.5, prob_prediction_loss="mse", use_target_sku_embedding=True,
        target_fusion_mode="decoder_input", target_decoder_layers=2,
        use_context_image_embedding=True, context_image_projector_hidden_ratio=2.0,
    ):
        super().__init__()
        self.qwen_model = qwen_model
        self.config = qwen_model.config
        self.generation_config = qwen_model.generation_config
        self.context_token = context_token
        self.context_token_id = tokenizer.convert_tokens_to_ids(context_token)
        self.num_soft_tokens = num_soft_tokens
        self.context_top_k = context_top_k
        self.context_max_length = context_max_length
        self.use_context_transformer = use_context_transformer
        self.transformer_layers = transformer_layers
        self.transformer_heads = transformer_heads
        self.transformer_ffn_ratio = transformer_ffn_ratio
        self.dropout = dropout
        self.use_context_prob_weight = use_context_prob_weight
        self.use_predicted_prob_weight = use_predicted_prob_weight
        self.enable_prob_prediction = enable_prob_prediction
        self.prob_loss_weight = prob_loss_weight
        self.prob_prediction_loss = prob_prediction_loss
        self.use_target_sku_embedding = use_target_sku_embedding
        self.target_fusion_mode = target_fusion_mode
        self.target_decoder_layers = target_decoder_layers
        self.use_context_image_embedding = use_context_image_embedding
        self.context_image_projector_hidden_ratio = context_image_projector_hidden_ratio
        if not use_target_sku_embedding or target_fusion_mode != "decoder_input" or prob_prediction_loss != "mse":
            raise ValueError("Expected target-conditioned decoding and MSE probability loss.")
        if freeze_qwen:
            self.qwen_model.requires_grad_(False)

        dim = self.hidden_size = qwen_model.config.text_config.hidden_size
        self.context_query_tokens = nn.Parameter(torch.empty(num_soft_tokens, dim))
        self.context_input_layernorm = nn.LayerNorm(dim)
        self.context_target_layernorm = nn.LayerNorm(dim)
        self.context_sku_type_embedding = nn.Parameter(torch.empty(1, dim))
        self.context_target_type_embedding = nn.Parameter(torch.empty(1, dim))
        layer = dict(
            d_model=dim, nhead=transformer_heads, dim_feedforward=int(dim * transformer_ffn_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.context_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer), transformer_layers, enable_nested_tensor=False
        )
        self.context_projector = projector(dim, dim * 2, dim)
        self.context_multimodal_projector = projector(dim * 2, int(dim * context_image_projector_hidden_ratio), dim)
        self.context_prob_predictor = projector(dim * 4, dim // 4, 1)
        self.context_target_projector = projector(dim, dim, dim)
        self.context_decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), target_decoder_layers)
        for param in (self.context_query_tokens, self.context_sku_type_embedding, self.context_target_type_embedding):
            nn.init.normal_(param, std=0.02)
        for block in (self.context_projector, self.context_multimodal_projector,
                      self.context_prob_predictor, self.context_target_projector):
            for module in block:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
        self.context_transformer.requires_grad_(not freeze_context_transformer)
        self.context_projector.requires_grad_(not freeze_context_projector)
        self.context_query_tokens.requires_grad_(not freeze_context_query_tokens)
        self.context_input_layernorm.requires_grad_(not freeze_context_layernorm)
        self._active_soft_tokens = None
        self._embedding_hook_handle = self.get_input_embeddings().register_forward_hook(
            self._replace_context_token_embeddings
        )

    def get_input_embeddings(self):
        return self.qwen_model.get_input_embeddings()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.qwen_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )

    def _replace_context_token_embeddings(self, module, inputs, output):
        if self._active_soft_tokens is None:
            return output
        mask = inputs[0].eq(self.context_token_id)
        if not mask.any():
            return output
        output = output.clone()
        output[mask] = self._active_soft_tokens.reshape(-1, self.hidden_size).to(output)
        return output

    def _mean_pool_text_embeddings(self, input_ids, attention_mask):
        return pool_text(self.qwen_model, input_ids, attention_mask)

    def _encode_context_images(self, context_image_pixel_values, context_image_grid_thw,
                               context_image_sku_mask, expected_groups, top_k, device):
        images = self.context_query_tokens.new_zeros((expected_groups, top_k, self.hidden_size), device=device)
        if context_image_pixel_values is not None:
            pooled = pool_images(self.qwen_model, context_image_pixel_values, context_image_grid_thw)
            mask = context_image_sku_mask.to(device).bool().view(expected_groups, top_k)
            images[mask] = pooled.to(images)
        return images

    def _predict_context_prob_logits(self, sku_embeds, target_embed):
        target = target_embed.to(sku_embeds).unsqueeze(1).expand_as(sku_embeds)
        pair = torch.cat([target, sku_embeds, target * sku_embeds, (target - sku_embeds).abs()], dim=-1)
        return self.context_prob_predictor(pair).squeeze(-1)

    def encode_context(
        self, context_input_ids=None, context_attention_mask=None,
        context_probs=None, context_sku_mask=None, target_input_ids=None,
        target_attention_mask=None, context_image_pixel_values=None,
        context_image_grid_thw=None, context_image_sku_mask=None,
        context_text_embeds=None, context_image_embeds=None, target_text_embed=None,
        return_aux=False,
    ):
        query = self.context_query_tokens
        device = query.device
        if context_text_embeds is None:
            context_text_embeds = pool_text(
                self.qwen_model, context_input_ids.to(device), context_attention_mask.to(device)
            )
            if context_sku_mask is None:
                context_sku_mask = context_attention_mask.any(-1)
        if context_text_embeds.ndim == 2:
            context_text_embeds = context_text_embeds.unsqueeze(0)
        skus = context_text_embeds.to(query)
        groups, top_k, dim = skus.shape
        probs = context_probs.to(device).reshape(groups, top_k)
        mask = torch.ones_like(probs, dtype=torch.bool) if context_sku_mask is None else (
            context_sku_mask.to(device).bool().reshape(groups, top_k)
        )
        if self.use_context_image_embedding:
            if context_image_embeds is None:
                images = self._encode_context_images(
                    context_image_pixel_values, context_image_grid_thw, context_image_sku_mask,
                    groups, top_k, device,
                )
            else:
                images = context_image_embeds.to(query).reshape_as(skus)
            if context_image_sku_mask is not None:
                images = images * context_image_sku_mask.to(query).reshape(groups, top_k, 1)
            skus = self.context_multimodal_projector(torch.cat([skus, images], dim=-1))

        if target_text_embed is None:
            target_text_embed = pool_text(
                self.qwen_model, target_input_ids.to(device), target_attention_mask.to(device)
            )
            target_valid = target_attention_mask.to(device).any(-1).reshape(groups)
        else:
            target_valid = target_text_embed.to(device).abs().sum(-1).gt(0).reshape(groups)
        target = target_text_embed.to(query).reshape(groups, dim)
        aux = {}
        tokens = self.context_input_layernorm(skus.to(query)) + self.context_sku_type_embedding
        if self.enable_prob_prediction or self.use_predicted_prob_weight:
            logits = self._predict_context_prob_logits(skus.to(query), target)
            predicted = logits.to(tokens).sigmoid()
            aux["predicted_probs"] = predicted.detach()
            if return_aux and self.enable_prob_prediction and self.prob_loss_weight:
                valid = mask & target_valid[:, None]
                aux["context_prob_loss"] = (
                    F.mse_loss(logits.sigmoid()[valid].float(), probs.float().clamp(0, 1)[valid])
                    if valid.any() else logits.sum() * 0.0
                )
            if self.use_predicted_prob_weight:
                tokens = tokens * predicted.unsqueeze(-1)
        if self.use_context_prob_weight:
            tokens = tokens * probs.to(tokens).unsqueeze(-1)
        tokens = tokens * mask.unsqueeze(-1)
        memory = self.context_transformer(tokens, src_key_padding_mask=~mask)

        target = self.context_target_projector(self.context_target_layernorm(target))
        target = target + self.context_target_type_embedding.to(target)
        decoder_input = torch.cat([target[:, None], query.expand(groups, -1, -1)], dim=1)
        padding = mask.new_zeros((groups, self.num_soft_tokens + 1))
        padding[:, 0] = ~target_valid
        decoded = self.context_decoder(
            decoder_input, memory, tgt_key_padding_mask=padding, memory_key_padding_mask=~mask,
        )
        result = self.context_projector(decoded[:, 1:])
        return (result, aux) if return_aux else result

    def forward(self, input_ids=None, **kwargs):
        context = {
            key: kwargs.pop(key) for key in list(kwargs) if key.startswith(("context_", "target_"))
        }
        if not context or not self.use_context_transformer:
            return self.qwen_model(input_ids=input_ids, **kwargs)
        self._active_soft_tokens, aux = self.encode_context(**context, return_aux=True)
        try:
            outputs = self.qwen_model(input_ids=input_ids, **kwargs)
        finally:
            self._active_soft_tokens = None
        if outputs.loss is not None and "context_prob_loss" in aux:
            outputs.loss = outputs.loss + self.prob_loss_weight * aux["context_prob_loss"]
        return outputs

    def generate(self, *args, **kwargs):
        return self.qwen_model.generate(*args, **kwargs)

    def context_config(self):
        fields = (
            "context_token", "context_token_id", "use_context_transformer", "num_soft_tokens",
            "context_top_k", "context_max_length", "hidden_size", "transformer_layers",
            "transformer_heads", "transformer_ffn_ratio", "dropout", "use_context_prob_weight",
            "use_predicted_prob_weight", "enable_prob_prediction", "prob_loss_weight",
            "prob_prediction_loss", "use_target_sku_embedding", "target_fusion_mode",
            "target_decoder_layers", "use_context_image_embedding", "context_image_projector_hidden_ratio",
        )
        return {name: getattr(self, name) for name in fields}

    def _restore(self, state, include_adapter):
        prefixes = ("context_ocr_projector.", "context_image_ocr_projector.")
        keys = {name for name, _ in self.named_parameters() if name.startswith("context_")}
        if include_adapter:
            keys.update(name for name, _ in self.named_parameters() if ".lora_" in name)
        supplied = {
            name for name in state
            if (name.startswith("context_") and not name.startswith(prefixes))
            or (include_adapter and ".lora_" in name)
        }
        if supplied != keys:
            raise ValueError(f"Missing weights {keys - supplied}, unexpected weights {supplied - keys}")
        self.load_state_dict({key: state[key] for key in keys}, strict=False)

    def load_context_modules(self, checkpoint_dir, map_location="cpu"):
        path = Path(checkpoint_dir) / "context_modules.bin"
        if not path.exists():
            path = Path(checkpoint_dir) / "trainable_modules.bin"
        state = torch.load(path, map_location=map_location, weights_only=True, mmap=True)
        self._restore(state, include_adapter=False)


def load_reward(checkpoint, base, device, dtype, attn_implementation="flash_attention_2",
                baseline_lora_path=None, context_token=None):
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "context_config.json").read_text(encoding="utf-8"))
    context_token = context_token or config["context_token"]
    tokenizer_path = checkpoint if (checkpoint / "tokenizer_config.json").is_file() else base
    processor = load_processor(base, tokenizer_path=tokenizer_path)
    tokenizer = processor.tokenizer
    added = tokenizer.add_special_tokens({"additional_special_tokens": [context_token]})
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        base, dtype=dtype, attn_implementation=attn_implementation,
    )
    if added or len(tokenizer) > qwen.get_input_embeddings().num_embeddings:
        qwen.resize_token_embeddings(len(tokenizer))
    adapter = (checkpoint / "adapter_model.safetensors").is_file()
    adapter_path = checkpoint if adapter else baseline_lora_path
    qwen = PeftModel.from_pretrained(qwen, adapter_path) if adapter_path else new_adapter(qwen)
    model = ContextSoftTokenQwenWrapper(
        qwen, tokenizer, context_token=context_token, num_soft_tokens=config["num_soft_tokens"],
        context_top_k=config["context_top_k"], context_max_length=config["context_max_length"],
        transformer_layers=config["transformer_layers"], transformer_heads=config["transformer_heads"],
        transformer_ffn_ratio=config["transformer_ffn_ratio"], target_decoder_layers=config["target_decoder_layers"],
        context_image_projector_hidden_ratio=config["context_image_projector_hidden_ratio"],
        prob_loss_weight=0.0,
    )
    if adapter:
        model.load_context_modules(checkpoint)
    else:
        state = torch.load(checkpoint / "trainable_modules.bin", map_location="cpu", weights_only=True, mmap=True)
        model._restore(state, include_adapter=True)
    model.requires_grad_(False).eval().to(device=device, dtype=dtype)
    return model, tokenizer, processor
