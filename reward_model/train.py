import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import Qwen3VLForConditionalGeneration, Trainer, TrainingArguments, set_seed

from qwenvl.data_v2.data_processor import Collator, RankingDataset, configure_processor
from qwenvl.train.z_context_stage1 import ContextSoftTokenQwenWrapper, load_processor, new_adapter


CONTEXT_TOKEN = "'<CTX>'"


def enable_packed_attention():
    from flash_attn import flash_attn_varlen_func
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen

    def packed_mask(config, input_embeds, attention_mask, *args, **kwargs):
        return attention_mask

    def attention(self, hidden_states, position_embeddings, attention_mask, *args, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        query = self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        value = self.v_proj(hidden_states).view(shape)
        query, key = qwen.apply_rotary_pos_emb(query, key, *position_embeddings)
        lengths = attention_mask
        max_len = lengths.diff().max().item()
        output = flash_attn_varlen_func(
            query.transpose(1, 2)[0].to(value), key.transpose(1, 2)[0].to(value), value[0],
            lengths, lengths, max_len, max_len, causal=True,
        )
        return self.o_proj(output.reshape_as(hidden_states)), None

    qwen.create_causal_mask = packed_mask
    qwen.Qwen3VLTextAttention.forward = attention


class RankingTrainer(Trainer):
    def _save(self, output_dir=None, state_dict=None):
        output = Path(output_dir or self.args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        model = self.accelerator.unwrap_model(self.model)
        if isinstance(model, ContextSoftTokenQwenWrapper):
            state = {
                name: param.detach().cpu()
                for name, param in model.named_parameters() if name.startswith("context_")
            }
            torch.save(state, output / "context_modules.bin")
            with (output / "context_config.json").open("w", encoding="utf-8") as stream:
                json.dump(model.context_config(), stream, indent=2)
            model = model.qwen_model
        model.save_pretrained(output, safe_serialization=True, save_embedding_layers=False)
        self.processing_class.save_pretrained(output)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["ar", "image-reward", "context-reward"])
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--annotations", nargs="+", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--cache-dir")
    parser.add_argument("--image-adapter")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=float, default=15)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attention", choices=["flash_attention_2", "sdpa"], default="flash_attention_2")
    args = parser.parse_args()
    if args.task != "image-reward" and not args.cache_dir:
        parser.error("--cache-dir is required for the selected task")
    if args.task == "context-reward" and not args.image_adapter:
        parser.error("--image-adapter is required for context-reward")
    return args


def main():
    args = parse_args()
    context = args.task != "image-reward"
    packed = args.attention == "flash_attention_2"
    batch_sizes = {"ar": 32, "image-reward": 128, "context-reward": 64}
    options = TrainingArguments(
        output_dir=args.output_dir, seed=args.seed, bf16=True,
        per_device_train_batch_size=args.batch_size or batch_sizes[args.task],
        gradient_accumulation_steps=args.accumulation or (8 if args.task == "ar" else 4),
        gradient_checkpointing=args.task != "ar",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=args.task == "ar",
        learning_rate=args.learning_rate or (2e-5 if context else 1e-5),
        optim="adamw_torch", warmup_ratio=0.03, lr_scheduler_type="cosine",
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        dataloader_num_workers=args.workers, remove_unused_columns=False,
        save_steps=args.save_steps, save_total_limit=10, save_only_model=True,
        logging_steps=1, report_to="none",
    )
    set_seed(args.seed)
    processor = load_processor(args.model, CONTEXT_TOKEN if context else None)
    configure_processor(processor)
    processor.tokenizer.model_max_length = 8192
    dataset = RankingDataset(
        processor, args.annotations, args.data_root, args.cache_dir if context else None, CONTEXT_TOKEN, 128,
    )
    if packed:
        enable_packed_attention()
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attention,
    )
    if context:
        qwen.resize_token_embeddings(len(processor.tokenizer))
    qwen.config.use_cache = False
    if args.task == "context-reward":
        model = PeftModel.from_pretrained(qwen, args.image_adapter, is_trainable=True)
    else:
        model = new_adapter(qwen)
    if context:
        model = ContextSoftTokenQwenWrapper(
            model, processor.tokenizer, context_token=CONTEXT_TOKEN, freeze_qwen=False,
        )
    trainer = RankingTrainer(
        model=model, args=options, train_dataset=dataset, processing_class=processor.tokenizer,
        data_collator=Collator(processor, packed),
    )
    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    main()
