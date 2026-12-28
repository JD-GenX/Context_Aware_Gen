import argparse
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import Trainer, TrainingArguments, set_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "generation"), str(ROOT / "reward_model")]

from rollout import Products, Rollout


class PlanningPolicy(nn.Module):
    def __init__(self, planner, beta):
        super().__init__()
        self.ctx_vlm = planner
        self.config = planner.qwen_model.config
        self.beta = beta

    def get_input_embeddings(self):
        return self.ctx_vlm.get_input_embeddings()

    @property
    def is_gradient_checkpointing(self):
        return self.ctx_vlm.qwen_model.is_gradient_checkpointing

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.ctx_vlm.qwen_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )

    def forward(self, input_ids, attention_mask, advantages):
        outputs = self.ctx_vlm.qwen_model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
        )
        logits = outputs.logits[:, :-1]
        labels = input_ids[:, 1:, None]
        mask = attention_mask[:, 1:].float()
        log_probs = logits.log_softmax(-1).gather(-1, labels).squeeze(-1)
        mean_log_prob = (log_probs * mask).sum(1) / mask.sum(1).clamp_min(1)
        policy_loss = -mean_log_prob * advantages.detach()
        return (policy_loss - self.beta * mean_log_prob).mean()


def build_policy(planner, beta):
    policy = PlanningPolicy(planner, beta)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    adapter = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=targets
    )
    return get_peft_model(policy, adapter)


def single_product(groups):
    group, = groups
    return group


class ContextTrainer(Trainer):
    def __init__(self, rollout, **kwargs):
        super().__init__(**kwargs)
        self.rollout = rollout
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        trajectories = self.rollout(**inputs)
        loss = model(**trajectories)
        return (loss, trajectories) if return_outputs else loss

    def _save(self, output_dir=None, state_dict=None):
        path = Path(output_dir or self.args.output_dir)
        self.model.save_pretrained(path, save_embedding_layers=False)
        torch.save(self.rollout.projector.state_dict(), path / "denoise_projector.bin")


def parse_args():
    parser = argparse.ArgumentParser(description="Optimize the planning CCS with four ranked images.")
    parser.add_argument("--base", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--ar", required=True, help="Stage 1 planning CCS checkpoint")
    parser.add_argument("--ranking", required=True, help="Ranking CCS checkpoint (the original run used checkpoint-6000)")
    parser.add_argument("--dm", required=True, help="Path to merged_zimage_for_grpo_v2")
    parser.add_argument("--projector", required=True, help="Stage 2 denoise_projector.bin")
    parser.add_argument("--data", required=True, help="Product training JSON")
    parser.add_argument("--image-root", help="Base directory for relative image paths")
    parser.add_argument("--cache", required=True, help="Context embedding cache directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", help="Training checkpoint with optimizer and scheduler state")
    parser.add_argument("--attention", choices=("flash_attention_2", "sdpa"), default="flash_attention_2")
    parser.add_argument("--denoising-steps", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    training = TrainingArguments(
        output_dir=args.output, per_device_train_batch_size=1,
        gradient_accumulation_steps=args.accumulation, learning_rate=args.learning_rate,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        save_steps=args.save_steps, logging_steps=5, seed=args.seed,
        bf16=True, optim="adamw_torch", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, dataloader_num_workers=args.workers,
        remove_unused_columns=False, report_to="none",
    )
    set_seed(args.seed)
    data = Products(args.data, args.image_root)
    rollout = Rollout(args, training.device)
    trainer = ContextTrainer(
        rollout=rollout, model=build_policy(rollout.planner, args.beta),
        train_dataset=data, data_collator=single_product, args=training,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model()


if __name__ == "__main__":
    main()
