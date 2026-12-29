import argparse
import json
import math
import re
from itertools import islice
from pathlib import Path
from statistics import mean
from string import ascii_uppercase as LABELS

import torch
from tqdm import tqdm

from qwenvl.data_v2.data_processor import configure_processor, load_cache, read_samples
from qwenvl.train.z_context_stage1 import load_reward


def parse_args():
    parser = argparse.ArgumentParser(description="Rank candidate product images by CTR.")
    parser.add_argument("--base_model_name_or_path", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--checkpoint_path", required=True, type=Path)
    parser.add_argument("--baseline_lora_path", type=Path)
    parser.add_argument("--eval_files", required=True, help="Comma-separated JSON or JSONL files")
    parser.add_argument("--image_root", type=Path)
    parser.add_argument("--context_cache_dir", "--stage1_cached_context_embeddings_dir", required=True, type=Path)
    parser.add_argument("--output_dir", type=Path, default=Path("eval_output/ranking"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    return parser.parse_args()


def strip_explicit_context_block(prompt):
    prompt = re.sub(r"\n\n共现商品(?:偏好)?信息：.*?(?=\n\n任务：)", "", prompt, flags=re.S)
    prompt = re.sub(r"\n\n共现商品(?:偏好)?描述：.*?(?=\n\n任务：)", "", prompt, flags=re.S)
    replacements = {
        "候选商品图像和共现商品描述": "候选商品图像",
        "候选商品图像、共现商品描述": "候选商品图像",
        "候选商品图像以及共现商品描述": "候选商品图像",
        "候选商品图像和共现商品信息": "候选商品图像",
        "候选商品图像和共现商品偏好信息": "候选商品图像",
    }
    for src, dst in replacements.items():
        prompt = prompt.replace(src, dst)
    return prompt


def build_user_messages(item, root, model):
    prompt = next(t["value"] for t in item["conversations"] if t["from"] == "human")
    prompt = strip_explicit_context_block(prompt)
    if model.context_token not in prompt:
        prefix = " ".join([model.context_token] * model.num_soft_tokens)
        prompt = f"{prefix}\n{prompt}"

    images = item["image"]
    if prompt.count("<image>") != len(images):
        raise ValueError(f"Image count does not match the prompt for {item['id']}")
    paths = iter(images)
    content = []
    for part in re.split(r"(<image>)", prompt):
        if part == "<image>":
            content.append({"type": "image", "image": str((root / next(paths)).resolve())})
        elif part.strip():
            content.append({"type": "text", "text": part.strip()})
    return [{"role": "user", "content": content}]


@torch.inference_mode()
def generate_one(model, processor, item, root, args):
    messages = build_user_messages(item, root, model)
    device = model.context_query_tokens.device
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    ).to(device)
    cached = load_cache(args.context_cache_dir, item, model.context_top_k, exact_id=True)
    context = {key: value.unsqueeze(0).to(device) for key, value in cached.items()}
    if inputs.input_ids.eq(model.context_token_id).sum().item() != model.num_soft_tokens:
        raise ValueError(f"Unexpected context token count for {item['id']}")
    model._active_soft_tokens = model.encode_context(**context)
    tokenizer = processor.tokenizer
    try:
        generated_ids = model.qwen_model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    finally:
        model._active_soft_tokens = None
    new_tokens = generated_ids[:, inputs.input_ids.shape[1]:]
    return tokenizer.batch_decode(
        new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )[0].strip()


def normalize_rank_text(text):
    return (
        str(text)
        .upper()
        .replace("＞", ">")
        .replace("→", ">")
        .replace("⇒", ">")
        .replace("，", ",")
        .replace("、", ",")
        .replace(" ", "")
        .strip()
    )


def parse_ranking_text(text, n):
    valid_labels = LABELS[:n]
    normalized = normalize_rank_text(text)

    label_class = "".join(valid_labels)
    pattern = rf"[{label_class}](?:>[{label_class}])+"
    matches = re.findall(pattern, normalized)
    if matches:
        parsed_span = max(matches, key=len)
        tokens = re.findall(rf"[{label_class}]", parsed_span)
    else:
        parsed_span = normalized
        tokens = re.findall(rf"(?<![A-Z])[{label_class}](?![A-Z])", normalized)

    is_complete = sorted(tokens) == list(valid_labels)
    order = list(dict.fromkeys(tokens + list(valid_labels)))
    return order, is_complete, parsed_span


def ground_truth_from_ctr(item, n):
    ctrs = item.get("true_ctr_list")
    if not isinstance(ctrs, list) or len(ctrs) < n:
        return None
    values = []
    for idx, value in enumerate(ctrs[:n]):
        try:
            values.append((idx, float(value)))
        except (TypeError, ValueError):
            return None
    values.sort(key=lambda x: (-x[1], x[0]))
    return [LABELS[idx] for idx, _ in values]


def relevance_from_ground_truth_rank(gt_order, n):
    return {label: float(n - 1 - rank_idx) for rank_idx, label in enumerate(gt_order[:n])}


def kendall_stats(pred_order, gt_order):
    n = len(gt_order)
    if n < 2:
        return 0.0, 0.0
    pred_rank = {label: idx for idx, label in enumerate(pred_order)}
    gt_rank = {label: idx for idx, label in enumerate(gt_order)}
    discordant = 0
    concordant = 0
    labels = list(gt_order)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = labels[i], labels[j]
            gt_sign = gt_rank[a] - gt_rank[b]
            pred_sign = pred_rank[a] - pred_rank[b]
            if gt_sign * pred_sign > 0:
                concordant += 1
            elif gt_sign * pred_sign < 0:
                discordant += 1
    total_pairs = n * (n - 1) / 2
    tau = (concordant - discordant) / total_pairs
    normalized_distance = discordant / total_pairs
    return tau, normalized_distance


def ndcg_at_k(pred_order, relevance, k):
    k = min(k, len(pred_order))
    if k <= 0:
        return 0.0

    def dcg(order):
        score = 0.0
        for idx, label in enumerate(order[:k]):
            rel = float(relevance.get(label, 0.0))
            score += rel / math.log2(idx + 2)
        return score

    ideal_order = sorted(relevance.keys(), key=lambda x: (-relevance[x], x))
    ideal = dcg(ideal_order)
    if ideal <= 0:
        return 0.0
    return dcg(pred_order) / ideal



def evaluate(item, text):
    n = len(item["image"])
    pred, valid, span = parse_ranking_text(text, n)
    record = {
        "id": item["id"], "num_candidates": n, "raw_prediction": text, "parsed_span": span,
        "prediction": ">".join(pred), "valid_full_ranking": float(valid),
    }
    answer = next((t["value"] for t in item["conversations"] if t["from"] == "gpt"), None)
    if answer:
        truth, complete, _ = parse_ranking_text(answer, n)
        if not complete:
            raise ValueError(f"Invalid ground truth for {item['id']}")
    else:
        truth = ground_truth_from_ctr(item, n)
    if truth:
        tau, distance = kendall_stats(pred, truth)
        record.update(
            ground_truth=">".join(truth), exact_match_at_4=float(valid and pred == truth),
            top1_accuracy=float(pred[0] == truth[0]), kendall_tau=tau,
            normalized_kendall_distance=distance,
            ndcg=ndcg_at_k(pred, relevance_from_ground_truth_rank(truth, n), 4),
        )
    return record


def summarize_records(records):
    summary = {"num_samples": len(records)}
    if records:
        summary["valid_full_ranking_rate"] = mean(r["valid_full_ranking"] for r in records)
    labeled = [r for r in records if "ground_truth" in r]
    if labeled:
        for key in ("exact_match_at_4", "top1_accuracy", "kendall_tau", "normalized_kendall_distance", "ndcg"):
            summary[key] = mean(r[key] for r in labeled)
    return summary


def main():
    args = parse_args()
    model, _, processor = load_reward(
        args.checkpoint_path, args.base_model_name_or_path, "cuda", torch.bfloat16,
        attn_implementation=args.attn_implementation, baseline_lora_path=args.baseline_lora_path,
        context_token="<CTX>",
    )
    configure_processor(processor)
    files = [p.strip() for p in args.eval_files.split(",") if p.strip()]
    samples = read_samples(files, args.image_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with (args.output_dir / "eval_predictions.jsonl").open("w", encoding="utf-8") as output:
        for item, root in tqdm(islice(samples, args.limit)):
            text = generate_one(model, processor, item, root, args)
            record = evaluate(item, text)
            print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
            records.append(record)

    summary = summarize_records(records)
    summary["by_num_candidates"] = {
        str(n): summarize_records([r for r in records if r["num_candidates"] == n])
        for n in sorted({r["num_candidates"] for r in records})
    }
    metrics = json.dumps(summary, indent=2)
    (args.output_dir / "eval_metrics.json").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
