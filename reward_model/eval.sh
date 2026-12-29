#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS_DIR=${WEIGHTS_DIR:-"$SCRIPT_DIR/../weights"}

exec python "$SCRIPT_DIR/eval.py" \
    --base_model_name_or_path "${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}" \
    --baseline_lora_path "$WEIGHTS_DIR/reward_img_base/checkpoint-10155" \
    --checkpoint_path "$WEIGHTS_DIR/ablation_top128_rd128_exp8_prob_w05/checkpoint-12525" \
    --attn_implementation flash_attention_2 --max_new_tokens 16 \
    --output_dir eval_output/ranking "$@"
