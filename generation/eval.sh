#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS_DIR=${WEIGHTS_DIR:-"$SCRIPT_DIR/../weights"}
GRPO_DIR="$WEIGHTS_DIR/grpo_context_ar_dm_v2_full/checkpoint-150"

exec python "$SCRIPT_DIR/eval_context_zimage.py" \
    --base_qwen_model "${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}" \
    --vlm_checkpoint "$WEIGHTS_DIR/joint_flux_probe_context_top128_v2/checkpoint-15000" \
    --grpo_ar_lora_path "$GRPO_DIR" \
    --mlp_path "$GRPO_DIR/denoise_projector.bin" \
    --zimage_path "$WEIGHTS_DIR/two_stage_full_sft_dm_2/merged_zimage_for_grpo_v2" \
    --dual_te_fusion \
    --num_samples 50 --image_size 800 --num_steps 30 \
    --guidance_scale 2.0 --cfg_text_scale 0.5 --cfg_image_scale 0.8 \
    --stage1_context_top_k 128 --stage1_context_random_pool_size 128 \
    --stage1_num_soft_tokens 4 --context_seed 42 --seed 42 \
    --output_dir eval_output/generation "$@"
