# The Company You Keep: Modeling Product Context for Search Advertising Image Generation

**AAAI 2027** · [arXiv:2612.44931](https://arxiv.org/pdf/2612.44931)

Context uses the products historically shown alongside a target product in search results to guide **ad image generation** and **click-through rate (CTR) ranking**.

<p align="center">
  <a href="https://arxiv.org/pdf/2612.44931"><img src="assets/nav/paper.svg" alt="Paper (PDF)"></a>
  <a href="https://github.com/JD-GenX/Context_Aware_Gen"><img src="assets/nav/code.svg" alt="Code"></a>
  <a href="https://huggingface.co/WendellH/Context_Aware_Gen/tree/main"><img src="assets/nav/weights.svg" alt="Model weights"></a>
  <a href="#citation"><img src="assets/nav/citation.svg" alt="Citation"></a>
  <br>
  <a href="#environment"><img src="assets/nav/environment.svg" alt="Environment"></a>
  <a href="#download"><img src="assets/nav/download.svg" alt="Download"></a>
  <a href="#inputs"><img src="assets/nav/inputs.svg" alt="Inputs"></a>
  <a href="#image-generation"><img src="assets/nav/generation.svg" alt="Image generation"></a>
  <a href="#ctr-ranking"><img src="assets/nav/ranking.svg" alt="CTR ranking"></a>
  <a href="#outputs"><img src="assets/nav/outputs.svg" alt="Outputs"></a>
</p>

![The Context Modeling Module and the planning and ranking tasks of the Context Comparative Strategist](assets/method.png)

**Figure 2.** The **Context Modeling Module (CMM)** extracts target-specific competitive features. The **Context Comparative Strategist (CCS)** uses these features to plan an ad image or rank candidate ads for the same product.

## Environment

```bash
git clone https://github.com/JD-GenX/Context_Aware_Gen.git
cd Context_Aware_Gen
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Download

```bash
hf download WendellH/Context_Aware_Gen --local-dir weights
```

Both tasks use [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct). Set `BASE_MODEL` to a local Qwen directory and `WEIGHTS_DIR` to the Context weights directory to override the defaults.

| Component | Path under `weights/` |
| --- | --- |
| CMM and Planning CCS | `joint_flux_probe_context_top128_v2/checkpoint-15000` |
| GRPO adapter and diffusion projector | `grpo_context_ar_dm_v2_full/checkpoint-150` |
| Z-Image diffusion decoder | `two_stage_full_sft_dm_2/merged_zimage_for_grpo_v2` |
| Ranking CCS base adapter | `reward_img_base/checkpoint-10155` |
| CMM and Ranking CCS | `ablation_top128_rd128_exp8_prob_w05/checkpoint-12525` |

## Inputs

Prepare two JSON arrays. Image paths are relative to the JSON file.

- `data/products.json` pairs a transparent target product image (`image`) with its textual attributes and selling points.
- `data/ranking.json` groups candidate ad images for one target product under a unique `id`. The order of paths in `image` assigns the labels A, B, C and so on.

In `conversations`, the first `human` turn contains one `<image>` placeholder per image. The context encoder uses the target attributes in `sku_des` and the co-displayed products’ ad images and descriptions in `parse_image` and `parse_des`.

```bash
python reward_model/extract_context_embeddings.py \
    --model "${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}" \
    --annotations data/products.json data/ranking.json \
    --cache-dir data/embed_cache
```

## Image generation

**Planning CCS** selects the in-image text and describes the background. The diffusion decoder renders the ad image from the projected hidden states of the semantic plan, the in-image text and the target product image.

```bash
bash generation/eval.sh --data_json data/products.json --context_cache_dir data/embed_cache
```

## CTR ranking

**Ranking CCS** orders candidate ad images by predicted CTR, from highest to lowest. For example, `B>D>A>C` places image B first.

```bash
bash reward_model/eval.sh --eval_files data/ranking.json --context_cache_dir data/embed_cache
```

## Outputs

| Path | Contents |
| --- | --- |
| `eval_output/generation/generated/` | Ad images (`.png`) and their semantic plans (`.txt`) |
| `eval_output/ranking/eval_predictions.jsonl` | Predicted CTR ranking for each candidate set |
| `eval_output/ranking/eval_metrics.json` | Ranking metrics, including Rank-1 accuracy, Kendall’s τ and nDCG for labeled sets |

## Citation

```bibtex
@misc{huang2026companykeepmodelingproduct,
  title         = {The Company You Keep: Modeling Product Context for Search Advertising Image Generation},
  author        = {Wenhong Huang and Weizhen Wang and Wei Feng and Ke Cao and
                   Shen Zhang and Lu Wang and Haohan Wang and Jiahao Fan and
                   Yexing Xu and Ao Ma and Zheng Zhang and Jingjing Lv and
                   Changping Peng and Fangjun Huang},
  year          = {2026},
  eprint        = {2612.44931},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.44931}
}
```

## Copyright & Licensing

© JD.COM. All rights reserved. The datasets and code provided in this repository are licensed exclusively for academic research purposes. Commercial use, reproduction, or distribution requires express written permission from JD.COM. Unauthorized commercial use constitutes a violation of these terms and is strictly prohibited.
