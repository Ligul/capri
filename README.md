# Capri - Training Repo

[![Hugging Face](https://img.shields.io/badge/HuggingFace-Ligul%2Fcapri-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/Ligul/capri)

Training code for [Capri](https://huggingface.co/Ligul/capri), a compact image captioning model designed for high-throughput, plain-language descriptions.
It supports two inference paths: direct image input or precomputed SigLIP2 pooled embeddings.

The project started from a practical pipeline constraint: existing captioning models were either too slow or too weak for reliable image understanding. That constraint sparked the idea for Capri: since SigLIP embeddings were already computed upstream, why not pair them with a small LLM decoder and get both strong visual representations and fast text generation?

The name comes from the small Italian island of Capri and also hints at the goal of the project: a small CAPtioner with Rapid Inference.

## Architecture

| Component | Details |
|-----------|---------|
| Vision encoder | `google/siglip2-base-patch16-224` (pooled embeddings) |
| Projector | MLP `768 → 3072 → 896` |
| Decoder | `Qwen/Qwen2.5-0.5B` |
| Adaptation | LoRA on `q_proj` and `v_proj` |

## Training

Run the notebooks in order:

| Step | Notebook | Description |
|------|----------|-------------|
| 0 | `notebooks/0_prepare_embeddings.ipynb` | Extract and cache SigLIP2 pooled embeddings from COCO images |
| 1 | `notebooks/1_mlp_training.ipynb` | Train the MLP projector on frozen embeddings |
| 2 | `notebooks/2_lora_training.ipynb` | Fine-tune the full model end-to-end with LoRA |
| 3 | `notebooks/3_export_hf_package.ipynb` | Export weights and config as a HuggingFace-compatible package |

## Setup

```bash
bash install.sh
```

Or install dependencies manually:

```bash
pip install -r requirements.txt
```

## Attribution

Trained on captions from the [COCO 2017](https://cocodataset.org/) dataset.

- Annotations © COCO Consortium, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Images sourced from Flickr under their respective licenses; the dataset as a whole is not cleared for unrestricted commercial use

> Lin, T.-Y., et al. "Microsoft COCO: Common Objects in Context." ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)

Built on top of:
- [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) - Apache 2.0
- [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) - Apache 2.0

## License

Apache 2.0 - see [LICENSE](LICENSE).
