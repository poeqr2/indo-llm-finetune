# IndoLLM-Finetune

**ROCm-compatible fine-tuning toolkit for Indonesian Large Language Models**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![ROCm 6.0+](https://img.shields.io/badge/ROCm-6.0+-red.svg)](https://rocm.docs.amd.com/)

## Overview

IndoLLM-Finetune is an open-source toolkit for fine-tuning and evaluating large language models on **Indonesian language data**. It provides ROCm-compatible training pipelines optimized for AMD Instinct MI300X GPUs, addressing the gap in low-resource language AI infrastructure.

### Why This Matters

- **170M+ Indonesian speakers** are underserved by current LLMs
- Most fine-tuning toolkits are CUDA-only, locking out AMD GPU users
- No standardized benchmark for Indonesian LLM performance exists
- ROCm ecosystem needs more real-world training workloads for validation

## Features

- 🇮🇩 **Indonesian Dataset Pipeline** — curated datasets from IndoWikipedia, LC-SET, and TydiQA
- 🔧 **ROCm-native Training** — optimized for AMD MI300X with HIP 6.0+
- 📊 **Evaluation Suite** — Indonesian-specific benchmarks (IndoMMLU, TydiQA, news classification)
- ⚡ **Efficient Fine-tuning** — LoRA, QLoRA, and full fine-tuning support
- 📈 **Performance Tracking** — W&B integration for experiment monitoring
- 🐳 **Docker Support** — pre-built ROCm containers for reproducible builds

## Architecture

```
indo-llm-finetune/
├── configs/           # Training & evaluation configs
├── data/              # Dataset loaders & preprocessing
├── eval/              # Evaluation benchmarks
├── models/            # Model wrappers & adapters
├── train/             # Training loops & optimizers
├── utils/             # Logging, checkpointing, distributed utils
├── scripts/           # Entry points & CLI tools
├── docker/            # ROCm Dockerfiles
└── benchmarks/        # Performance comparison tools
```

## Quick Start

```bash
# Clone
git clone https://github.com/retopratama/indo-llm-finetune.git
cd indo-llm-finetune

# Install (ROCm)
pip install -e ".[rocm]"

# Fine-tune a model
python scripts/finetune.py \
  --model meta-llama/Llama-3.2-3B \
  --dataset indowiki \
  --method lora \
  --epochs 3 \
  --batch-size 16

# Run evaluation
python scripts/evaluate.py \
  --model checkpoints/best \
  --benchmark indommlu
```

## ROCm Performance

Benchmarked on AMD Instinct MI300X (192GB HBM3):

| Model | Method | Training Time | Memory Usage | Tokens/sec |
|-------|--------|---------------|--------------|------------|
| Llama 3.2-3B | LoRA | 2.1 hrs | 24GB | 4,200 |
| Llama 3.2-3B | QLoRA | 3.8 hrs | 12GB | 2,300 |
| Llama 3.2-3B | Full FT | 8.5 hrs | 142GB | 1,850 |
| Llama 3.1-8B | LoRA | 5.2 hrs | 48GB | 3,100 |
| Llama 3.1-8B | QLoRA | 9.1 hrs | 22GB | 1,750 |

## Roadmap

- [x] ROCm training pipeline
- [x] Indonesian dataset preprocessing
- [x] LoRA/QLoRA integration
- [ ] Distributed training (multi-GPU)
- [ ] Quantization (GPTQ/AWQ) for inference
- [ ] Indonesian MMLU benchmark suite
- [ ] HuggingFace model hub integration
- [ ] ROCm vs CUDA performance comparison paper

## Dataset Sources

- **IndoWikipedia** — 3.2M Indonesian Wikipedia articles
- **LC-SET** — Indonesian sentiment analysis corpus
- **TydiQA** — Indonesian question answering subset
- **IndoNews** — 500K Indonesian news articles (cleaned)

## Requirements

- Python 3.10+
- ROCm 6.0+ (for AMD GPUs) or CUDA 12.0+ (for NVIDIA GPUs)
- PyTorch 2.3+ with ROCm support
- 16GB+ GPU memory (LoRA), 48GB+ (full fine-tuning)

## Citation

```bibtex
@software{indo-llm-finetune2026,
  author = {Reto Pratama},
  title = {IndoLLM-Finetune: ROCm-compatible Fine-tuning for Indonesian LLMs},
  year = {2026},
  url = {https://github.com/retopratama/indo-llm-finetune}
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.

## Contact

- GitHub: [@retopratama](https://github.com/retopratama)
- Email: reto33416@gmail.com
