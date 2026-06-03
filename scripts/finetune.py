#!/usr/bin/env python3
"""Fine-tuning script for Indonesian LLMs."""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune an LLM on Indonesian data")
    
    # Model
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-3B",
                        help="Model name or path")
    parser.add_argument("--max-length", type=int, default=2048,
                        help="Maximum sequence length")
    
    # LoRA
    parser.add_argument("--method", type=str, default="lora",
                        choices=["lora", "qlora", "full"],
                        help="Fine-tuning method")
    parser.add_argument("--lora-r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32,
                        help="LoRA alpha")
    
    # Training
    parser.add_argument("--dataset", type=str, default="indowiki",
                        help="Dataset name")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size per device")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--output-dir", type=str, default="./checkpoints",
                        help="Output directory")
    
    # Hardware
    parser.add_argument("--device-map", type=str, default="auto",
                        help="Device map for model loading")
    parser.add_argument("--bf16", action="store_true", default=True,
                        help="Use bfloat16")
    
    # Logging
    parser.add_argument("--wandb", action="store_true",
                        help="Enable W&B logging")
    parser.add_argument("--run-name", type=str, default="indo-llm-finetune",
                        help="W&B run name")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("  IndoLLM-Finetune")
    print("  ROCm-compatible Fine-tuning for Indonesian LLMs")
    print("=" * 60)
    
    # Import after argument parsing for faster --help
    import torch
    from data import IndonesianDatasetLoader
    from models import ModelConfig, ModelManager
    from train import TrainingConfig, Trainer
    
    # Detect hardware
    from models import detect_hardware
    hw = detect_hardware()
    print(f"\n🖥️  Hardware detected:")
    print(f"   GPUs: {hw['gpu_count']}")
    for name in hw["gpu_names"]:
        print(f"   - {name}")
    print(f"   Total VRAM: {hw['total_vram_gb']:.1f} GB")
    if hw["rocm_available"]:
        print(f"   ROCm: {hw.get('rocm_version', 'detected')}")
    
    # Setup model config
    model_config = ModelConfig(
        model_name=args.model,
        max_length=args.max_length,
        use_lora=args.method in ["lora", "qlora"],
        use_qlora=args.method == "qlora",
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        device_map=args.device_map,
    )
    
    # Load model
    print(f"\n📦 Loading model: {args.model}")
    manager = ModelManager(model_config)
    tokenizer = manager.load_tokenizer()
    model = manager.load_model()
    
    # Print model info
    info = manager.get_model_info(model)
    print(f"\n📊 Model info:")
    for k, v in info.items():
        print(f"   {k}: {v}")
    
    # Load dataset
    print(f"\n📚 Loading dataset: {args.dataset}")
    loader = IndonesianDatasetLoader()
    datasets = loader.load(
        args.dataset,
        tokenizer,
        max_length=args.max_length,
    )
    print(f"   Train samples: {len(datasets['train'])}")
    print(f"   Validation samples: {len(datasets['validation'])}")
    
    # Setup training config
    train_config = TrainingConfig(
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        bf16=args.bf16,
        report_to="wandb" if args.wandb else "tensorboard",
        run_name=args.run_name,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        config=train_config,
    )
    
    # Train
    print(f"\n🚀 Starting training...")
    trainer.train()
    
    print(f"\n✅ Training complete!")
    print(f"   Checkpoints saved to: {args.output_dir}")
    print(f"   Best eval loss: {trainer.best_eval_loss:.4f}")


if __name__ == "__main__":
    main()
