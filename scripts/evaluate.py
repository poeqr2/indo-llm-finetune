#!/usr/bin/env python3
"""Evaluation script for Indonesian LLM benchmarks."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LLM on Indonesian benchmarks")
    
    parser.add_argument("--model", type=str, required=True,
                        help="Model name or path to checkpoint")
    parser.add_argument("--benchmark", type=str, default=None,
                        help="Specific benchmark to run (default: all)")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="Max tokens to generate")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--output", type=str, default="eval_results.json",
                        help="Output file for results")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("  IndoLLM Evaluation Suite")
    print("=" * 60)
    
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval import IndonesianEvaluator, EvalConfig, generate_report
    
    # Load model
    print(f"\n📦 Loading model: {args.model}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    
    # Setup evaluator
    eval_config = EvalConfig(
        benchmarks=[args.benchmark] if args.benchmark else None,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    
    evaluator = IndonesianEvaluator(model, tokenizer, eval_config)
    
    # Run evaluation
    print(f"\n📊 Running evaluation...")
    results = evaluator.evaluate(args.benchmark)
    
    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Results saved to: {args.output}")
    
    # Generate report
    report = generate_report(results, args.model)
    report_path = Path(args.output).with_suffix(".md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"📄 Report saved to: {report_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(report)


if __name__ == "__main__":
    main()
