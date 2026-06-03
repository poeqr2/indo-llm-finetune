"""Evaluation suite for Indonesian LLM benchmarks."""

import json
import re
from dataclasses import dataclass
from typing import Optional

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, PreTrainedTokenizer


@dataclass
class EvalConfig:
    """Evaluation configuration."""
    
    benchmarks: list = None
    max_new_tokens: int = 256
    temperature: float = 0.0
    batch_size: int = 8
    
    def __post_init__(self):
        if self.benchmarks is None:
            self.benchmarks = ["indommlu", "tydiqa", "indo_sentiment"]


class IndonesianEvaluator:
    """Evaluate LLMs on Indonesian language benchmarks."""
    
    BENCHMARKS = {
        "indommlu": {
            "description": "Indonesian MMLU (Massive Multitask Language Understanding)",
            "tasks": ["general_knowledge", "science", "math", "social_sciences"],
            "type": "multiple_choice",
        },
        "tydiqa": {
            "description": "TydiQA Indonesian Question Answering",
            "tasks": ["passage_retrieval", "question_answering"],
            "type": "extractive_qa",
        },
        "indo_sentiment": {
            "description": "Indonesian Sentiment Analysis",
            "tasks": ["positive", "negative", "neutral"],
            "type": "classification",
        },
    }
    
    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer,
        config: EvalConfig,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
    
    def evaluate(self, benchmark: Optional[str] = None) -> dict:
        """Run evaluation on specified benchmark."""
        
        benchmarks = [benchmark] if benchmark else self.config.benchmarks
        results = {}
        
        for bm in benchmarks:
            if bm not in self.BENCHMARKS:
                print(f"⚠️ Unknown benchmark: {bm}")
                continue
            
            print(f"\n📊 Evaluating: {bm}")
            print(f"   {self.BENCHMARKS[bm]['description']}")
            
            # Load benchmark data
            eval_data = self._load_benchmark(bm)
            
            # Run evaluation
            if self.BENCHMARKS[bm]["type"] == "multiple_choice":
                score = self._eval_multiple_choice(eval_data)
            elif self.BENCHMARKS[bm]["type"] == "extractive_qa":
                score = self._eval_qa(eval_data)
            elif self.BENCHMARKS[bm]["type"] == "classification":
                score = self._eval_classification(eval_data)
            else:
                score = 0.0
            
            results[bm] = {
                "accuracy": score,
                "type": self.BENCHMARKS[bm]["type"],
                "num_samples": len(eval_data),
            }
            
            print(f"   Accuracy: {score:.2%}")
        
        # Calculate average
        if results:
            avg_score = sum(r["accuracy"] for r in results.values()) / len(results)
            results["average"] = avg_score
            print(f"\n📈 Average Accuracy: {avg_score:.2%}")
        
        return results
    
    def _load_benchmark(self, benchmark: str) -> list:
        """Load benchmark dataset."""
        
        # Sample data for development
        sample_data = {
            "indommlu": [
                {
                    "question": "Apa ibu kota Indonesia?",
                    "options": ["Jakarta", "Bandung", "Surabaya", "Medan"],
                    "answer": "Jakarta",
                },
                {
                    "question": "Siapa presiden pertama Indonesia?",
                    "options": ["Soekarno", "Soeharto", "Habibie", "Gus Dur"],
                    "answer": "Soekarno",
                },
                {
                    "question": "Apa simbol negara Indonesia?",
                    "options": ["Garuda", "Elang", "Singa", "Harimau"],
                    "answer": "Garuda",
                },
            ],
            "tydiqa": [
                {
                    "context": "Indonesia merdeka pada tahun 1945. Proklamasi kemerdekaan "
                               "dibacakan oleh Soekarno dan Hatta.",
                    "question": "Kapan Indonesia merdeka?",
                    "answer": "1945",
                },
            ],
            "indo_sentiment": [
                {"text": "Film ini sangat bagus dan menghibur!", "label": "positive"},
                {"text": "Pelayanan restoran ini buruk sekali.", "label": "negative"},
                {"text": "Cuaca hari ini cerah.", "label": "neutral"},
            ],
        }
        
        return sample_data.get(benchmark, [])
    
    @torch.no_grad()
    def _eval_multiple_choice(self, data: list) -> float:
        """Evaluate multiple choice questions."""
        correct = 0
        
        for item in data:
            prompt = f"Question: {item['question']}\n\nOptions:\n"
            for i, opt in enumerate(item["options"]):
                prompt += f"{chr(65+i)}. {opt}\n"
            prompt += "\nAnswer:"
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=self.config.temperature,
            )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract answer letter
            answer_match = re.search(r'\b([A-D])\b', response[-20:])
            if answer_match:
                predicted = answer_match.group(1)
                if predicted == chr(65 + item["options"].index(item["answer"])):
                    correct += 1
        
        return correct / len(data) if data else 0.0
    
    @torch.no_grad()
    def _eval_qa(self, data: list) -> float:
        """Evaluate question answering."""
        correct = 0
        
        for item in data:
            prompt = f"Context: {item['context']}\n\nQuestion: {item['question']}\n\nAnswer:"
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
            )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            predicted = response.split("Answer:")[-1].strip()
            
            if item["answer"].lower() in predicted.lower():
                correct += 1
        
        return correct / len(data) if data else 0.0
    
    @torch.no_grad()
    def _eval_classification(self, data: list) -> float:
        """Evaluate text classification."""
        correct = 0
        
        for item in data:
            prompt = f"Classify the sentiment of the following text as positive, negative, or neutral:\n\n"
            prompt += f"Text: {item['text']}\n\nSentiment:"
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=self.config.temperature,
            )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            predicted = response.split("Sentiment:")[-1].strip().lower()
            
            if item["label"] in predicted:
                correct += 1
        
        return correct / len(data) if data else 0.0


def generate_report(results: dict, model_name: str) -> str:
    """Generate evaluation report."""
    
    report = f"# Evaluation Report\n\n"
    report += f"**Model:** {model_name}\n\n"
    report += "## Results\n\n"
    report += "| Benchmark | Accuracy | Samples |\n"
    report += "|-----------|----------|---------|\n"
    
    for bm, data in results.items():
        if bm == "average":
            continue
        report += f"| {bm} | {data['accuracy']:.2%} | {data['num_samples']} |\n"
    
    if "average" in results:
        report += f"\n**Average Accuracy:** {results['average']:.2%}\n"
    
    return report
