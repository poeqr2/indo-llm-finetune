"""Dataset loaders for Indonesian language corpora."""

import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizer


class IndonesianDatasetLoader:
    """Loader for Indonesian language datasets."""
    
    AVAILABLE_DATASETS = {
        "indowiki": {
            "description": "Indonesian Wikipedia articles",
            "size": "~3.2M articles",
            "source": "IndoWikipedia dump",
            "type": "causal_lm",
        },
        "lcsent": {
            "description": "Indonesian sentiment analysis corpus",
            "size": "~12K sentences",
            "source": "LC-SET",
            "type": "classification",
        },
        "tydiqa_id": {
            "description": "Indonesian question answering",
            "size": "~15K examples",
            "source": "TydiQA",
            "type": "question_answering",
        },
        "indonews": {
            "description": "Indonesian news articles",
            "size": "~500K articles",
            "source": "Various Indonesian news outlets",
            "type": "causal_lm",
        },
        "indo_alpaca": {
            "description": "Indonesian instruction-following dataset",
            "size": "~50K instructions",
            "source": "Translated Alpaca + native Indonesian",
            "type": "instruction",
        },
    }
    
    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = Path(cache_dir or os.getenv("INDO_DATA_CACHE", "~/.cache/indo-llm"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def list_datasets(self) -> dict:
        """List all available datasets."""
        return self.AVAILABLE_DATASETS
    
    def load(
        self,
        dataset_name: str,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 2048,
        split: str = "train",
        validation_split: float = 0.05,
    ) -> DatasetDict:
        """Load and preprocess a dataset."""
        
        if dataset_name not in self.AVAILABLE_DATASETS:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Available: {list(self.AVAILABLE_DATASETS.keys())}"
            )
        
        ds_info = self.AVAILABLE_DATASETS[dataset_name]
        
        # Try loading from HuggingFace first
        try:
            dataset = self._load_from_hf(dataset_name, split)
        except Exception:
            # Fall back to local loading
            dataset = self._load_local(dataset_name, split)
        
        # Tokenize
        dataset = dataset.map(
            lambda examples: self._tokenize(examples, tokenizer, max_length, ds_info["type"]),
            batched=True,
            remove_columns=dataset.column_names,
            num_proc=4,
        )
        
        # Split train/validation
        if validation_split > 0 and split == "train":
            split_dataset = dataset.train_test_split(test_size=validation_split, seed=42)
            return DatasetDict({
                "train": split_dataset["train"],
                "validation": split_dataset["test"],
            })
        
        return DatasetDict({"train": dataset})
    
    def _load_from_hf(self, dataset_name: str, split: str) -> Dataset:
        """Load dataset from HuggingFace Hub."""
        hf_mapping = {
            "indowiki": "indonlp/indowiki",
            "lcsent": "indonlp/lcsent",
            "tydiqa_id": "tydiqa",
            "indo_alpaca": "indonlp/indonesian-alpaca",
        }
        
        hf_name = hf_mapping.get(dataset_name)
        if not hf_name:
            raise ValueError(f"No HuggingFace mapping for {dataset_name}")
        
        return load_dataset(hf_name, split=split, trust_remote_code=True)
    
    def _load_local(self, dataset_name: str, split: str) -> Dataset:
        """Load dataset from local cache."""
        local_path = self.cache_dir / dataset_name / f"{split}.jsonl"
        
        if not local_path.exists():
            # Create a sample dataset for development
            return self._create_sample_dataset(dataset_name)
        
        data = []
        with open(local_path) as f:
            for line in f:
                data.append(json.loads(line))
        
        return Dataset.from_list(data)
    
    def _create_sample_dataset(self, dataset_name: str) -> Dataset:
        """Create a sample dataset for development/testing."""
        
        sample_data = {
            "indowiki": [
                {"text": "Indonesia adalah negara kepulauan terbesar di dunia. "
                         "Negara ini terdiri dari 17.000 pulau dengan populasi lebih dari 270 juta jiwa. "
                         "Indonesia memiliki keberagaman budaya yang sangat kaya."},
                {"text": "Jakarta adalah ibu kota Indonesia dan kota terbesar di negara ini. "
                         "Kota ini menjadi pusat pemerintahan, bisnis, dan kebudayaan Indonesia. "
                         "Jakarta memiliki populasi lebih dari 10 juta jiwa."},
                {"text": "Bahasa Indonesia adalah bahasa resmi negara Indonesia. "
                         "Bahasa ini digunakan dalam pendidikan, pemerintahan, dan media massa. "
                         "Indonesia memiliki ratusan bahasa daerah."},
            ],
            "indo_alpaca": [
                {"instruction": "Jelaskan apa itu blockchain dalam bahasa Indonesia yang sederhana.",
                 "input": "",
                 "output": "Blockchain adalah buku besar digital yang mencatat semua transaksi "
                           "secara terbuka dan transparan. Setiap data tersimpan dalam blok-blok "
                           "yang saling terhubung dan tidak bisa diubah."},
                {"instruction": "Buatlah resep nasi goreng sederhana.",
                 "input": "",
                 "output": "Bahan: 1 piring nasi, 2 butir telur, 3 siung bawang putih, "
                           "1 sdm kecap manis, garam secukupnya.\n\n"
                           "Cara membuat:\n"
                           "1. Panaskan minyak di wajan\n"
                           "2. Tumis bawang putih hingga harum\n"
                           "3. Masukkan telur, orak-arik\n"
                           "4. Tambahkan nasi, aduk rata\n"
                           "5. Beri kecap manis dan garam\n"
                           "6. Aduk hingga matang dan sajikan"},
            ],
        }
        
        data = sample_data.get(dataset_name, sample_data["indowiki"])
        return Dataset.from_list(data)
    
    def _tokenize(self, examples, tokenizer, max_length, task_type):
        """Tokenize examples based on task type."""
        
        if task_type == "instruction":
            texts = []
            for inst, inp, out in zip(
                examples["instruction"],
                examples.get("input", [""] * len(examples["instruction"])),
                examples["output"],
            ):
                if inp:
                    text = f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Response:\n{out}"
                else:
                    text = f"### Instruction:\n{inst}\n\n### Response:\n{out}"
                texts.append(text)
        else:
            texts = examples.get("text", examples.get("content", []))
        
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
