"""Model utilities for loading and configuring LLMs."""

import os
from dataclasses import dataclass, field
from typing import Optional

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)


@dataclass
class ModelConfig:
    """Configuration for model loading."""
    
    model_name: str = "meta-llama/Llama-3.2-3B"
    max_length: int = 2048
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    use_qlora: bool = False
    quantization_bits: int = 4
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    trust_remote_code: bool = True


class ModelManager:
    """Manage model loading and configuration."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self._setup_device()
    
    def _setup_device(self):
        """Setup device based on available hardware."""
        if torch.cuda.is_available():
            self.device = "cuda"
            # Check if ROCm
            if hasattr(torch.version, "hip") and torch.version.hip is not None:
                self.device_type = "rocm"
                print(f"🔴 Using AMD ROCm GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device_type = "cuda"
                print(f"🟢 Using NVIDIA GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = "cpu"
            self.device_type = "cpu"
            print("⚠️ No GPU detected, using CPU")
    
    def load_tokenizer(self) -> PreTrainedTokenizer:
        """Load tokenizer."""
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code,
            padding_side="right",
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        return tokenizer
    
    def load_model(self) -> PreTrainedModel:
        """Load model with optional quantization and LoRA."""
        
        # Quantization config
        bnb_config = None
        if self.config.use_qlora:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=getattr(torch, self.config.torch_dtype),
                bnb_4bit_use_double_quant=True,
            )
        
        # Load model
        print(f"📦 Loading model: {self.config.model_name}")
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            quantization_config=bnb_config,
            device_map=self.config.device_map,
            torch_dtype=getattr(torch, self.config.torch_dtype),
            trust_remote_code=self.config.trust_remote_code,
        )
        
        # Prepare for QLoRA
        if self.config.use_qlora:
            model = prepare_model_for_kbit_training(model)
        
        # Apply LoRA
        if self.config.use_lora or self.config.use_qlora:
            lora_config = LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self.config.lora_target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        
        return model
    
    def get_model_info(self, model: PreTrainedModel) -> dict:
        """Get model information."""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            "model_name": self.config.model_name,
            "device": self.device,
            "device_type": self.device_type,
            "total_parameters": f"{total_params / 1e6:.1f}M",
            "trainable_parameters": f"{trainable_params / 1e6:.1f}M",
            "trainable_ratio": f"{100 * trainable_params / total_params:.2f}%",
            "dtype": self.config.torch_dtype,
            "quantized": self.config.use_qlora,
            "lora_enabled": self.config.use_lora or self.config.use_qlora,
        }


def detect_hardware() -> dict:
    """Detect available hardware and capabilities."""
    info = {
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": [],
        "total_vram_gb": 0,
        "rocm_available": False,
    }
    
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_mem = torch.cuda.get_device_properties(i).total_mem / (1024**3)
            info["gpu_names"].append(gpu_name)
            info["total_vram_gb"] += gpu_mem
        
        # Check ROCm
        if hasattr(torch.version, "hip") and torch.version.hip is not None:
            info["rocm_available"] = True
            info["rocm_version"] = torch.version.hip
    
    return info
