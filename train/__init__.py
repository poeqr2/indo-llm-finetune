"""Training utilities and loops."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizer,
    get_linear_schedule_with_warmup,
)
from peft import PeftModel


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    output_dir: str = "./checkpoints"
    num_epochs: int = 3
    batch_size: int = 16
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    fp16: bool = False
    bf16: bool = True
    dataloader_num_workers: int = 4
    report_to: str = "wandb"
    run_name: str = "indo-llm-finetune"
    seed: int = 42


class Trainer:
    """Custom trainer for fine-tuning."""
    
    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer,
        train_dataset,
        eval_dataset,
        config: TrainingConfig,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.config = config
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        
        # Setup scheduler
        num_training_steps = (
            len(train_dataset) // config.batch_size * config.num_epochs
        )
        num_warmup_steps = int(num_training_steps * config.warmup_ratio)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
        
        # Setup data loader
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.dataloader_num_workers,
        )
        
        self.eval_loader = DataLoader(
            eval_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.dataloader_num_workers,
        )
        
        # Create output dir
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.global_step = 0
        self.best_eval_loss = float("inf")
    
    def train(self):
        """Run training loop."""
        print(f"🚀 Starting training for {self.config.num_epochs} epochs")
        print(f"   Dataset size: {len(self.train_dataset)}")
        print(f"   Batch size: {self.config.batch_size}")
        print(f"   Learning rate: {self.config.learning_rate}")
        
        for epoch in range(self.config.num_epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            print(f"{'='*50}")
            
            # Train
            train_loss = self._train_epoch(epoch)
            
            # Evaluate
            eval_loss = self._evaluate()
            
            # Save if best
            if eval_loss < self.best_eval_loss:
                self.best_eval_loss = eval_loss
                self._save_checkpoint("best")
                print(f"✅ New best model saved (eval loss: {eval_loss:.4f})")
            
            # Save epoch checkpoint
            self._save_checkpoint(f"epoch_{epoch + 1}")
            
            print(f"Epoch {epoch + 1} complete:")
            print(f"  Train loss: {train_loss:.4f}")
            print(f"  Eval loss: {eval_loss:.4f}")
    
    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        start_time = time.time()
        
        for step, batch in enumerate(self.train_loader):
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = input_ids.clone()
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            
            loss = outputs.loss / self.config.gradient_accumulation_steps
            loss.backward()
            
            total_loss += loss.item() * self.config.gradient_accumulation_steps
            
            # Gradient accumulation
            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1
                
                # Logging
                if self.global_step % self.config.logging_steps == 0:
                    avg_loss = total_loss / (step + 1)
                    elapsed = time.time() - start_time
                    print(
                        f"  Step {self.global_step} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {self.scheduler.get_last_lr()[0]:.2e} | "
                        f"Time: {elapsed:.1f}s"
                    )
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def _evaluate(self) -> float:
        """Evaluate model."""
        self.model.eval()
        total_loss = 0
        
        for batch in self.eval_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = input_ids.clone()
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            
            total_loss += outputs.loss.item()
        
        return total_loss / len(self.eval_loader)
    
    def _save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.config.output_dir) / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        if isinstance(self.model, PeftModel):
            self.model.save_pretrained(checkpoint_dir)
        else:
            self.model.save_pretrained(checkpoint_dir)
        
        # Save tokenizer
        self.tokenizer.save_pretrained(checkpoint_dir)
        
        # Save training state
        state = {
            "global_step": self.global_step,
            "best_eval_loss": self.best_eval_loss,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        }
        torch.save(state, checkpoint_dir / "training_state.pt")
        
        # Save config
        with open(checkpoint_dir / "config.json", "w") as f:
            json.dump({
                "output_dir": self.config.output_dir,
                "num_epochs": self.config.num_epochs,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
            }, f, indent=2)
