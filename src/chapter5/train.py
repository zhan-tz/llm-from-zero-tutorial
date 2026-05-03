"""
Complete Training Script
========================

Full training loop with optimizations for GPT-2.
"""

import os
import sys
import time
import math
import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from chapter3.model import GPT, create_gpt2_small
from chapter4.dataset import TinyStoriesDataset, get_dataloader
from chapter5.lr_schedule import get_lr_schedule


class TrainerConfig:
    """Training configuration."""

    def __init__(
        self,
        # Data
        data_dir="data/processed",
        block_size=512,
        # Model
        model_type="gpt2-small",
        # Training
        batch_size=8,
        gradient_accumulation_steps=4,
        max_steps=1000,
        learning_rate=3e-4,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.95,
        grad_clip=1.0,
        # LR schedule
        warmup_steps=100,
        min_lr=3e-5,
        decay_lr=True,
        # Evaluation
        eval_interval=100,
        eval_iters=10,
        log_interval=10,
        # Checkpoints
        checkpoint_dir="checkpoints",
        save_interval=500,
        # Misc
        device="auto",
        dtype="float32",
        seed=42,
    ):
        self.data_dir = data_dir
        self.block_size = block_size
        self.model_type = model_type

        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.grad_clip = grad_clip

        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.decay_lr = decay_lr

        self.eval_interval = eval_interval
        self.eval_iters = eval_iters
        self.log_interval = log_interval

        self.checkpoint_dir = checkpoint_dir
        self.save_interval = save_interval

        self.device = device
        self.dtype = dtype
        self.seed = seed

    def to_dict(self):
        """Convert to dictionary."""
        return self.__dict__


def train(config: TrainerConfig):
    """
    Train GPT-2 model with full optimizations.

    Args:
        config: TrainerConfig instance
    """
    # Set random seed
    torch.manual_seed(config.seed)

    # Setup device
    if config.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(config.device)

    print(f"Using device: {device}")

    # Setup dtype
    if config.dtype == "float16":
        dtype = torch.float16
    elif config.dtype == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    print(f"Using dtype: {dtype}")

    # Create model
    print("\n" + "=" * 60)
    print("Creating model...")
    print("=" * 60)
    model = create_gpt2_small()
    model = model.to(device)
    model = model.to(dtype)

    # Create data loaders
    print("\n" + "=" * 60)
    print("Loading data...")
    print("=" * 60)

    train_loader = get_dataloader(
        data_dir=config.data_dir,
        split="train",
        block_size=config.block_size,
        batch_size=config.batch_size,
        shuffle=True,
    )

    val_loader = get_dataloader(
        data_dir=config.data_dir,
        split="val",
        block_size=config.block_size,
        batch_size=config.batch_size,
        shuffle=False,
    )

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )

    # Create learning rate scheduler
    scheduler = get_lr_schedule(
        optimizer,
        warmup_steps=config.warmup_steps,
        max_steps=config.max_steps,
        min_lr=config.min_lr,
        decay_lr=config.decay_lr,
    )

    # Setup logging
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    log_dir = os.path.join(
        config.checkpoint_dir, "logs", datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    # Save config
    config_path = os.path.join(log_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config.to_dict(), f, indent=2)

    print(f"Config saved to {config_path}")

    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    model.train()
    best_val_loss = float("inf")
    step = 0
    epoch = 0
    data_iter = iter(train_loader)

    start_time = time.time()

    while step < config.max_steps:
        # Accumulate gradients
        optimizer.zero_grad()

        for micro_step in range(config.gradient_accumulation_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                # End of epoch
                epoch += 1
                data_iter = iter(train_loader)
                x, y = next(data_iter)

            x = x.to(device)
            y = y.to(device)

            # Forward pass
            with torch.amp.autocast(device_type=device.type, dtype=dtype):
                logits, loss = model(x, y)

            # Scale loss for gradient accumulation
            loss = loss / config.gradient_accumulation_steps

            # Backward pass
            loss.backward()

        # Gradient clipping
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        # Optimizer step
        optimizer.step()
        scheduler.step()

        # Logging
        if step % config.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            loss_val = loss.item() * config.gradient_accumulation_steps

            elapsed = time.time() - start_time
            steps_per_sec = (step + 1) / elapsed

            print(
                f"Step {step}/{config.max_steps} | "
                f"Loss: {loss_val:.4f} | "
                f"LR: {lr:.2e} | "
                f"Steps/s: {steps_per_sec:.2f}"
            )

            # TensorBoard logging
            writer.add_scalar("train/loss", loss_val, step)
            writer.add_scalar("train/lr", lr, step)

        # Evaluation
        if step % config.eval_interval == 0 and step > 0:
            val_loss = evaluate(model, val_loader, device, dtype, config.eval_iters)

            print(f"\n{'=' * 60}")
            print(f"Step {step} | Val Loss: {val_loss:.4f}")
            print(f"{'=' * 60}\n")

            writer.add_scalar("val/loss", val_loss, step)

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    step,
                    val_loss,
                    config.checkpoint_dir,
                    "best_model.pt",
                )
                print(f"✅ Saved best model (val_loss: {val_loss:.4f})")

        # Save checkpoint
        if step % config.save_interval == 0 and step > 0:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                step,
                loss.item() * config.gradient_accumulation_steps,
                config.checkpoint_dir,
                f"checkpoint_{step}.pt",
            )
            print(f"💾 Saved checkpoint at step {step}")

        step += 1

    # Final save
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)

    elapsed = time.time() - start_time
    print(f"Total time: {elapsed:.2f}s")
    print(f"Best val loss: {best_val_loss:.4f}")

    # Save final model
    save_checkpoint(
        model,
        optimizer,
        scheduler,
        step,
        loss.item() * config.gradient_accumulation_steps,
        config.checkpoint_dir,
        "final_model.pt",
    )

    writer.close()

    return model


@torch.no_grad()
def evaluate(model, dataloader, device, dtype, num_batches):
    """Evaluate model on validation set."""
    model.eval()

    losses = []
    for i, (x, y) in enumerate(dataloader):
        if i >= num_batches:
            break

        x = x.to(device)
        y = y.to(device)

        with torch.amp.autocast(device_type=device.type, dtype=dtype):
            logits, loss = model(x, y)

        losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses) if losses else float("inf")


def save_checkpoint(model, optimizer, scheduler, step, loss, checkpoint_dir, filename):
    """Save training checkpoint."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "loss": loss,
    }

    path = os.path.join(checkpoint_dir, filename)
    torch.save(checkpoint, path)


def load_checkpoint(model, optimizer, scheduler, checkpoint_path, device):
    """Load training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint["step"], checkpoint["loss"]


if __name__ == "__main__":
    # Create config
    config = TrainerConfig(
        batch_size=4,
        gradient_accumulation_steps=2,
        max_steps=100,
        learning_rate=3e-4,
        warmup_steps=10,
        eval_interval=20,
        save_interval=50,
        log_interval=5,
    )

    print("Training Configuration:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")

    # Train
    model = train(config)

    print("\n✅ Training complete!")
