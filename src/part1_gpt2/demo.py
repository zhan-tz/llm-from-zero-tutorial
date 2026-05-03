"""
GPT-2 Demo - Training and Generation
====================================

Demonstrates training the 0.1B GPT-2 model on synthetic data
and generating text autoregressively.

This demo shows:
1. Model creation and parameter count verification
2. Simple training loop with random data
3. Text generation with sampling strategies
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import time

from src.part1_gpt2.model import create_gpt2_0_1b


class RandomDataset(Dataset):
    """Generate random token sequences for training."""

    def __init__(self, vocab_size, seq_len, num_samples):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        tokens = torch.randint(0, self.vocab_size, (self.seq_len,))
        return tokens


def train_model(model, num_epochs=2, batch_size=8, learning_rate=3e-4):
    """
    Train GPT-2 model on random synthetic data.

    Args:
        model: GPT model to train
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer

    Returns:
        Trained model
    """
    print("=" * 70)
    print("Training GPT-2 0.1B Model")
    print("=" * 70)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"\nUsing device: {device}")

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,} ({total_params / 1e6:.1f}M)")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params / 1e6:.1f}M)")

    # Create dataset
    config = model.config
    num_samples = 500
    dataset = RandomDataset(config.vocab_size, config.block_size, num_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print(f"\nDataset: {num_samples} samples, seq_len={config.block_size}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Training loop
    print("\nStarting training...")
    print("-" * 70)
    start_time = time.time()

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(dataloader):
            batch = batch.to(device)

            # Forward pass
            logits, loss = model(batch)
            # Standard language modeling: predict next token
            # Use logits[:, :-1] to predict position t+1 from position t
            # Use targets = batch[:, 1:] to get the actual next tokens
            loss = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                batch[:, 1:].reshape(-1),
                ignore_index=-1,
            )

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

            if batch_idx % 5 == 0:
                print(
                    f"  Epoch {epoch + 1}/{num_epochs}, "
                    f"Batch {batch_idx + 1}/{len(dataloader)}, "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        print(
            f"\n  Epoch {epoch + 1}/{num_epochs} completed. "
            f"Avg Loss: {avg_loss:.4f}, Time: {epoch_time:.2f}s"
        )

    total_time = time.time() - start_time
    print("-" * 70)
    print(f"Training completed in {total_time:.2f}s")
    print("=" * 70)

    return model


def generate_text(
    model, prompt_seq_len=10, max_new_tokens=50, temperature=0.8, top_k=40
):
    """
    Generate text using the trained model.

    Args:
        model: Trained GPT model
        prompt_seq_len: Length of random prompt sequence
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling parameter

    Returns:
        Generated token IDs
    """
    print("\n" + "=" * 70)
    print("Text Generation")
    print("=" * 70)

    device = next(model.parameters()).device

    # Create random prompt
    vocab_size = model.config.vocab_size
    start_tokens = torch.randint(0, vocab_size, (1, prompt_seq_len)).to(device)

    print(f"\nPrompt: random sequence of {prompt_seq_len} tokens")
    print(f"Generation parameters:")
    print(f"  Max new tokens: {max_new_tokens}")
    print(f"  Temperature: {temperature}")
    print(f"  Top-k: {top_k}")

    # Generate
    model.eval()
    start_time = time.time()

    with torch.no_grad():
        generated = model.generate(
            start_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    gen_time = time.time() - start_time

    print(f"\nGeneration completed in {gen_time:.3f}s")
    print(f"Generated {generated.shape[1] - prompt_seq_len} tokens")

    return generated


def main():
    """Run complete demo: train then generate."""
    print("\n" + "=" * 70)
    print("GPT-2 0.1B Model Demo")
    print("=" * 70)

    # Create model
    print("\n[Step 1] Creating model...")
    model = create_gpt2_0_1b()

    # Train model
    print("\n[Step 2] Training on synthetic data...")
    model = train_model(model, num_epochs=2, batch_size=8)

    # Generate text
    print("\n[Step 3] Generating text...")
    generated = generate_text(
        model, prompt_seq_len=8, max_new_tokens=20, temperature=1.0, top_k=40
    )

    print("\n[Step 4] Summary")
    print("=" * 70)
    print("Demo completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
