"""
Training Script for Toy Model (1M parameters)
==============================================

Train a small GPT model on random data to verify the training loop.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import time
from gpt import GPT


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


def train_model():
    """Train the toy model."""
    print("=" * 60)
    print("Training Toy Model (7.6M parameters)")
    print("=" * 60)

    # Hyperparameters
    vocab_size = 50304
    block_size = 256
    n_layer = 6
    n_head = 4
    n_embd = 128

    batch_size = 32
    learning_rate = 3e-4
    num_epochs = 2
    num_samples = 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create model
    print("\nCreating model...")
    model = GPT(vocab_size, block_size, n_layer, n_head, n_embd)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Create dataset
    print("\nCreating dataset...")
    dataset = RandomDataset(vocab_size, block_size, num_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Training loop
    print("\nStarting training...")
    start_time = time.time()

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(dataloader):
            batch = batch.to(device)

            logits = model(batch)
            targets = batch
            loss = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, vocab_size), batch[:, 1:].reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

            if batch_idx % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{num_epochs}, "
                    f"Batch {batch_idx}/{len(dataloader)}, "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        print(
            f"Epoch {epoch + 1} completed. Avg Loss: {avg_loss:.4f}, "
            f"Time: {epoch_time:.2f}s"
        )

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Training completed in {total_time:.2f}s")
    print("=" * 60)

    # Generate some text
    print("\nGenerating text...")
    model.eval()
    start_tokens = torch.randint(0, vocab_size, (1, 10)).to(device)

    with torch.no_grad():
        generated = model.generate(start_tokens, max_new_tokens=20, temperature=1.0)

    print(f"Generated {generated.shape[1] - 10} tokens")

    # Save model
    print("\nSaving model...")
    torch.save(model.state_dict(), "toy_model.pt")
    print("Model saved to toy_model.pt")


if __name__ == "__main__":
    train_model()
