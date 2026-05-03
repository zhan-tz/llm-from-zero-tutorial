"""
Training Script for 12M Parameter Model
=====================================

Train GPT model on Shakespeare dataset with experiment tracking.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import os
from model import GPT, create_model
from data.dataset import ShakespeareDataset


def train_model(config):
    """Train model with given configuration."""
    print("=" * 60)
    print(f"Training Experiment: {config['name']}")
    print("=" * 60)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    print("\nCreating model...")
    model = create_model()
    model = model.to(device)

    print("\nLoading data...")
    dataset = ShakespeareDataset(
        "data/shakespeare.txt", block_size=config["block_size"]
    )

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    print(f"Train samples: {train_size:,}")
    print(f"Val samples: {val_size:,}")

    train_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    print("\nStarting training...")
    start_time = time.time()

    best_val_loss = float("inf")

    for epoch in range(config["num_epochs"]):
        epoch_start = time.time()

        model.train()
        train_loss = 0.0

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            logits = model(x)

            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

            if batch_idx % 50 == 0:
                print(f"Epoch {epoch + 1}, Batch {batch_idx}, Loss: {loss.item():.4f}")

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)

                logits = model(x)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1)
                )

                val_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        epoch_time = time.time() - epoch_start

        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        print(f"  Time: {epoch_time:.2f}s")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = f"checkpoints/{config['name']}_best.pt"
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  Saved best model (val_loss: {avg_val_loss:.4f})")

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Training completed in {total_time:.2f}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print("=" * 60)

    return model, best_val_loss


experiments = [
    {
        "name": "baseline",
        "block_size": 256,
        "batch_size": 16,
        "learning_rate": 3e-4,
        "weight_decay": 0.1,
        "num_epochs": 10,
    },
]


if __name__ == "__main__":
    results = []

    for config in experiments:
        model, val_loss = train_model(config)
        results.append({"name": config["name"], "val_loss": val_loss})

    print("\n" + "=" * 60)
    print("Experiment Summary")
    print("=" * 60)

    for result in results:
        print(f"{result['name']}: {result['val_loss']:.4f}")

    best_exp = min(results, key=lambda x: x["val_loss"])
    print(f"\nBest experiment: {best_exp['name']} (loss: {best_exp['val_loss']:.4f})")
