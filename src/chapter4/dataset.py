"""
TinyStories Dataset
===================

PyTorch Dataset for TinyStories data.
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import Optional


class TinyStoriesDataset(Dataset):
    """
    TinyStories dataset for autoregressive training.

    Args:
        data_dir: Directory containing train.bin or val.bin
        split: 'train' or 'val'
        block_size: Maximum sequence length
    """

    def __init__(self, data_dir="data/processed", split="train", block_size=1024):
        self.block_size = block_size
        self.split = split

        # Load data
        data_path = os.path.join(data_dir, f"{split}.bin")

        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Data file not found: {data_path}\n"
                f"Please run data_processor.py first to prepare the data."
            )

        print(f"Loading {split} data from {data_path}...")
        self.data = np.fromfile(data_path, dtype=np.uint16)
        print(f"Loaded {len(self.data):,} tokens")

        # Load metadata
        meta_path = os.path.join(data_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            self.vocab_size = meta.get("vocab_size", 50304)
        else:
            self.vocab_size = 50304

    def __len__(self):
        """Number of possible samples."""
        return (len(self.data) - self.block_size) // self.block_size

    def __getitem__(self, idx):
        """
        Get a training sample.

        Returns:
            x: Input tokens of shape (block_size,)
            y: Target tokens of shape (block_size,)
        """
        start_idx = idx * self.block_size
        end_idx = start_idx + self.block_size + 1  # +1 for target

        chunk = self.data[start_idx:end_idx]

        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))

        return x, y


def get_dataloader(
    data_dir="data/processed",
    split="train",
    block_size=1024,
    batch_size=16,
    shuffle=True,
    num_workers=0,
):
    """
    Create a DataLoader for TinyStories.

    Args:
        data_dir: Directory containing processed data
        split: 'train' or 'val'
        block_size: Maximum sequence length
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of data loading workers

    Returns:
        DataLoader instance
    """
    from torch.utils.data import DataLoader

    dataset = TinyStoriesDataset(data_dir, split, block_size)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )

    return loader


if __name__ == "__main__":
    # Test dataset
    print("Testing TinyStoriesDataset...")

    # Check if data exists
    if not os.path.exists("data/processed/train.bin"):
        print("Data not found. Running data processor...")
        from download_data import download_tinystories
        from data_processor import process_data

        input_path = download_tinystories(num_samples=100)
        process_data(input_path)

    # Create dataset
    dataset = TinyStoriesDataset(split="train", block_size=128)

    print(f"\nDataset size: {len(dataset)} samples")

    # Get a sample
    x, y = dataset[0]
    print(f"Input shape: {x.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Input dtype: {x.dtype}")
    print(f"Target dtype: {y.dtype}")

    # Verify shift
    assert torch.all(y[:-1] == x[1:]), "Target not shifted by 1!"
    print("✅ Shift verification passed!")

    # Test dataloader
    print("\nTesting DataLoader...")
    loader = get_dataloader(split="train", block_size=128, batch_size=4)

    for batch_x, batch_y in loader:
        print(f"Batch x shape: {batch_x.shape}")
        print(f"Batch y shape: {batch_y.shape}")
        break

    print("\n✅ All tests passed!")
