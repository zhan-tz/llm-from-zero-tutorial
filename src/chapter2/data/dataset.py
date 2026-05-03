"""
Dataset Module for Shakespeare Data
================================

Handles data loading and batching for training.
"""

import torch
from torch.utils.data import Dataset
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from tokenizer import SimpleTokenizer


class ShakespeareDataset(Dataset):
    """
    Shakespeare text dataset for autoregressive training.

    Args:
        text_path: Path to the text file
        block_size: Maximum sequence length
    """

    def __init__(self, text_path, block_size=512):
        self.block_size = block_size

        with open(text_path, "r", encoding="utf-8") as f:
            self.text = f.read()

        self.tokenizer = SimpleTokenizer("gpt2")
        self.tokens = self.tokenizer.encode(self.text)
        self.tokens = torch.tensor(self.tokens, dtype=torch.long)

        print(f"Dataset Stats:")
        print(f"  Text length: {len(self.text):,} chars")
        print(f"  Tokens: {len(self.tokens):,}")
        print(f"  Unique tokens: {len(set(self.tokens.tolist())):,}")
        print(f"  Block size: {self.block_size}")

    def __len__(self):
        """Return number of possible samples."""
        return len(self.tokens) // self.block_size

    def __getitem__(self, idx):
        """
        Get a training sample.

        Returns:
            Tuple of (input_tokens, target_tokens)
        """
        start_idx = idx * self.block_size
        end_idx = start_idx + self.block_size

        input_tokens = self.tokens[start_idx:end_idx]
        target_tokens = self.tokens[start_idx + 1 : end_idx + 1]

        return input_tokens, target_tokens


def test_dataset():
    """Test dataset loading."""
    print("Testing Dataset...")

    import os

    if not os.path.exists("data/shakespeare.txt"):
        print("Downloading Shakespeare data...")
        from .download_shakespeare import download_shakespeare

        download_shakespeare()

    dataset = ShakespeareDataset("data/shakespeare.txt", block_size=128)

    print(f"\nDataset size: {len(dataset)} samples")

    x, y = dataset[0]
    print(f"Input shape: {x.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Input tokens: {x[:10].tolist()}...")
    print(f"Target tokens: {y[:10].tolist()}...")

    assert torch.all(y[:-1] == x[1:]), "Target not shifted by 1!"
    print("Shift verification passed!")


if __name__ == "__main__":
    test_dataset()
