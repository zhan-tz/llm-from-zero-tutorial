"""
Data Processor for TinyStories
==============================

Preprocesses and tokenizes the TinyStories dataset.
"""

import os
import json
import torch
import tiktoken
from tqdm import tqdm
import numpy as np


class SimpleTokenizer:
    """Simple wrapper around GPT-2 tokenizer."""

    def __init__(self, encoding_name="gpt2"):
        self.encoding = tiktoken.get_encoding(encoding_name)

    def encode(self, text):
        """Encode text to token IDs."""
        return self.encoding.encode(text)

    def decode(self, token_ids):
        """Decode token IDs to text."""
        return self.encoding.decode(token_ids)

    @property
    def vocab_size(self):
        """Return vocabulary size."""
        return self.encoding.n_vocab


def process_data(
    input_path, output_dir="data/processed", block_size=1024, train_split=0.9
):
    """
    Process TinyStories dataset and save to binary format.

    Args:
        input_path: Path to raw TinyStories JSON data
        output_dir: Directory to save processed data
        block_size: Maximum sequence length
        train_split: Fraction of data to use for training

    Returns:
        Paths to train and val data files
    """
    os.makedirs(output_dir, exist_ok=True)

    print("Loading data...")
    stories = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            stories.append(json.loads(line))

    print(f"Loaded {len(stories):,} stories")

    # Tokenize
    tokenizer = SimpleTokenizer("gpt2")
    print("Tokenizing...")

    all_tokens = []
    for story in tqdm(stories):
        text = story["text"]
        tokens = tokenizer.encode(text)
        all_tokens.extend(tokens)

    print(f"Total tokens: {len(all_tokens):,}")

    # Split into train/val
    split_idx = int(len(all_tokens) * train_split)
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]

    print(f"Train tokens: {len(train_tokens):,}")
    print(f"Val tokens: {len(val_tokens):,}")

    # Save as numpy arrays
    train_path = os.path.join(output_dir, "train.bin")
    val_path = os.path.join(output_dir, "val.bin")

    train_array = np.array(train_tokens, dtype=np.uint16)
    val_array = np.array(val_tokens, dtype=np.uint16)

    train_array.tofile(train_path)
    val_array.tofile(val_path)

    print(f"✅ Saved train data to {train_path}")
    print(f"✅ Saved val data to {val_path}")

    # Save metadata
    meta = {
        "block_size": block_size,
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
    }

    meta_path = os.path.join(output_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Saved metadata to {meta_path}")

    return train_path, val_path


if __name__ == "__main__":
    from download_data import download_tinystories

    # Download data
    input_path = download_tinystories()

    # Process data
    train_path, val_path = process_data(input_path)

    print("\n✅ Data processing complete!")
