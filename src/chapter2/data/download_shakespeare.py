"""
Download and Prepare Shakespeare Dataset
====================================

Downloads Shakespeare's complete works and prepares for training.
"""

import os
import requests


def download_shakespeare():
    """Download Shakespeare dataset."""
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    save_path = "data/shakespeare.txt"

    print(f"Downloading from {url}...")

    response = requests.get(url)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(response.text)

    print(f"Saved to {save_path}")

    text = response.text
    print(f"\nDataset Stats:")
    print(f"  Characters: {len(text):,}")
    print(f"  Lines: {len(text.splitlines()):,}")
    print(f"  First 100 chars:\n{text[:100]}")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    download_shakespeare()
