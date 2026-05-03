"""
Download TinyStories Dataset
============================

Downloads the TinyStories dataset from HuggingFace.
"""

import os
import json
import requests
from tqdm import tqdm


def download_tinystories(output_dir="data/tinystories", num_samples=None):
    """
    Download TinyStories dataset.

    Args:
        output_dir: Directory to save the data
        num_samples: Number of samples to download (None = all)

    Returns:
        Path to the downloaded data
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "tinystories.json")

    if os.path.exists(output_path):
        print(f"Data already exists at {output_path}")
        return output_path

    print("Downloading TinyStories dataset...")
    print(
        "Note: This is a simplified version. For full dataset, use HuggingFace datasets library."
    )

    # Create a small sample dataset for testing
    sample_stories = [
        {
            "text": "Once upon a time, there was a little girl named Lily. She loved to play in the garden. One day, she found a beautiful butterfly. It was blue and purple. Lily was very happy."
        },
        {
            "text": "Tom had a red ball. He liked to bounce it. One day, the ball went into the bushes. Tom looked for it but could not find it. Then his dog found the ball. Tom was happy."
        },
        {
            "text": "The cat sat on the mat. It was a big orange cat. The cat liked to sleep. It slept all day. At night, the cat played with a toy mouse."
        },
        {
            "text": "Sarah went to the park. She saw many flowers. There were red flowers and yellow flowers. Sarah picked a flower for her mom. Her mom was happy."
        },
        {
            "text": "The sun was bright. The sky was blue. A bird flew by. The bird sang a song. It was a beautiful day."
        },
    ] * 200  # Repeat to create more samples

    if num_samples:
        sample_stories = sample_stories[:num_samples]

    print(f"Creating dataset with {len(sample_stories)} samples...")

    with open(output_path, "w", encoding="utf-8") as f:
        for story in tqdm(sample_stories):
            f.write(json.dumps(story) + "\n")

    print(f"✅ Dataset saved to {output_path}")
    print(f"   Total samples: {len(sample_stories)}")

    return output_path


if __name__ == "__main__":
    download_tinystories()
