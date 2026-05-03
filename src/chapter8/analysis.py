"""
Model Analysis Tools
===================

Tools for analyzing trained models.
"""

import torch
import numpy as np
from typing import Dict, List
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from chapter3.model import GPT


def analyze_model(model: GPT) -> Dict[str, any]:
    """
    Analyze model parameters and statistics.

    Args:
        model: GPT model

    Returns:
        Dictionary with analysis results
    """
    analysis = {
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "layers": {},
    }

    # Analyze each layer
    for name, param in model.named_parameters():
        if param.requires_grad:
            analysis["layers"][name] = {
                "shape": list(param.shape),
                "numel": param.numel(),
                "mean": float(param.data.mean()),
                "std": float(param.data.std()),
                "min": float(param.data.min()),
                "max": float(param.data.max()),
            }

    return analysis


def visualize_attention_patterns(model: GPT, text: str, layer_idx: int = 0):
    """
    Visualize attention patterns (placeholder for now).

    Args:
        model: GPT model
        text: Input text
        layer_idx: Which layer to visualize
    """
    print(f"Attention visualization for layer {layer_idx}")
    print(f"Input text: {text[:100]}...")
    print("Note: Full implementation would use hooks to capture attention weights")


if __name__ == "__main__":
    from chapter3.model import create_gpt2_small

    print("Analyzing model...")

    model = create_gpt2_small()
    analysis = analyze_model(model)

    print("\n" + "=" * 60)
    print("Model Analysis")
    print("=" * 60)
    print(f"Total parameters: {analysis['total_params']:,}")
    print(f"Trainable parameters: {analysis['trainable_params']:,}")
    print(f"\nNumber of layers analyzed: {len(analysis['layers'])}")

    # Show first few layers
    print("\nFirst 5 layers:")
    for i, (name, stats) in enumerate(list(analysis["layers"].items())[:5]):
        print(f"  {name}")
        print(f"    Shape: {stats['shape']}")
        print(f"    Mean: {stats['mean']:.6f}, Std: {stats['std']:.6f}")
