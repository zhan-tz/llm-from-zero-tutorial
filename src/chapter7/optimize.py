"""
Performance Optimization Utilities
==================================

Tools for optimizing model performance.
"""

import torch
import time
from typing import Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from chapter3.model import GPT


def optimize_model(model: GPT, compile: bool = True, use_amp: bool = True):
    """
    Optimize model for training or inference.

    Args:
        model: GPT model
        compile: Whether to use torch.compile (PyTorch 2.0+)
        use_amp: Whether to enable automatic mixed precision

    Returns:
        Optimized model
    """
    # Set model to eval mode for inference optimizations
    model.eval()

    # Apply torch.compile if available and requested
    if compile and hasattr(torch, "compile"):
        print("Applying torch.compile...")
        try:
            model = torch.compile(model)
            print("✅ torch.compile applied successfully")
        except Exception as e:
            print(f"⚠️  torch.compile failed: {e}")

    return model


@torch.no_grad()
def benchmark_inference(
    model: GPT,
    batch_size: int = 1,
    seq_len: int = 256,
    num_iterations: int = 100,
    device: str = "auto",
    warmup: int = 10,
) -> dict:
    """
    Benchmark inference speed.

    Args:
        model: GPT model
        batch_size: Batch size
        seq_len: Sequence length
        num_iterations: Number of iterations
        device: Device to use
        warmup: Number of warmup iterations

    Returns:
        Dictionary with benchmark results
    """
    # Setup device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    # Create dummy input
    x = torch.randint(0, model.config.vocab_size, (batch_size, seq_len), device=device)

    # Warmup
    print(f"Warming up ({warmup} iterations)...")
    for _ in range(warmup):
        _ = model(x)

    # Synchronize if using GPU
    if device.type in ["cuda", "mps"]:
        if device.type == "cuda":
            torch.cuda.synchronize()
        else:
            torch.mps.synchronize()

    # Benchmark
    print(f"Benchmarking ({num_iterations} iterations)...")
    times = []

    for i in range(num_iterations):
        start = time.time()

        logits, _ = model(x)

        # Synchronize if using GPU
        if device.type in ["cuda", "mps"]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            else:
                torch.mps.synchronize()

        elapsed = time.time() - start
        times.append(elapsed)

        if (i + 1) % 20 == 0:
            print(f"  Iteration {i + 1}/{num_iterations}")

    # Calculate statistics
    import numpy as np

    times = np.array(times)

    results = {
        "device": str(device),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "num_iterations": num_iterations,
        "mean_time": float(times.mean()),
        "std_time": float(times.std()),
        "min_time": float(times.min()),
        "max_time": float(times.max()),
        "throughput": float(batch_size * seq_len / times.mean()),
    }

    return results


if __name__ == "__main__":
    from chapter3.model import create_gpt2_small

    print("Testing performance optimizations...")

    # Create model
    model = create_gpt2_small()

    # Benchmark inference
    print("\nBenchmarking inference...")
    results = benchmark_inference(
        model, batch_size=2, seq_len=128, num_iterations=50, device="auto"
    )

    print("\n" + "=" * 60)
    print("Benchmark Results")
    print("=" * 60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
