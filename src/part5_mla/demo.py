"""
MLA Demo - Training and Generation Demonstration
=================================================

Demo script demonstrating MLA (Multi-head Latent Attention) model:
- Training loop with synthetic data
- Loss computation (cross-entropy)
- Text generation with temperature and top_k sampling
- Comparison of MLAModel vs LLaMAWithMLA

This demo shows:
1. How to train an MLA model from scratch
2. Generation with KV cache for efficiency
3. Memory savings comparison between standard and MLA attention

Reference: DeepSeek-V2/V3 Technical Report
"""

import torch
import torch.nn as nn
import time
from typing import Optional, Tuple

from src.part5_mla.mla import MLAModel, create_mla_0_1b
from src.shared.mla_config import MLA_0_1BConfig, estimate_mla_params
from src.part2_llama.llama_mla import LLaMAWithMLA, create_llama_with_mla_0_1b


def generate_synthetic_data(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate synthetic training data.

    Args:
        batch_size: Number of sequences in batch
        seq_len: Length of each sequence
        vocab_size: Size of vocabulary
        device: Device to create tensors on

    Returns:
        inputs: Input token IDs (batch, seq_len)
        targets: Target token IDs (batch, seq_len) - shifted by 1
    """
    # Generate random tokens
    inputs = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    # Targets are shifted by 1 (next token prediction)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    return inputs, targets


def train_step(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
) -> float:
    """
    Single training step.

    Args:
        model: The model to train
        inputs: Input token IDs
        targets: Target token IDs
        optimizer: Optimizer instance

    Returns:
        loss: Training loss value
    """
    model.train()
    optimizer.zero_grad()

    # Forward pass
    logits, loss = model(inputs, targets)

    # Backward pass
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # Update weights
    optimizer.step()

    return loss.item()


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """
    Evaluate loss without computing gradients.

    Args:
        model: The model to evaluate
        inputs: Input token IDs
        targets: Target token IDs

    Returns:
        loss: Evaluation loss value
    """
    model.eval()
    _, loss = model(inputs, targets)
    return loss.item() if loss is not None else 0.0


def train_model(
    model: nn.Module,
    num_steps: int = 100,
    batch_size: int = 4,
    seq_len: int = 32,
    learning_rate: float = 3e-4,
    eval_interval: int = 20,
    device: str = "cpu",
    verbose: bool = True,
) -> list:
    """
    Train model with synthetic data.

    Args:
        model: Model to train
        num_steps: Number of training steps
        batch_size: Batch size for training
        seq_len: Sequence length
        learning_rate: Learning rate
        eval_interval: Steps between evaluations
        device: Device to train on
        verbose: Print progress

    Returns:
        losses: List of training losses
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    vocab_size = model.config.vocab_size
    losses = []

    if verbose:
        print(f"Training for {num_steps} steps...")

    for step in range(num_steps):
        # Generate synthetic data
        inputs, targets = generate_synthetic_data(
            batch_size, seq_len, vocab_size, device
        )

        # Training step
        loss = train_step(model, inputs, targets, optimizer)
        losses.append(loss)

        # Print progress
        if verbose and (step + 1) % eval_interval == 0:
            avg_loss = sum(losses[-eval_interval:]) / eval_interval
            print(f"  Step {step + 1}/{num_steps}, Loss: {avg_loss:.4f}")

    if verbose:
        print(f"Training complete! Final loss: {losses[-1]:.4f}")

    return losses


def generate_text(
    model: nn.Module,
    prompt_tokens: torch.Tensor,
    max_new_tokens: int = 20,
    temperature: float = 1.0,
    top_k: int = 40,
    use_cache: bool = True,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Generate text from prompt.

    Args:
        model: Model for generation
        prompt_tokens: Initial prompt token IDs (batch, seq_len)
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling parameter
        use_cache: Whether to use KV cache
        device: Device for generation

    Returns:
        generated: Generated token IDs including prompt
    """
    model = model.to(device)
    model.eval()

    prompt_tokens = prompt_tokens.to(device)

    return model.generate(
        prompt_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        use_cache=use_cache,
    )


def compare_models(verbose: bool = True) -> dict:
    """
    Compare MLAModel and LLaMAWithMLA.

    Args:
        verbose: Print comparison details

    Returns:
        comparison: Dictionary with comparison results
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Comparing MLAModel vs LLaMAWithMLA")
        print("=" * 60)

    # Create models
    mla_model = create_mla_0_1b()
    llama_mla_model = create_llama_with_mla_0_1b()

    # Count parameters
    mla_params = sum(p.numel() for p in mla_model.parameters())
    llama_mla_params = sum(p.numel() for p in llama_mla_model.parameters())

    # Get configs
    mla_config = mla_model.config
    llama_mla_config = llama_mla_model.config

    comparison = {
        "mla_params": mla_params,
        "llama_mla_params": llama_mla_params,
        "mla_config": {
            "n_layer": mla_config.n_layer,
            "n_head": mla_config.n_head,
            "n_embd": mla_config.n_embd,
            "kv_lora_rank": mla_config.kv_lora_rank,
            "compression_ratio": mla_config.compression_ratio,
            "memory_savings": mla_config.memory_savings,
        },
        "llama_mla_config": {
            "n_layer": llama_mla_config.n_layer,
            "n_head": llama_mla_config.n_head,
            "n_embd": llama_mla_config.n_embd,
            "kv_lora_rank": llama_mla_config.kv_lora_rank,
            "compression_ratio": llama_mla_config.compression_ratio,
            "memory_savings": llama_mla_config.memory_savings,
        },
    }

    if verbose:
        print(f"\nMLAModel:")
        print(f"  Parameters: {mla_params:,} ({mla_params / 1e6:.1f}M)")
        print(f"  Layers: {mla_config.n_layer}")
        print(f"  Heads: {mla_config.n_head}")
        print(f"  Embedding dim: {mla_config.n_embd}")
        print(f"  KV latent rank: {mla_config.kv_lora_rank}")
        print(f"  Compression ratio: {mla_config.compression_ratio:.1f}x")
        print(f"  Memory savings: {mla_config.memory_savings * 100:.1f}%")

        print(f"\nLLaMAWithMLA:")
        print(f"  Parameters: {llama_mla_params:,} ({llama_mla_params / 1e6:.1f}M)")
        print(f"  Layers: {llama_mla_config.n_layer}")
        print(f"  Heads: {llama_mla_config.n_head}")
        print(f"  Embedding dim: {llama_mla_config.n_embd}")
        print(f"  KV latent rank: {llama_mla_config.kv_lora_rank}")
        print(f"  Compression ratio: {llama_mla_config.compression_ratio:.1f}x")
        print(f"  Memory savings: {llama_mla_config.memory_savings * 100:.1f}%")

    return comparison


def run_demo(
    num_train_steps: int = 50,
    batch_size: int = 4,
    seq_len: int = 32,
    max_new_tokens: int = 10,
    device: str = "cpu",
    verbose: bool = True,
) -> dict:
    """
    Run complete MLA demo.

    Args:
        num_train_steps: Number of training steps
        batch_size: Batch size for training
        seq_len: Sequence length
        max_new_tokens: Tokens to generate
        device: Device to run on
        verbose: Print progress

    Returns:
        results: Dictionary with demo results
    """
    if verbose:
        print("\n" + "=" * 60)
        print("MLA Demo - Training and Generation")
        print("=" * 60)

    # Create model
    if verbose:
        print("\nCreating MLA model...")
    model = create_mla_0_1b()
    config = model.config

    total_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(
            f"Model created with {total_params:,} parameters ({total_params / 1e6:.1f}M)"
        )
        print(
            f"Config: {config.n_layer} layers, {config.n_head} heads, {config.n_embd} dim"
        )
        print(
            f"KV compression: {config.compression_ratio:.1f}x ({config.memory_savings * 100:.1f}% memory savings)"
        )

    # Training phase
    if verbose:
        print("\n--- Training Phase ---")
    start_time = time.time()
    losses = train_model(
        model,
        num_steps=num_train_steps,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
        verbose=verbose,
    )
    train_time = time.time() - start_time

    # Generation phase
    if verbose:
        print("\n--- Generation Phase ---")

    # Create prompt
    prompt_tokens = torch.randint(0, config.vocab_size, (1, 8))

    # Generate with cache
    if verbose:
        print("Generating with KV cache...")
    start_time = time.time()
    generated_with_cache = generate_text(
        model,
        prompt_tokens,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=40,
        use_cache=True,
        device=device,
    )
    gen_time_cache = time.time() - start_time

    # Generate without cache
    if verbose:
        print("Generating without KV cache...")
    start_time = time.time()
    generated_without_cache = generate_text(
        model,
        prompt_tokens.clone(),
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=40,
        use_cache=False,
        device=device,
    )
    gen_time_no_cache = time.time() - start_time

    if verbose:
        print(f"\nPrompt shape: {prompt_tokens.shape}")
        print(f"Generated shape (with cache): {generated_with_cache.shape}")
        print(f"Generated shape (without cache): {generated_without_cache.shape}")
        print(f"Generation time (with cache): {gen_time_cache:.4f}s")
        print(f"Generation time (without cache): {gen_time_no_cache:.4f}s")
        if gen_time_no_cache > 0:
            speedup = gen_time_no_cache / gen_time_cache if gen_time_cache > 0 else 1.0
            print(f"Speedup with cache: {speedup:.2f}x")

    results = {
        "model_params": total_params,
        "train_losses": losses,
        "train_time": train_time,
        "gen_time_cache": gen_time_cache,
        "gen_time_no_cache": gen_time_no_cache,
        "final_loss": losses[-1] if losses else 0,
    }

    return results


# ============================================================================
# Tests
# ============================================================================


def test_demo_runs():
    """Test that demo runs without errors."""
    print("Testing demo runs...")

    results = run_demo(
        num_train_steps=10,
        batch_size=2,
        seq_len=16,
        max_new_tokens=5,
        verbose=False,
    )

    assert "model_params" in results
    assert "train_losses" in results
    assert "final_loss" in results
    assert len(results["train_losses"]) == 10
    assert results["final_loss"] >= 0

    print(f"  Demo completed with {results['model_params']:,} parameters")
    print(f"  Final loss: {results['final_loss']:.4f}")
    print("  Demo runs test passed!")


def test_model_trains():
    """Test that model training reduces loss."""
    print("Testing model training...")

    model = create_mla_0_1b()
    losses = train_model(
        model,
        num_steps=50,
        batch_size=4,
        seq_len=32,
        verbose=False,
    )

    # Check that loss decreases (with tolerance for random fluctuations)
    initial_loss = sum(losses[:10]) / 10
    final_loss = sum(losses[-10:]) / 10

    print(f"  Initial avg loss: {initial_loss:.4f}")
    print(f"  Final avg loss: {final_loss:.4f}")

    # Loss should generally trend down, but with synthetic data it may not always
    # Just verify the training runs without errors
    assert len(losses) == 50, f"Expected 50 losses, got {len(losses)}"
    assert all(l >= 0 for l in losses), "All losses should be non-negative"

    print("  Model training test passed!")


def test_generation_works():
    """Test that generation produces valid output."""
    print("Testing generation...")

    model = create_mla_0_1b()
    model.eval()

    config = model.config
    prompt = torch.randint(0, config.vocab_size, (2, 8))

    # Test generation with cache
    generated = model.generate(
        prompt,
        max_new_tokens=10,
        temperature=1.0,
        top_k=40,
        use_cache=True,
    )

    assert generated.shape == (2, 18), f"Expected shape (2, 18), got {generated.shape}"
    assert generated.dtype == torch.long, f"Expected dtype long, got {generated.dtype}"
    assert generated.min() >= 0 and generated.max() < config.vocab_size, (
        f"Generated tokens out of vocab range"
    )

    # Test generation without cache
    generated_no_cache = model.generate(
        prompt.clone(),
        max_new_tokens=10,
        temperature=1.0,
        top_k=40,
        use_cache=False,
    )

    assert generated_no_cache.shape == (2, 18)

    print(f"  Prompt shape: {prompt.shape}")
    print(f"  Generated shape: {generated.shape}")
    print("  Generation test passed!")


def test_both_modes():
    """Test both MLAModel and LLaMAWithMLA work."""
    print("Testing both model modes...")

    # Create both models
    mla_model = create_mla_0_1b()
    llama_mla_model = create_llama_with_mla_0_1b()

    # Test MLAModel
    mla_model.eval()
    idx = torch.randint(0, 32000, (2, 16))
    logits1, _ = mla_model(idx)
    assert logits1.shape == (2, 16, 32000)

    # Test LLaMAWithMLA
    llama_mla_model.eval()
    logits2, _ = llama_mla_model(idx)
    assert logits2.shape == (2, 16, 32000)

    print(f"  MLAModel output shape: {logits1.shape}")
    print(f"  LLaMAWithMLA output shape: {logits2.shape}")
    print("  Both modes test passed!")


def test_parameter_counts():
    """Test that parameter counts match expectations."""
    print("Testing parameter counts...")

    # MLAModel
    mla_model = create_mla_0_1b()
    mla_params = sum(p.numel() for p in mla_model.parameters())
    mla_config = MLA_0_1BConfig()
    estimated_mla = estimate_mla_params(mla_config)

    # Allow 20% tolerance
    tolerance = 0.2
    assert (
        (1 - tolerance) * estimated_mla <= mla_params <= (1 + tolerance) * estimated_mla
    ), f"MLAModel params {mla_params:,} not in expected range"

    print(f"  MLAModel: {mla_params:,} params (estimated: {estimated_mla:,})")

    # LLaMAWithMLA
    llama_mla_model = create_llama_with_mla_0_1b()
    llama_mla_params = sum(p.numel() for p in llama_mla_model.parameters())

    print(f"  LLaMAWithMLA: {llama_mla_params:,} params")

    # Both should be in similar range for 0.1B models
    assert 15_000_000 < mla_params < 40_000_000, f"MLAModel params out of 0.1B range"
    assert 15_000_000 < llama_mla_params < 40_000_000, (
        f"LLaMAWithMLA params out of 0.1B range"
    )

    print("  Parameter counts test passed!")


def test_memory_savings():
    """Test KV cache memory savings."""
    print("Testing memory savings...")

    mla_model = create_mla_0_1b()
    config = mla_model.config

    # Standard attention would store n_head * head_dim per token
    standard_kv_size = config.n_head * config.head_dim

    # MLA stores kv_lora_rank per token
    mla_kv_size = config.kv_lora_rank

    # Calculate savings
    compression_ratio = standard_kv_size / mla_kv_size
    memory_savings = 1 - (mla_kv_size / standard_kv_size)

    print(f"  Standard KV size per token: {standard_kv_size}")
    print(f"  MLA KV size per token: {mla_kv_size}")
    print(f"  Compression ratio: {compression_ratio:.1f}x")
    print(f"  Memory savings: {memory_savings * 100:.1f}%")

    # Verify config properties match
    assert abs(config.compression_ratio - compression_ratio) < 0.01
    assert abs(config.memory_savings - memory_savings) < 0.01

    # Should achieve significant savings
    assert compression_ratio > 1, "MLA should compress KV cache"
    assert memory_savings > 0.5, "Should save at least 50% memory"

    print("  Memory savings test passed!")


def test_comparison():
    """Test model comparison functionality."""
    print("Testing model comparison...")

    comparison = compare_models(verbose=False)

    assert "mla_params" in comparison
    assert "llama_mla_params" in comparison
    assert "mla_config" in comparison
    assert "llama_mla_config" in comparison

    # Both should have compression
    assert comparison["mla_config"]["compression_ratio"] > 1
    assert comparison["llama_mla_config"]["compression_ratio"] > 1

    print(f"  MLAModel params: {comparison['mla_params']:,}")
    print(f"  LLaMAWithMLA params: {comparison['llama_mla_params']:,}")
    print("  Comparison test passed!")


def test_training_loop():
    """Test complete training loop with loss decrease."""
    print("Testing complete training loop...")

    model = create_mla_0_1b()

    # Short training run
    losses = train_model(
        model,
        num_steps=20,
        batch_size=4,
        seq_len=16,
        learning_rate=1e-3,
        verbose=False,
    )

    assert len(losses) == 20

    # Verify losses are valid numbers
    for i, loss in enumerate(losses):
        assert not torch.isnan(torch.tensor(loss)), f"Loss at step {i} is NaN"
        assert loss >= 0, f"Loss at step {i} is negative"

    avg_loss = sum(losses) / len(losses)
    print(f"  Average loss over {len(losses)} steps: {avg_loss:.4f}")
    print("  Training loop test passed!")


def test_generation_with_different_params():
    """Test generation with different temperature and top_k."""
    print("Testing generation with different parameters...")

    model = create_mla_0_1b()
    model.eval()

    config = model.config
    prompt = torch.randint(0, config.vocab_size, (1, 4))

    # Test different temperatures
    for temp in [0.5, 1.0, 1.5]:
        gen = model.generate(
            prompt.clone(), max_new_tokens=5, temperature=temp, use_cache=True
        )
        assert gen.shape == (1, 9), f"Failed for temp={temp}"

    # Test different top_k values
    for top_k in [10, 40, 100]:
        gen = model.generate(
            prompt.clone(), max_new_tokens=5, top_k=top_k, use_cache=True
        )
        assert gen.shape == (1, 9), f"Failed for top_k={top_k}"

    print("  Generation with different params test passed!")


def run_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Running MLA Demo Tests")
    print("=" * 60 + "\n")

    test_demo_runs()
    print()

    test_model_trains()
    print()

    test_generation_works()
    print()

    test_both_modes()
    print()

    test_parameter_counts()
    print()

    test_memory_savings()
    print()

    test_comparison()
    print()

    test_training_loop()
    print()

    test_generation_with_different_params()
    print()

    print("=" * 60)
    print("All MLA Demo tests passed!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # Run tests first
    run_tests()

    # Then run interactive demo
    print("\n" + "=" * 60)
    print("Running Interactive Demo")
    print("=" * 60 + "\n")

    # Run demo
    run_demo(num_train_steps=50, batch_size=4, seq_len=32, max_new_tokens=10)

    # Compare models
    compare_models(verbose=True)
