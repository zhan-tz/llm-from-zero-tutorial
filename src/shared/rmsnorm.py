"""
Root Mean Square Layer Normalization (RMSNorm)
==============================================

Key Design Decisions:
- Removes mean centering from LayerNorm (only normalizes by RMS)
- Has only learnable scale (gamma), no bias parameter
- More efficient than LayerNorm (no mean computation)
- Better training stability for LLMs (used in LLaMA, Gopher, etc.)

Thinking Process:
1. Why no mean? LayerNorm normalizes by (x - mean) / std, but for normalized
   inputs the mean is often close to 0 anyway. Removing it saves computation.
2. Why no bias? The scale parameter gamma is sufficient. Adding bias would
   reintroduce the shift that LayerNorm removes.
3. Why RMS? Root mean square approximates standard deviation when mean is ~0.
   RMS(x) = sqrt(mean(x^2))

Common Pitfalls:
- Using -1 keepdim=False in mean(), which loses the dimension needed for broadcasting
- Forgetting to square x before computing mean (RMS = sqrt(mean(x^2)))
- Adding a bias parameter (RMSNorm intentionally has no bias)
- Using variance instead of mean of squares

Reference:
- Root Mean Square Layer Normalization
  https://arxiv.org/abs/1910.07467
- LLaMA: Open and Efficient Foundation Language Models
  https://arxiv.org/abs/2302.13971
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Computes: output = x * rsqrt(mean(x^2) + epsilon) * gamma

    Unlike LayerNorm:
    - No mean centering (no x - mean(x))
    - No learnable bias parameter
    - More computationally efficient

    Args:
        dim: Dimension of the input (size of gamma parameter)
        epsilon: Small constant for numerical stability (default: 1e-8)
    """

    def __init__(self, dim: int, epsilon: float = 1e-8):
        super().__init__()

        self.epsilon = epsilon
        self.dim = dim

        # Learnable scale parameter (gamma)
        # Initialized to ones (no scaling initially)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMS normalization.

        Args:
            x: Input tensor of shape (..., dim)

        Returns:
            Normalized tensor of same shape as input
        """
        # Compute RMS: sqrt(mean(x^2))
        # Keep dimension for broadcasting
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.epsilon)

        # Normalize and scale
        # output = x / rms * gamma
        return (x / rms) * self.gamma

    def extra_repr(self) -> str:
        return f"dim={self.dim}, epsilon={self.epsilon}"


# ========== TEST & VALIDATION ==========


def test_rmsnorm_basic():
    """Test basic RMSNorm functionality."""
    print("Testing RMSNorm basic functionality...")

    dim = 64
    batch_size = 2
    seq_len = 16

    # Create RMSNorm
    rms_norm = RMSNorm(dim)

    # Check parameters
    assert rms_norm.gamma.shape == (dim,), (
        f"Gamma shape mismatch: {rms_norm.gamma.shape}"
    )
    assert torch.allclose(rms_norm.gamma, torch.ones(dim)), (
        "Gamma should be initialized to ones"
    )
    print(f"  gamma shape correct: {rms_norm.gamma.shape}")

    # Create input
    x = torch.randn(batch_size, seq_len, dim)

    # Forward pass
    output = rms_norm(x)

    # Check output shape
    assert output.shape == x.shape, (
        f"Output shape mismatch: {output.shape} vs {x.shape}"
    )
    print(f"  output shape preserved: {output.shape}")

    print("PASSED: test_rmsnorm_basic")


def test_rmsnorm_normalization():
    """Test that RMSNorm correctly normalizes to unit RMS."""
    print("Testing RMSNorm normalization...")

    dim = 64
    batch_size = 4
    seq_len = 32

    rms_norm = RMSNorm(dim, epsilon=1e-8)

    # Create input with known scale
    scale = 3.0
    x = torch.randn(batch_size, seq_len, dim) * scale

    # Forward pass (gamma=1, so no scaling)
    output = rms_norm(x)

    # Compute RMS of output
    output_rms = torch.sqrt(torch.mean(output**2, dim=-1))

    # After normalization with gamma=1, RMS should be approximately 1
    # (not exactly 1 due to epsilon, but very close)
    expected_rms = torch.ones_like(output_rms)

    assert torch.allclose(output_rms, expected_rms, atol=1e-5), (
        f"RMS not normalized to 1: mean RMS = {output_rms.mean():.6f}"
    )
    print(f"  output RMS = {output_rms.mean():.6f} (expected ~1.0)")

    print("PASSED: test_rmsnorm_normalization")


def test_rmsnorm_epsilon():
    """Test that epsilon prevents division by zero."""
    print("Testing epsilon handling...")

    dim = 32
    epsilon = 1e-5

    rms_norm = RMSNorm(dim, epsilon=epsilon)

    # Test with zeros (would cause division by zero without epsilon)
    x_zeros = torch.zeros(1, 1, dim)

    # Should not raise any error
    output = rms_norm(x_zeros)

    # Output should be zeros (since x=0 and gamma is finite)
    assert torch.allclose(output, torch.zeros_like(output)), (
        f"Zero input should produce zero output, got {output}"
    )
    print(f"  zero input handled correctly")

    # Test with very small values
    x_tiny = torch.ones(1, 1, dim) * 1e-10
    output = rms_norm(x_tiny)

    # Should not produce NaN or Inf
    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"
    print(f"  small values handled without NaN/Inf")

    print("PASSED: test_rmsnorm_epsilon")


def test_rmsnorm_gradient():
    """Test that gradients flow correctly through RMSNorm."""
    print("Testing gradient flow...")

    dim = 64
    batch_size = 2
    seq_len = 16

    rms_norm = RMSNorm(dim)

    # Create input with gradient tracking
    x = torch.randn(batch_size, seq_len, dim, requires_grad=True)

    # Forward pass
    output = rms_norm(x)

    # Compute loss and backward
    loss = output.sum()
    loss.backward()

    # Check gradients exist
    assert x.grad is not None, "Input gradient is None"
    assert not torch.isnan(x.grad).any(), "Input gradient contains NaN"
    assert not torch.isinf(x.grad).any(), "Input gradient contains Inf"
    print(f"  input gradient exists and is finite")

    # Check gamma gradient
    assert rms_norm.gamma.grad is not None, "Gamma gradient is None"
    assert not torch.isnan(rms_norm.gamma.grad).any(), "Gamma gradient contains NaN"
    print(f"  gamma gradient exists and is finite")

    print("PASSED: test_rmsnorm_gradient")


def test_rmsnorm_gamma_scaling():
    """Test that gamma parameter correctly scales output."""
    print("Testing gamma scaling...")

    dim = 32
    batch_size = 1
    seq_len = 1

    rms_norm = RMSNorm(dim, epsilon=1e-8)

    # Set gamma to a specific value
    gamma_value = 2.5
    with torch.no_grad():
        rms_norm.gamma.fill_(gamma_value)

    # Create input with unit RMS (normalized input)
    x = torch.randn(batch_size, seq_len, dim)
    x = x / torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True))

    # Forward pass
    output = rms_norm(x)

    # Output RMS should be approximately |gamma|
    output_rms = torch.sqrt(torch.mean(output**2, dim=-1))
    expected_rms = abs(gamma_value)

    assert torch.allclose(
        output_rms.squeeze(), torch.tensor(expected_rms), atol=1e-4
    ), f"Output RMS = {output_rms.mean():.4f}, expected {expected_rms}"
    print(f"  gamma={gamma_value}, output RMS={output_rms.mean():.4f}")

    print("PASSED: test_rmsnorm_gamma_scaling")


def test_rmsnorm_no_bias():
    """Test that RMSNorm has no bias parameter."""
    print("Testing no bias parameter...")

    rms_norm = RMSNorm(64)

    # Check that there is no bias
    param_names = [name for name, _ in rms_norm.named_parameters()]
    assert "bias" not in param_names, (
        f"RMSNorm should not have bias, found: {param_names}"
    )
    assert len(param_names) == 1, (
        f"RMSNorm should have only gamma, found: {param_names}"
    )
    assert param_names[0] == "gamma", f"Expected gamma, found: {param_names[0]}"
    print(f"  only parameter is gamma (no bias)")

    print("PASSED: test_rmsnorm_no_bias")


def test_rmsnorm_vs_manual():
    """Test RMSNorm output against manual computation."""
    print("Testing against manual computation...")

    dim = 32
    epsilon = 1e-6

    rms_norm = RMSNorm(dim, epsilon=epsilon)

    x = torch.randn(2, 4, dim)

    # Forward pass using module
    output_module = rms_norm(x)

    # Manual computation
    rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + epsilon)
    output_manual = (x / rms) * rms_norm.gamma

    assert torch.allclose(output_module, output_manual, atol=1e-6), (
        f"Module and manual outputs differ: max diff = {(output_module - output_manual).abs().max():.6e}"
    )
    print(f"  module output matches manual computation")

    print("PASSED: test_rmsnorm_vs_manual")


def run_all_tests():
    """Run all RMSNorm tests."""
    print("=" * 60)
    print("Running RMSNorm Tests")
    print("=" * 60)
    print()

    test_rmsnorm_basic()
    print()

    test_rmsnorm_normalization()
    print()

    test_rmsnorm_epsilon()
    print()

    test_rmsnorm_gradient()
    print()

    test_rmsnorm_gamma_scaling()
    print()

    test_rmsnorm_no_bias()
    print()

    test_rmsnorm_vs_manual()
    print()

    print("=" * 60)
    print("All RMSNorm tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
