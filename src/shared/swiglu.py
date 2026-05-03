"""
SwiGLU (Swish-Gated Linear Unit) Activation
============================================

Key Design Decisions:
- Combines gating mechanism with Swish activation
- Used in LLaMA models as replacement for standard GELU MLP
- More expressive than standard MLP due to gating

Formula:
    SwiGLU(x) = (Swish(x @ W_gate) ⊙ (x @ W_value)) @ W_out
    where Swish(x) = x * sigmoid(x) (also known as SiLU)

Thinking Process:
1. Why Swish? Smooth, non-monotonic activation that works well with gating.
   Swish(x) = x * sigmoid(x) allows gradient to flow directly through x.
2. Why gating? The gate controls information flow - values are multiplied by
   the Swish-activated gate, allowing the network to selectively pass information.
3. Why hidden_dim_multiplier=4/3? LLaMA uses this to maintain similar parameter
   count compared to standard 4x MLP (since we have 3 projections instead of 2).
   Standard MLP: 2 * (dim * 4*dim) = 8 * dim^2
   SwiGLU: 3 * (dim * (8/3)*dim) = 8 * dim^2 (approximately)

Common Pitfalls:
- Using GELU or ReLU instead of Swish (SwiGLU specifically uses Swish)
- Adding bias to projections (LLaMA uses bias=False)
- Forgetting that Swish = x * sigmoid(x), not just sigmoid(x)
- Incorrect hidden_dim calculation (must be divisible for some hardware)

Reference:
- GLU Variants Improve Transformer (Shazeer, 2020)
  https://arxiv.org/abs/2002.05202
- LLaMA: Open and Efficient Foundation Language Models
  https://arxiv.org/abs/2302.13971
"""

import torch
import torch.nn as nn


class SwiGLU(nn.Module):
    """
    Swish-Gated Linear Unit activation module.

    Implements the SwiGLU variant used in LLaMA models:
        output = (Swish(x @ W_gate) * (x @ W_value)) @ W_out

    This replaces the standard MLP with a gated variant that often
    provides better performance in large language models.

    Args:
        dim: Input and output dimension
        hidden_dim_multiplier: Multiplier for hidden dimension (default: 4/3)
            LLaMA uses 4/3 to match parameter count of standard 4x MLP
        bias: Whether to use bias in projections (default: False)
            LLaMA uses no bias for efficiency
    """

    def __init__(
        self, dim: int, hidden_dim_multiplier: float = 4 / 3, bias: bool = False
    ):
        super().__init__()

        self.dim = dim
        self.hidden_dim_multiplier = hidden_dim_multiplier

        # Compute hidden dimension
        # LLaMA multiplies by 2 then divides by 3 to get 8/3 total multiplier
        # This gives hidden_dim = int(2 * 4/3 * dim) = int(8/3 * dim)
        # But the task specifies hidden_dim_multiplier=4/3, so:
        # hidden_dim = int(dim * 4/3)
        # However, for a fair comparison with standard 4x MLP, we need:
        # 3 * dim * hidden_dim ≈ 2 * dim * 4*dim = 8 * dim^2
        # So hidden_dim = (8/3) * dim ≈ 2.67 * dim
        # LLaMA uses: hidden_dim = int(2 * (4/3) * dim) = int(8/3 * dim)
        hidden_dim = int(dim * hidden_dim_multiplier * 2)

        # Ensure hidden_dim is divisible by common factors for hardware efficiency
        # Round up to nearest multiple of 256 (common for GPU efficiency)
        # But for simplicity, we'll keep the direct calculation
        self.hidden_dim = hidden_dim

        # Gate projection: x -> gate
        # Will have Swish applied to it
        self.w_gate = nn.Linear(dim, hidden_dim, bias=bias)

        # Value projection: x -> value
        # Multiplied elementwise with Swish(gate)
        self.w_value = nn.Linear(dim, hidden_dim, bias=bias)

        # Output projection: hidden -> output
        # Projects back to input dimension
        self.w_out = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply SwiGLU activation.

        Args:
            x: Input tensor of shape (..., dim)

        Returns:
            Output tensor of same shape as input
        """
        # Compute gate and value projections
        gate = self.w_gate(x)
        value = self.w_value(x)

        # Apply Swish activation to gate: Swish(x) = x * sigmoid(x)
        # torch.nn.functional.silu is the same as Swish
        swish_gate = torch.nn.functional.silu(gate)

        # Elementwise multiplication of Swish(gate) and value
        hidden = swish_gate * value

        # Project back to input dimension
        output = self.w_out(hidden)

        return output

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"hidden_dim_multiplier={self.hidden_dim_multiplier:.4f}"
        )


# ========== TEST & VALIDATION ==========


def test_swiglu_basic():
    """Test basic SwiGLU functionality."""
    print("Testing SwiGLU basic functionality...")

    dim = 64
    batch_size = 2
    seq_len = 16

    # Create SwiGLU
    swiglu = SwiGLU(dim)

    # Check hidden dimension calculation
    expected_hidden = int(dim * (4 / 3) * 2)  # = int(170.67) = 170
    assert swiglu.hidden_dim == expected_hidden, (
        f"Hidden dim mismatch: {swiglu.hidden_dim} vs {expected_hidden}"
    )
    print(f"  hidden_dim correct: {swiglu.hidden_dim}")

    # Create input
    x = torch.randn(batch_size, seq_len, dim)

    # Forward pass
    output = swiglu(x)

    # Check output shape matches input
    assert output.shape == x.shape, (
        f"Output shape mismatch: {output.shape} vs {x.shape}"
    )
    print(f"  output shape preserved: {output.shape}")

    print("PASSED: test_swiglu_basic")


def test_swiglu_gate_computation():
    """Test that gate computation uses Swish correctly."""
    print("Testing gate computation...")

    dim = 32
    batch_size = 1
    seq_len = 4

    swiglu = SwiGLU(dim)

    x = torch.randn(batch_size, seq_len, dim)

    # Forward pass
    output = swiglu(x)

    # Manual computation to verify
    gate = swiglu.w_gate(x)
    value = swiglu.w_value(x)

    # Swish = x * sigmoid(x) = SiLU
    swish_gate_manual = gate * torch.sigmoid(gate)
    swish_gate_torch = torch.nn.functional.silu(gate)

    # Verify Swish computation
    assert torch.allclose(swish_gate_manual, swish_gate_torch, atol=1e-6), (
        "Swish manual and torch.silu differ"
    )
    print("  Swish = x * sigmoid(x) verified")

    # Verify full computation
    hidden_manual = swish_gate_manual * value
    output_manual = swiglu.w_out(hidden_manual)

    assert torch.allclose(output, output_manual, atol=1e-6), (
        f"Output differs from manual: max diff = {(output - output_manual).abs().max():.6e}"
    )
    print("  full forward pass matches manual computation")

    print("PASSED: test_swiglu_gate_computation")


def test_swiglu_swish_activation():
    """Test that Swish activation works correctly."""
    print("Testing Swish activation behavior...")

    dim = 16
    swiglu = SwiGLU(dim)

    # Test Swish properties
    # 1. Swish(0) = 0 * sigmoid(0) = 0 * 0.5 = 0
    gate_zeros = torch.zeros(1, 1, swiglu.hidden_dim)
    swish_zeros = torch.nn.functional.silu(gate_zeros)
    assert torch.allclose(swish_zeros, torch.zeros_like(swish_zeros), atol=1e-6), (
        f"Swish(0) should be 0, got {swish_zeros}"
    )
    print("  Swish(0) = 0 verified")

    # 2. Swish is approximately linear for large positive x
    # Swish(x) = x * sigmoid(x) ≈ x * 1 = x for large x
    large_positive = torch.ones(1, 1, swiglu.hidden_dim) * 10
    swish_large = torch.nn.functional.silu(large_positive)
    assert torch.allclose(swish_large, large_positive, atol=0.1), (
        f"Swish(10) ≈ 10, got {swish_large}"
    )
    print("  Swish(x) ≈ x for large positive x")

    # 3. Swish is non-negative for positive x (since sigmoid > 0)
    positive = torch.randn(1, 1, swiglu.hidden_dim).abs() + 0.1
    swish_positive = torch.nn.functional.silu(positive)
    assert (swish_positive >= 0).all(), "Swish of positive should be non-negative"
    print("  Swish(x) >= 0 for x > 0")

    print("PASSED: test_swiglu_swish_activation")


def test_swiglu_elementwise_multiplication():
    """Test that elementwise multiplication is applied correctly."""
    print("Testing elementwise multiplication...")

    dim = 32
    batch_size = 2
    seq_len = 8

    swiglu = SwiGLU(dim)

    x = torch.randn(batch_size, seq_len, dim)

    # Get intermediate values
    gate = swiglu.w_gate(x)
    value = swiglu.w_value(x)
    swish_gate = torch.nn.functional.silu(gate)

    # Elementwise multiplication should be: hidden = swish_gate * value
    hidden = swish_gate * value

    # Check shapes match
    assert hidden.shape == gate.shape == value.shape, (
        f"Shape mismatch: hidden={hidden.shape}, gate={gate.shape}, value={value.shape}"
    )
    print(f"  elementwise multiplication preserves shape: {hidden.shape}")

    # Verify it's elementwise (not matrix multiplication)
    # Check one element manually
    hidden_manual = swish_gate[0, 0, 0] * value[0, 0, 0]
    assert torch.allclose(hidden[0, 0, 0], hidden_manual), (
        "Elementwise multiplication not correct"
    )
    print("  elementwise multiplication verified (not matmul)")

    print("PASSED: test_swiglu_elementwise_multiplication")


def test_swiglu_no_bias():
    """Test that SwiGLU has no bias by default."""
    print("Testing no bias in projections...")

    dim = 64
    swiglu = SwiGLU(dim, bias=False)

    # Check that Linear layers have no bias
    assert swiglu.w_gate.bias is None, "w_gate should have no bias"
    assert swiglu.w_value.bias is None, "w_value should have no bias"
    assert swiglu.w_out.bias is None, "w_out should have no bias"
    print("  all projections have no bias (bias=None)")

    # Test with bias=True
    swiglu_with_bias = SwiGLU(dim, bias=True)
    assert swiglu_with_bias.w_gate.bias is not None, "w_gate should have bias"
    assert swiglu_with_bias.w_value.bias is not None, "w_value should have bias"
    assert swiglu_with_bias.w_out.bias is not None, "w_out should have bias"
    print("  bias=True creates bias parameters")

    print("PASSED: test_swiglu_no_bias")


def test_swiglu_gradient():
    """Test that gradients flow correctly through SwiGLU."""
    print("Testing gradient flow...")

    dim = 64
    batch_size = 2
    seq_len = 16

    swiglu = SwiGLU(dim)

    # Create input with gradient tracking
    x = torch.randn(batch_size, seq_len, dim, requires_grad=True)

    # Forward pass
    output = swiglu(x)

    # Compute loss and backward
    loss = output.sum()
    loss.backward()

    # Check input gradient
    assert x.grad is not None, "Input gradient is None"
    assert not torch.isnan(x.grad).any(), "Input gradient contains NaN"
    assert not torch.isinf(x.grad).any(), "Input gradient contains Inf"
    print("  input gradient exists and is finite")

    # Check parameter gradients
    for name, param in swiglu.named_parameters():
        assert param.grad is not None, f"{name} gradient is None"
        assert not torch.isnan(param.grad).any(), f"{name} gradient contains NaN"
    print("  all parameter gradients exist and are finite")

    print("PASSED: test_swiglu_gradient")


def test_swiglu_hidden_dim_multiplier():
    """Test different hidden_dim_multiplier values."""
    print("Testing hidden_dim_multiplier variations...")

    dim = 96  # Divisible by 3 for clean calculation

    # Default multiplier (4/3)
    swiglu_default = SwiGLU(dim)
    expected_default = int(dim * (4 / 3) * 2)  # = int(256) = 256
    assert swiglu_default.hidden_dim == expected_default, (
        f"Default hidden_dim mismatch: {swiglu_default.hidden_dim} vs {expected_default}"
    )
    print(f"  multiplier=4/3: hidden_dim={swiglu_default.hidden_dim}")

    # Custom multiplier
    swiglu_custom = SwiGLU(dim, hidden_dim_multiplier=2.0)
    expected_custom = int(dim * 2.0 * 2)  # = 384
    assert swiglu_custom.hidden_dim == expected_custom, (
        f"Custom hidden_dim mismatch: {swiglu_custom.hidden_dim} vs {expected_custom}"
    )
    print(f"  multiplier=2.0: hidden_dim={swiglu_custom.hidden_dim}")

    # Verify both work with forward pass
    x = torch.randn(1, 1, dim)
    output_default = swiglu_default(x)
    output_custom = swiglu_custom(x)
    assert output_default.shape == (1, 1, dim)
    assert output_custom.shape == (1, 1, dim)
    print("  both configurations produce correct output shape")

    print("PASSED: test_swiglu_hidden_dim_multiplier")


def test_swiglu_output_shape():
    """Test that output shape always matches input shape."""
    print("Testing output shape for various input shapes...")

    dim = 64
    swiglu = SwiGLU(dim)

    # Test various input shapes
    test_shapes = [
        (dim,),  # 1D
        (1, dim),  # 2D
        (2, 8, dim),  # 3D (batch, seq, dim)
        (4, 16, 32, dim),  # 4D
    ]

    for shape in test_shapes:
        x = torch.randn(*shape)
        output = swiglu(x)
        assert output.shape == shape, (
            f"Shape mismatch for {shape}: output={output.shape}"
        )
        print(f"  input shape {shape} -> output shape {output.shape}")

    print("PASSED: test_swiglu_output_shape")


def run_all_tests():
    """Run all SwiGLU tests."""
    print("=" * 60)
    print("Running SwiGLU Tests")
    print("=" * 60)
    print()

    test_swiglu_basic()
    print()

    test_swiglu_gate_computation()
    print()

    test_swiglu_swish_activation()
    print()

    test_swiglu_elementwise_multiplication()
    print()

    test_swiglu_no_bias()
    print()

    test_swiglu_gradient()
    print()

    test_swiglu_hidden_dim_multiplier()
    print()

    test_swiglu_output_shape()
    print()

    print("=" * 60)
    print("All SwiGLU tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
