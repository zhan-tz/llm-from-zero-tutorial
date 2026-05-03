"""
Expert Network for Mixture of Experts (MoE)
===========================================

Implements a 2-layer MLP expert with SwiGLU activation.
Each expert processes tokens routed to it by the Router.

Key Design Decisions:
- Uses SwiGLU activation (gate * value pattern) for better performance
- 2-layer MLP: up-projection with gating -> down-projection
- No bias in projections (LLaMA style for efficiency)
- Optional dropout for regularization

Formula:
    Expert(x) = (SiLU(x @ W_gate) ⊙ (x @ W_up)) @ W_down
    where SiLU(x) = x * sigmoid(x) (Swish activation)

Thinking Process:
1. Why SwiGLU? Gating mechanism allows expert to selectively pass information.
   The gate controls which features are amplified or suppressed.
2. Why 2 layers? Standard FFN pattern: expand to hidden dimension, then project back.
   The gating happens in the expansion phase.
3. Why no bias? LLaMA-style efficiency, reduces parameters without performance loss.

Common Pitfalls:
- Using GELU instead of SwiGLU (use SwiGLU for LLaMA compatibility)
- Adding bias to projections (LLaMA uses bias=False)
- Forgetting that SiLU = Swish = x * sigmoid(x)
- Not normalizing expert outputs in MoE combination

Reference:
- Switch Transformer (https://arxiv.org/abs/2101.03961)
- Mixtral of Experts (https://arxiv.org/abs/2401.04040)
- GLU Variants Improve Transformer (https://arxiv.org/abs/2002.05202)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """
    Expert network for Mixture of Experts models.

    Implements a 2-layer MLP with SwiGLU activation.
    This expert is designed to be used with the Router for top-k routing.

    Architecture:
        1. Gate projection: x -> gate (n_inner)
        2. Up projection: x -> value (n_inner)
        3. SwiGLU activation: SiLU(gate) * value
        4. Down projection: hidden -> output (n_embd)

    Args:
        n_embd: Input and output embedding dimension
        n_inner: Hidden dimension (intermediate size)
        n_layers: Number of MLP layers (default: 2, kept for API compatibility)
        dropout: Dropout probability (default: 0.0)
        bias: Whether to use bias in projections (default: False)
    """

    def __init__(
        self,
        n_embd: int,
        n_inner: int,
        n_layers: int = 2,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()

        # Validate parameters
        if n_embd <= 0:
            raise ValueError(f"n_embd must be positive, got {n_embd}")
        if n_inner <= 0:
            raise ValueError(f"n_inner must be positive, got {n_inner}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.n_embd = n_embd
        self.n_inner = n_inner
        self.n_layers = n_layers
        self.dropout_p = dropout

        # Gate projection: x -> gate
        # Will have SiLU (Swish) applied: SiLU(x) = x * sigmoid(x)
        self.w_gate = nn.Linear(n_embd, n_inner, bias=bias)

        # Up projection: x -> value
        # Multiplied elementwise with SiLU(gate)
        self.w_up = nn.Linear(n_embd, n_inner, bias=bias)

        # Down projection: hidden -> output
        # Projects back to embedding dimension
        self.w_down = nn.Linear(n_inner, n_embd, bias=bias)

        # Dropout layer (optional)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the expert network.

        Applies SwiGLU activation pattern:
            output = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down

        Args:
            x: Input tensor of shape (..., n_embd)
               Can be (batch, seq_len, n_embd) or (batch*seq_len*top_k, n_embd)

        Returns:
            Output tensor of same shape as input (..., n_embd)
        """
        # Compute gate and up projections
        gate = self.w_gate(x)  # (..., n_inner)
        up = self.w_up(x)  # (..., n_inner)

        # Apply SiLU (Swish) activation to gate: SiLU(x) = x * sigmoid(x)
        # F.silu is equivalent to x * torch.sigmoid(x)
        gate_activated = F.silu(gate)

        # Elementwise multiplication (SwiGLU pattern)
        hidden = gate_activated * up

        # Apply dropout if configured
        hidden = self.dropout(hidden)

        # Project back to embedding dimension
        output = self.w_down(hidden)

        return output

    def extra_repr(self) -> str:
        """Return extra representation string for printing."""
        return (
            f"n_embd={self.n_embd}, "
            f"n_inner={self.n_inner}, "
            f"n_layers={self.n_layers}, "
            f"dropout={self.dropout_p}"
        )


# ============================================================================
# Tests
# ============================================================================


def test_expert_creation():
    """Test Expert module creation with valid parameters."""
    print("Testing Expert creation...")

    expert = Expert(n_embd=384, n_inner=1024)

    assert expert.n_embd == 384
    assert expert.n_inner == 1024
    assert expert.n_layers == 2
    assert expert.dropout_p == 0.0

    # Check projections exist
    assert hasattr(expert, "w_gate")
    assert hasattr(expert, "w_up")
    assert hasattr(expert, "w_down")

    # Check projection dimensions
    assert expert.w_gate.in_features == 384
    assert expert.w_gate.out_features == 1024
    assert expert.w_up.in_features == 384
    assert expert.w_up.out_features == 1024
    assert expert.w_down.in_features == 1024
    assert expert.w_down.out_features == 384

    # Check no bias by default
    assert expert.w_gate.bias is None
    assert expert.w_up.bias is None
    assert expert.w_down.bias is None

    print("✓ Expert creation test passed")


def test_expert_forward_shape():
    """Test that Expert forward produces correct output shape."""
    print("Testing Expert forward shape...")

    n_embd = 384
    n_inner = 1024
    batch_size = 4
    seq_len = 16

    expert = Expert(n_embd, n_inner)
    x = torch.randn(batch_size, seq_len, n_embd)

    output = expert(x)

    # Check output shape matches input
    assert output.shape == x.shape, (
        f"Output shape mismatch: {output.shape} vs {x.shape}"
    )

    print(f"✓ Forward shape test passed: input {x.shape} -> output {output.shape}")


def test_expert_swiglu_activation():
    """Test that SwiGLU activation works correctly."""
    print("Testing SwiGLU activation...")

    n_embd = 64
    n_inner = 128

    expert = Expert(n_embd, n_inner)

    x = torch.randn(2, 4, n_embd)

    # Forward pass
    output = expert(x)

    # Manual computation to verify SwiGLU pattern
    gate = expert.w_gate(x)
    up = expert.w_up(x)

    # SiLU = Swish = x * sigmoid(x)
    gate_silu = F.silu(gate)
    gate_manual = gate * torch.sigmoid(gate)

    # Verify SiLU computation
    assert torch.allclose(gate_silu, gate_manual, atol=1e-6), (
        "SiLU differs from manual computation"
    )

    # Verify elementwise multiplication
    hidden_manual = gate_silu * up
    output_manual = expert.w_down(hidden_manual)

    assert torch.allclose(output, output_manual, atol=1e-6), (
        f"Output differs from manual: max diff = {(output - output_manual).abs().max():.6e}"
    )

    print("✓ SwiGLU activation test passed")


def test_expert_gradient_flow():
    """Test that gradients flow through both layers."""
    print("Testing gradient flow...")

    n_embd = 64
    n_inner = 128
    batch_size = 2
    seq_len = 8

    expert = Expert(n_embd, n_inner)

    # Create input with gradient tracking
    x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

    # Forward pass
    output = expert(x)

    # Compute loss and backward
    loss = output.sum()
    loss.backward()

    # Check input gradient
    assert x.grad is not None, "Input gradient is None"
    assert not torch.isnan(x.grad).any(), "Input gradient contains NaN"
    assert not torch.isinf(x.grad).any(), "Input gradient contains Inf"
    print("  input gradient exists and is finite")

    # Check parameter gradients
    for name, param in expert.named_parameters():
        assert param.grad is not None, f"{name} gradient is None"
        assert not torch.isnan(param.grad).any(), f"{name} gradient contains NaN"
        assert not torch.isinf(param.grad).any(), f"{name} gradient contains Inf"

    print("  all parameter gradients exist and are finite")
    print("✓ Gradient flow test passed")


def test_expert_output_shape_various():
    """Test output shape for various input shapes."""
    print("Testing various input shapes...")

    n_embd = 64
    n_inner = 128

    expert = Expert(n_embd, n_inner)

    # Test various input shapes
    test_shapes = [
        (n_embd,),  # 1D
        (1, n_embd),  # 2D
        (2, 8, n_embd),  # 3D (batch, seq, dim)
        (4, 16, 32, n_embd),  # 4D
    ]

    for shape in test_shapes:
        x = torch.randn(*shape)
        output = expert(x)
        assert output.shape == shape, (
            f"Shape mismatch for {shape}: output={output.shape}"
        )
        print(f"  input shape {shape} -> output shape {output.shape}")

    print("✓ Various input shapes test passed")


def test_expert_dropout():
    """Test that dropout is applied correctly."""
    print("Testing dropout...")

    n_embd = 64
    n_inner = 128

    # Expert with dropout
    expert = Expert(n_embd, n_inner, dropout=0.5)
    expert.train()  # Enable dropout

    x = torch.randn(10, 10, n_embd)

    # Multiple forward passes should give different results due to dropout
    outputs = [expert(x) for _ in range(3)]

    # At least one pair should differ
    differs = False
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            if not torch.allclose(outputs[i], outputs[j], atol=1e-6):
                differs = True
                break
        if differs:
            break

    assert differs, "Dropout should cause outputs to differ in training mode"

    # In eval mode, dropout should be disabled
    expert.eval()
    out1 = expert(x)
    out2 = expert(x)
    assert torch.allclose(out1, out2), "Dropout should be disabled in eval mode"

    print("✓ Dropout test passed")


def test_expert_no_bias():
    """Test that Expert has no bias by default."""
    print("Testing no bias in projections...")

    n_embd = 64
    n_inner = 128

    expert = Expert(n_embd, n_inner, bias=False)

    # Check that Linear layers have no bias
    assert expert.w_gate.bias is None, "w_gate should have no bias"
    assert expert.w_up.bias is None, "w_up should have no bias"
    assert expert.w_down.bias is None, "w_down should have no bias"
    print("  all projections have no bias (bias=None)")

    # Test with bias=True
    expert_with_bias = Expert(n_embd, n_inner, bias=True)
    assert expert_with_bias.w_gate.bias is not None, "w_gate should have bias"
    assert expert_with_bias.w_up.bias is not None, "w_up should have bias"
    assert expert_with_bias.w_down.bias is not None, "w_down should have bias"
    print("  bias=True creates bias parameters")

    print("✓ No bias test passed")


def test_expert_parameter_validation():
    """Test that invalid parameters raise errors."""
    print("Testing parameter validation...")

    # Test invalid n_embd
    try:
        Expert(n_embd=-1, n_inner=128)
        assert False, "Should raise ValueError for negative n_embd"
    except ValueError:
        pass

    # Test invalid n_inner
    try:
        Expert(n_embd=64, n_inner=0)
        assert False, "Should raise ValueError for zero n_inner"
    except ValueError:
        pass

    # Test invalid dropout
    try:
        Expert(n_embd=64, n_inner=128, dropout=1.5)
        assert False, "Should raise ValueError for invalid dropout"
    except ValueError:
        pass

    print("✓ Parameter validation test passed")


def test_expert_llama_config_compatibility():
    """Test Expert with LLaMA-style configuration."""
    print("Testing LLaMA config compatibility...")

    # Use LLaMA_0_1BConfig dimensions
    n_embd = 384
    n_inner = 1024  # Typical FFN hidden dimension

    expert = Expert(n_embd=n_embd, n_inner=n_inner)

    # Simulate a batch of tokens
    batch_size = 4
    seq_len = 256  # LLaMA block_size
    x = torch.randn(batch_size, seq_len, n_embd)

    output = expert(x)

    assert output.shape == (batch_size, seq_len, n_embd)

    print(f"✓ LLaMA config compatibility test passed")


def test_expert_moe_compatibility():
    """Test Expert is compatible with Router's top-k routing."""
    print("Testing MoE compatibility...")

    n_embd = 64
    n_inner = 128
    n_experts = 4
    top_k = 2
    batch_size = 2
    seq_len = 8

    # Create multiple experts
    experts = nn.ModuleList([Expert(n_embd, n_inner) for _ in range(n_experts)])

    # Simulate router output
    # Each token is routed to top_k experts
    routing_indices = torch.randint(0, n_experts, (batch_size, seq_len, top_k))
    routing_weights = torch.softmax(torch.randn(batch_size, seq_len, top_k), dim=-1)

    x = torch.randn(batch_size, seq_len, n_embd)

    # Process through routed experts
    output = torch.zeros_like(x)
    for k in range(top_k):
        for e in range(n_experts):
            # Find tokens routed to expert e at position k
            mask = routing_indices[:, :, k] == e
            if mask.any():
                # Get tokens for this expert
                expert_input = x[mask]  # (n_tokens, n_embd)
                expert_output = experts[e](expert_input)
                # Add weighted output
                output[mask] += (
                    routing_weights[:, :, k][mask].unsqueeze(-1) * expert_output
                )

    # Verify output shape
    assert output.shape == x.shape

    print("✓ MoE compatibility test passed")


def test_expert_silu_properties():
    """Test SiLU (Swish) activation properties."""
    print("Testing SiLU activation properties...")

    n_embd = 32
    n_inner = 64
    expert = Expert(n_embd, n_inner)

    # Test SiLU properties
    # 1. SiLU(0) = 0 * sigmoid(0) = 0 * 0.5 = 0
    zeros = torch.zeros(1, 1, n_inner)
    silu_zeros = F.silu(zeros)
    assert torch.allclose(silu_zeros, torch.zeros_like(silu_zeros), atol=1e-6), (
        f"SiLU(0) should be 0, got {silu_zeros}"
    )
    print("  SiLU(0) = 0 verified")

    # 2. SiLU is approximately linear for large positive x
    large_positive = torch.ones(1, 1, n_inner) * 10
    silu_large = F.silu(large_positive)
    assert torch.allclose(silu_large, large_positive, atol=0.1), (
        f"SiLU(10) ≈ 10, got {silu_large}"
    )
    print("  SiLU(x) ≈ x for large positive x")

    # 3. SiLU is non-negative for positive x
    positive = torch.randn(1, 1, n_inner).abs() + 0.1
    silu_positive = F.silu(positive)
    assert (silu_positive >= 0).all(), "SiLU of positive should be non-negative"
    print("  SiLU(x) >= 0 for x > 0")

    print("✓ SiLU properties test passed")


def run_tests():
    """Run all Expert tests."""
    print("\n" + "=" * 60)
    print("Running Expert Tests")
    print("=" * 60 + "\n")

    test_expert_creation()
    print()

    test_expert_forward_shape()
    print()

    test_expert_swiglu_activation()
    print()

    test_expert_gradient_flow()
    print()

    test_expert_output_shape_various()
    print()

    test_expert_dropout()
    print()

    test_expert_no_bias()
    print()

    test_expert_parameter_validation()
    print()

    test_expert_llama_config_compatibility()
    print()

    test_expert_moe_compatibility()
    print()

    test_expert_silu_properties()
    print()

    print("=" * 60)
    print("All Expert tests passed! ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
