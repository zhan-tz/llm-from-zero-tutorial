"""
Mixture of Experts (MoE) Block
==============================

Implements sparse expert routing with top-k selection.
Combines Router and Expert modules for conditional computation.

Key Design Decisions:
- Uses Router for top-k routing with optional load balancing loss
- Uses Expert modules for processing routed tokens
- Weighted aggregation based on routing probabilities
- Supports both training (with aux_loss) and inference modes

Formula:
    MoE(x) = Σ_k w_k * Expert_k(x)
    where k are the top-k experts selected by Router

Thinking Process:
1. Why MoE? Conditional computation - different experts specialize on different patterns.
   This allows scaling model capacity without scaling compute linearly.
2. Why top-k? Sparse routing - only k experts process each token.
   Full routing (all experts) would be too expensive.
3. Why weighted sum? Router assigns different importance to different experts.
   This allows smooth interpolation between expert outputs.

Common Pitfalls:
- Processing all tokens through all experts (use top-k routing)
- Forgetting to weight expert outputs by routing weights
- Not returning aux_loss for load balancing during training
- Inefficient expert dispatch (use index-based batched operations)

Reference:
- Switch Transformer (https://arxiv.org/abs/2101.03961)
- DeepSeek MoE (https://arxiv.org/abs/2401.02966)
- Mixtral of Experts (https://arxiv.org/abs/2401.04040)
"""

import torch
import torch.nn as nn

from .router import Router
from .expert import Expert


class MoEBlock(nn.Module):
    """
    Mixture of Experts Block with top-k routing.

    Routes each token to top-k experts and aggregates their outputs.
    Combines Router for expert selection with Expert modules for processing.

    Architecture:
        1. Router: selects top-k experts for each token
        2. Experts: process tokens routed to them
        3. Aggregation: weighted sum of expert outputs

    Args:
        n_embd: Input and output embedding dimension
        n_experts: Number of expert networks
        top_k: Number of experts to route each token to (default: 2)
        hidden_dim: Hidden dimension for expert MLPs (default: n_embd * 4)
        use_aux_loss: Whether to compute load balancing loss (default: False)
        dropout: Dropout probability for experts (default: 0.0)
        bias: Whether to use bias in expert projections (default: False)

    Example:
        >>> moe = MoEBlock(n_embd=384, n_experts=8, top_k=2)
        >>> x = torch.randn(4, 256, 384)  # (batch, seq, dim)
        >>> output, aux_loss = moe(x)
        >>> output.shape
        torch.Size([4, 256, 384])
    """

    def __init__(
        self,
        n_embd: int,
        n_experts: int,
        top_k: int = 2,
        hidden_dim: int | None = None,
        use_aux_loss: bool = False,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()

        # Validate parameters
        if n_embd <= 0:
            raise ValueError(f"n_embd must be positive, got {n_embd}")
        if n_experts <= 0:
            raise ValueError(f"n_experts must be positive, got {n_experts}")
        if top_k <= 0 or top_k > n_experts:
            raise ValueError(f"top_k must be in range [1, n_experts], got {top_k}")

        self.n_embd = n_embd
        self.n_experts = n_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim or n_embd * 4
        self.use_aux_loss = use_aux_loss

        # Router for top-k expert selection
        self.router = Router(
            n_embd=n_embd,
            n_experts=n_experts,
            top_k=top_k,
            use_aux_loss=use_aux_loss,
        )

        # List of expert networks
        self.experts = nn.ModuleList(
            [
                Expert(
                    n_embd=n_embd,
                    n_inner=self.hidden_dim,
                    dropout=dropout,
                    bias=bias,
                )
                for _ in range(n_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: route tokens to top-k experts and aggregate outputs.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            tuple of:
                - output: Aggregated expert outputs, shape (batch, seq_len, n_embd)
                - aux_loss: Load balancing loss (0 if use_aux_loss=False)
        """
        batch_size, seq_len, n_embd = x.shape

        # Step 1: Get routing decisions from Router
        # routing_weights: (batch, seq_len, top_k) - normalized weights for top-k experts
        # routing_indices: (batch, seq_len, top_k) - indices of selected experts
        # aux_loss: scalar - load balancing loss
        routing_weights, routing_indices, aux_loss = self.router(x)

        # Step 2: Initialize output tensor
        output = torch.zeros_like(x)

        # Step 3: Process tokens through their assigned experts
        # We iterate over each expert and process tokens routed to it
        # This is more efficient than iterating over each position

        # Flatten batch and sequence dimensions for easier indexing
        # x_flat: (batch * seq_len, n_embd)
        x_flat = x.view(-1, n_embd)

        # Flatten routing info
        # routing_weights_flat: (batch * seq_len, top_k)
        # routing_indices_flat: (batch * seq_len, top_k)
        routing_weights_flat = routing_weights.view(-1, self.top_k)
        routing_indices_flat = routing_indices.view(-1, self.top_k)

        # Process each expert
        for expert_idx in range(self.n_experts):
            # Find all positions where this expert is selected (at any top-k position)
            # expert_mask: (batch * seq_len, top_k) - True where expert_idx is selected
            expert_mask = routing_indices_flat == expert_idx

            # Get positions where this expert is used
            # positions: (n_selected,) - flattened indices
            positions = expert_mask.any(dim=-1).nonzero(as_tuple=True)[0]

            if positions.numel() == 0:
                # No tokens routed to this expert
                continue

            # Get weights for this expert at selected positions
            # We need to find which top-k position this expert is at
            # expert_weights: (n_selected,) - routing weights for this expert
            expert_weights = torch.zeros(
                positions.shape[0], device=x.device, dtype=x.dtype
            )

            # Get tokens for this expert
            expert_input = x_flat[positions]  # (n_selected, n_embd)

            # Process through expert
            expert_output = self.experts[expert_idx](
                expert_input
            )  # (n_selected, n_embd)

            # Get routing weights for this expert
            # For each position, find the weight at the correct top-k index
            for k in range(self.top_k):
                k_mask = expert_mask[positions, k]  # (n_selected,)
                expert_weights[k_mask] = routing_weights_flat[positions[k_mask], k]

            # Add weighted output to final result
            # We use index_add_ for efficient scatter-add
            weighted_output = expert_output * expert_weights.unsqueeze(-1)
            output_flat = output.view(-1, n_embd)
            output_flat.index_add_(0, positions, weighted_output)

        return output, aux_loss

    def extra_repr(self) -> str:
        """Return extra representation string for printing."""
        return (
            f"n_embd={self.n_embd}, "
            f"n_experts={self.n_experts}, "
            f"top_k={self.top_k}, "
            f"hidden_dim={self.hidden_dim}, "
            f"use_aux_loss={self.use_aux_loss}"
        )


# ============================================================================
# Tests
# ============================================================================


def test_moe_creation():
    """Test MoEBlock creation with valid parameters."""
    print("Testing MoEBlock creation...")

    moe = MoEBlock(n_embd=384, n_experts=8, top_k=2)

    assert moe.n_embd == 384
    assert moe.n_experts == 8
    assert moe.top_k == 2
    assert moe.hidden_dim == 384 * 4  # Default: n_embd * 4
    assert moe.use_aux_loss == False

    # Check components exist
    assert hasattr(moe, "router")
    assert hasattr(moe, "experts")
    assert len(moe.experts) == 8

    # Check each expert is an Expert instance
    for expert in moe.experts:
        assert isinstance(expert, Expert)

    print("✓ MoEBlock creation test passed")


def test_moe_forward_shape():
    """Test that MoEBlock forward produces correct output shapes."""
    print("Testing MoEBlock forward shape...")

    n_embd = 384
    n_experts = 8
    top_k = 2
    batch_size = 4
    seq_len = 16

    moe = MoEBlock(n_embd, n_experts, top_k)
    x = torch.randn(batch_size, seq_len, n_embd)

    output, aux_loss = moe(x)

    # Check shapes
    assert output.shape == (batch_size, seq_len, n_embd), (
        f"Expected output shape {(batch_size, seq_len, n_embd)}, got {output.shape}"
    )
    assert aux_loss.item() == 0.0, "Expected aux_loss=0 when use_aux_loss=False"

    print(f"✓ Forward shape test passed: input {x.shape} -> output {output.shape}")


def test_moe_router_expert_selection():
    """Test that MoE uses Router for expert selection."""
    print("Testing Router expert selection in MoE...")

    n_embd = 64
    n_experts = 4
    top_k = 2
    batch_size = 2
    seq_len = 8

    moe = MoEBlock(n_embd, n_experts, top_k)
    x = torch.randn(batch_size, seq_len, n_embd)

    # Get router output directly
    with torch.no_grad():
        routing_weights, routing_indices, _ = moe.router(x)

    # Verify routing shapes
    assert routing_weights.shape == (batch_size, seq_len, top_k)
    assert routing_indices.shape == (batch_size, seq_len, top_k)

    # Verify indices are valid expert indices
    assert (routing_indices >= 0).all() and (routing_indices < n_experts).all()

    # Verify weights sum to 1
    weight_sums = routing_weights.sum(dim=-1)
    assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)

    print("✓ Router expert selection test passed")


def test_moe_expert_processing():
    """Test that experts process routed tokens correctly."""
    print("Testing expert processing...")

    n_embd = 32
    n_experts = 4
    top_k = 2
    batch_size = 2
    seq_len = 4

    moe = MoEBlock(n_embd, n_experts, top_k, hidden_dim=64)

    # Create input with known values
    x = torch.randn(batch_size, seq_len, n_embd)

    # Get routing decisions
    with torch.no_grad():
        routing_weights, routing_indices, _ = moe.router(x)

    # Run MoE forward
    output, _ = moe(x)

    # Verify output is not all zeros (experts actually processed something)
    assert output.abs().sum() > 0, "Output is all zeros - experts didn't process"

    # Manually compute expected output for verification
    expected_output = torch.zeros_like(x)
    x_flat = x.view(-1, n_embd)
    routing_weights_flat = routing_weights.view(-1, top_k)
    routing_indices_flat = routing_indices.view(-1, top_k)

    for pos in range(batch_size * seq_len):
        for k in range(top_k):
            expert_idx = routing_indices_flat[pos, k].item()
            weight = routing_weights_flat[pos, k]
            token = x_flat[pos : pos + 1]
            expert_out = moe.experts[expert_idx](token)
            expected_output.view(-1, n_embd)[pos] += weight * expert_out.squeeze(0)

    assert torch.allclose(output, expected_output, atol=1e-5), (
        f"Output doesn't match manual computation, max diff = {(output - expected_output).abs().max():.6e}"
    )

    print("✓ Expert processing test passed")


def test_moe_output_aggregation():
    """Test that output aggregation uses routing weights correctly."""
    print("Testing output aggregation with routing weights...")

    n_embd = 32
    n_experts = 4
    top_k = 2
    batch_size = 1
    seq_len = 1

    moe = MoEBlock(n_embd, n_experts, top_k, hidden_dim=64)

    # Single token for simplicity
    x = torch.randn(1, 1, n_embd)

    # Get output
    output, _ = moe(x)

    # Get routing info
    with torch.no_grad():
        routing_weights, routing_indices, _ = moe.router(x)

    # Manually compute weighted sum
    expected = torch.zeros(1, 1, n_embd)
    for k in range(top_k):
        expert_idx = routing_indices[0, 0, k].item()
        weight = routing_weights[0, 0, k]
        expert_out = moe.experts[expert_idx](x)
        expected += weight * expert_out

    assert torch.allclose(output, expected, atol=1e-5), (
        f"Aggregation doesn't match, max diff = {(output - expected).abs().max():.6e}"
    )

    print("✓ Output aggregation test passed")


def test_moe_aux_loss_disabled():
    """Test that auxiliary loss is zero when disabled."""
    print("Testing auxiliary loss disabled...")

    moe = MoEBlock(n_embd=128, n_experts=8, top_k=2, use_aux_loss=False)
    x = torch.randn(4, 16, 128)

    _, aux_loss = moe(x)

    assert aux_loss.item() == 0.0, f"Expected aux_loss=0, got {aux_loss.item()}"

    print("✓ Aux loss disabled test passed")


def test_moe_aux_loss_enabled():
    """Test that auxiliary loss is computed when enabled."""
    print("Testing auxiliary loss enabled...")

    moe = MoEBlock(n_embd=128, n_experts=8, top_k=2, use_aux_loss=True)
    x = torch.randn(4, 16, 128)

    _, aux_loss = moe(x)

    # Aux loss should be positive
    assert aux_loss.item() > 0, f"Expected aux_loss > 0, got {aux_loss.item()}"

    # Aux loss should be bounded
    assert aux_loss.item() < moe.n_experts, f"Aux loss too large: {aux_loss.item()}"

    print(f"✓ Aux loss enabled test passed (aux_loss={aux_loss.item():.4f})")


def test_moe_gradient_flow():
    """Test that gradients flow through MoE block."""
    print("Testing gradient flow...")

    n_embd = 64
    n_experts = 4
    top_k = 2

    moe = MoEBlock(n_embd, n_experts, top_k)
    x = torch.randn(2, 4, n_embd, requires_grad=True)

    # Forward pass
    output, aux_loss = moe(x)

    # Compute total loss
    loss = output.sum() + aux_loss
    loss.backward()

    # Check input gradient
    assert x.grad is not None, "No gradient for input"
    assert x.grad.abs().sum() > 0, "Gradient for input is all zeros"

    # Check router gradient
    assert moe.router.gate.weight.grad is not None, "No gradient for router gate"
    assert moe.router.gate.weight.grad.abs().sum() > 0, (
        "Router gate gradient is all zeros"
    )

    # Check expert gradients
    for i, expert in enumerate(moe.experts):
        assert expert.w_gate.weight.grad is not None, (
            f"No gradient for expert {i} w_gate"
        )
        assert expert.w_up.weight.grad is not None, f"No gradient for expert {i} w_up"
        assert expert.w_down.weight.grad is not None, (
            f"No gradient for expert {i} w_down"
        )

    print("✓ Gradient flow test passed")


def test_moe_custom_hidden_dim():
    """Test MoE with custom hidden dimension."""
    print("Testing custom hidden dimension...")

    n_embd = 64
    hidden_dim = 256

    moe = MoEBlock(n_embd, n_experts=4, top_k=2, hidden_dim=hidden_dim)

    # Check expert hidden dimensions
    for expert in moe.experts:
        assert expert.n_inner == hidden_dim, f"Expected n_inner={hidden_dim}"

    # Test forward pass
    x = torch.randn(2, 4, n_embd)
    output, _ = moe(x)

    assert output.shape == x.shape

    print("✓ Custom hidden dimension test passed")


def test_moe_various_top_k():
    """Test MoE with various top_k values."""
    print("Testing various top_k values...")

    n_embd = 64
    n_experts = 8

    for top_k in [1, 2, 4, 8]:
        moe = MoEBlock(n_embd, n_experts, top_k=top_k)
        x = torch.randn(2, 4, n_embd)

        output, _ = moe(x)

        assert output.shape == (2, 4, n_embd), f"Wrong output shape for top_k={top_k}"

        # Verify router matches
        routing_weights, routing_indices, _ = moe.router(x)
        assert routing_weights.shape[-1] == top_k
        assert routing_indices.shape[-1] == top_k

    print("✓ Various top_k test passed")


def test_moe_parameter_validation():
    """Test that invalid parameters raise errors."""
    print("Testing parameter validation...")

    # Test invalid n_embd
    try:
        MoEBlock(n_embd=-1, n_experts=4, top_k=2)
        assert False, "Should raise ValueError for negative n_embd"
    except ValueError:
        pass

    # Test invalid n_experts
    try:
        MoEBlock(n_embd=64, n_experts=0, top_k=2)
        assert False, "Should raise ValueError for zero n_experts"
    except ValueError:
        pass

    # Test invalid top_k (too large)
    try:
        MoEBlock(n_embd=64, n_experts=4, top_k=5)
        assert False, "Should raise ValueError for top_k > n_experts"
    except ValueError:
        pass

    # Test invalid top_k (zero)
    try:
        MoEBlock(n_embd=64, n_experts=4, top_k=0)
        assert False, "Should raise ValueError for top_k=0"
    except ValueError:
        pass

    print("✓ Parameter validation test passed")


def test_moe_llama_config_compatibility():
    """Test MoE with LLaMA-style configuration."""
    print("Testing LLaMA config compatibility...")

    # Use LLaMA_0_1BConfig dimensions
    n_embd = 384
    n_experts = 8
    top_k = 2

    moe = MoEBlock(n_embd=n_embd, n_experts=n_experts, top_k=top_k)

    # Simulate a batch of tokens
    batch_size = 4
    seq_len = 256  # LLaMA block_size
    x = torch.randn(batch_size, seq_len, n_embd)

    output, aux_loss = moe(x)

    assert output.shape == (batch_size, seq_len, n_embd)

    print("✓ LLaMA config compatibility test passed")


def test_moe_deterministic():
    """Test that MoE is deterministic in eval mode."""
    print("Testing MoE determinism...")

    moe = MoEBlock(n_embd=64, n_experts=4, top_k=2)
    moe.eval()  # Disable dropout

    x = torch.randn(2, 4, 64)

    # Run forward twice
    with torch.no_grad():
        output1, _ = moe(x)
        output2, _ = moe(x)

    # Should get identical results
    assert torch.allclose(output1, output2, atol=1e-6), "MoE output not deterministic"

    print("✓ MoE determinism test passed")


def test_moe_sparse_activation():
    """Test that only top-k experts are activated per token."""
    print("Testing sparse activation...")

    n_embd = 32
    n_experts = 8
    top_k = 2
    batch_size = 1
    seq_len = 1

    moe = MoEBlock(n_embd, n_experts, top_k, hidden_dim=64)

    x = torch.randn(1, 1, n_embd)

    # Get routing decisions
    with torch.no_grad():
        _, routing_indices, _ = moe.router(x)

    # Count unique experts used
    unique_experts = set(routing_indices.flatten().tolist())

    # Should use exactly top_k experts (unless some expert is selected twice)
    assert len(unique_experts) <= top_k, (
        f"More than top_k experts activated: {unique_experts}"
    )

    print("✓ Sparse activation test passed")


def test_moe_training_mode():
    """Test MoE in training mode with aux_loss."""
    print("Testing training mode with aux_loss...")

    moe = MoEBlock(n_embd=64, n_experts=4, top_k=2, use_aux_loss=True)
    moe.train()

    x = torch.randn(2, 4, 64, requires_grad=True)

    # Forward pass
    output, aux_loss = moe(x)

    # Both output and aux_loss should be non-zero
    assert output.abs().sum() > 0
    assert aux_loss.item() > 0

    # Backward pass
    loss = output.sum() + 0.01 * aux_loss  # Weighted aux_loss
    loss.backward()

    # Gradients should exist
    assert x.grad is not None
    assert moe.router.gate.weight.grad is not None

    print("✓ Training mode test passed")


def run_tests():
    """Run all MoEBlock tests."""
    print("\n" + "=" * 60)
    print("Running MoEBlock Tests")
    print("=" * 60 + "\n")

    test_moe_creation()
    print()

    test_moe_forward_shape()
    print()

    test_moe_router_expert_selection()
    print()

    test_moe_expert_processing()
    print()

    test_moe_output_aggregation()
    print()

    test_moe_aux_loss_disabled()
    print()

    test_moe_aux_loss_enabled()
    print()

    test_moe_gradient_flow()
    print()

    test_moe_custom_hidden_dim()
    print()

    test_moe_various_top_k()
    print()

    test_moe_parameter_validation()
    print()

    test_moe_llama_config_compatibility()
    print()

    test_moe_deterministic()
    print()

    test_moe_sparse_activation()
    print()

    test_moe_training_mode()
    print()

    print("=" * 60)
    print("All MoEBlock tests passed! ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
