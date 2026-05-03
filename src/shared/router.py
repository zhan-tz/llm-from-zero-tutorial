"""
Router Module for Mixture of Experts (MoE)
==========================================

Implements top-k routing for MoE models.
Routes tokens to top-k experts based on learned gate weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Router(nn.Module):
    """
    Top-k Router for Mixture of Experts.

    Routes each token to top-k experts based on learned routing weights.
    Implements load balancing to prevent expert collapse.

    Args:
        n_embd: Embedding dimension (input size)
        n_experts: Number of experts to route between
        top_k: Number of experts to route each token to (default: 2)
        use_aux_loss: Whether to compute auxiliary load balancing loss (default: False)

    Reference:
        - Switch Transformer (https://arxiv.org/abs/2101.03961)
        - DeepSeek MoE (https://arxiv.org/abs/2401.02966)
    """

    def __init__(
        self, n_embd: int, n_experts: int, top_k: int = 2, use_aux_loss: bool = False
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
        self.use_aux_loss = use_aux_loss

        # Gate projection: maps input to expert logits
        # This is the core routing mechanism
        self.gate = nn.Linear(n_embd, n_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass: compute routing weights and indices.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            tuple of:
                - routing_weights: Weights for top-k experts, shape (batch, seq_len, top_k)
                - routing_indices: Indices of top-k experts, shape (batch, seq_len, top_k)
                - aux_loss: Auxiliary load balancing loss (0 if use_aux_loss=False)
        """
        # Compute gate logits: (batch, seq_len, n_experts)
        gate_logits = self.gate(x)

        # Get top-k routing
        routing_weights, routing_indices = self.top_k_routing(gate_logits)

        # Compute auxiliary loss if enabled
        if self.use_aux_loss:
            aux_loss = self._compute_aux_loss(gate_logits)
        else:
            aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)

        return routing_weights, routing_indices, aux_loss

    def top_k_routing(
        self, gate_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute top-k routing weights and indices.

        This is the core routing logic:
        1. Apply softmax to get routing probabilities
        2. Select top-k experts per token
        3. Normalize weights to sum to 1

        Args:
            gate_logits: Raw logits from gate projection, shape (batch, seq_len, n_experts)

        Returns:
            tuple of:
                - routing_weights: Normalized weights for top-k experts, shape (batch, seq_len, top_k)
                - routing_indices: Indices of selected experts, shape (batch, seq_len, top_k)
        """
        # Apply softmax to get routing probabilities (no temperature - deterministic)
        # Shape: (batch, seq_len, n_experts)
        routing_probs = F.softmax(gate_logits, dim=-1)

        # Select top-k experts and their weights
        # Shape: (batch, seq_len, top_k)
        routing_weights, routing_indices = torch.topk(routing_probs, self.top_k, dim=-1)

        # Normalize weights to sum to 1 (renormalize after top-k selection)
        # This ensures the combined expert output is properly weighted
        routing_weights = routing_weights / (
            routing_weights.sum(dim=-1, keepdim=True) + 1e-9
        )

        return routing_weights, routing_indices

    def _compute_aux_loss(self, gate_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute auxiliary load balancing loss.

        This loss encourages uniform expert utilization to prevent expert collapse.
        Based on Switch Transformer: aux_loss = n_experts * sum(f_i * P_i)
        where f_i is fraction of tokens routed to expert i,
        and P_i is average routing probability for expert i.

        Args:
            gate_logits: Raw logits from gate projection, shape (batch, seq_len, n_experts)

        Returns:
            Scalar auxiliary loss
        """
        # Get routing probabilities
        routing_probs = F.softmax(gate_logits, dim=-1)  # (batch, seq_len, n_experts)

        # Get expert assignments (top-1 for load balancing)
        expert_indices = routing_probs.argmax(dim=-1)  # (batch, seq_len)

        # Count tokens per expert (f_i in Switch Transformer)
        # One-hot encode expert assignments
        batch_size, seq_len = expert_indices.shape
        expert_mask = F.one_hot(
            expert_indices, self.n_experts
        )  # (batch, seq_len, n_experts)
        expert_mask = expert_mask.float()

        # Fraction of tokens routed to each expert
        tokens_per_expert = expert_mask.mean(dim=[0, 1])  # (n_experts,)

        # Average routing probability per expert
        prob_per_expert = routing_probs.mean(dim=[0, 1])  # (n_experts,)

        # Load balancing loss: n_experts * sum(f_i * P_i)
        aux_loss = self.n_experts * torch.sum(tokens_per_expert * prob_per_expert)

        return aux_loss


# ============================================================================
# Tests
# ============================================================================


def test_router_creation():
    """Test Router module creation with valid parameters."""
    print("Testing Router creation...")

    router = Router(n_embd=384, n_experts=8, top_k=2)

    assert router.n_embd == 384
    assert router.n_experts == 8
    assert router.top_k == 2
    assert router.use_aux_loss == False

    # Check gate projection exists
    assert hasattr(router, "gate")
    assert router.gate.in_features == 384
    assert router.gate.out_features == 8
    assert router.gate.bias is None  # No bias in LLaMA style

    print("✓ Router creation test passed")


def test_router_forward_shape():
    """Test that Router forward produces correct output shapes."""
    print("Testing Router forward shape...")

    n_embd = 384
    n_experts = 8
    top_k = 2
    batch_size = 4
    seq_len = 16

    router = Router(n_embd, n_experts, top_k)
    x = torch.randn(batch_size, seq_len, n_embd)

    routing_weights, routing_indices, aux_loss = router(x)

    # Check shapes
    assert routing_weights.shape == (batch_size, seq_len, top_k), (
        f"Expected routing_weights shape {(batch_size, seq_len, top_k)}, got {routing_weights.shape}"
    )
    assert routing_indices.shape == (batch_size, seq_len, top_k), (
        f"Expected routing_indices shape {(batch_size, seq_len, top_k)}, got {routing_indices.shape}"
    )
    assert aux_loss.item() == 0.0, "Expected aux_loss=0 when use_aux_loss=False"

    print(
        f"✓ Forward shape test passed: weights {routing_weights.shape}, indices {routing_indices.shape}"
    )


def test_top_k_routing():
    """Test that top_k_routing selects top-k experts correctly."""
    print("Testing top-k routing selection...")

    n_experts = 8
    top_k = 2
    batch_size = 2
    seq_len = 4

    router = Router(n_embd=64, n_experts=n_experts, top_k=top_k)

    # Create gate logits with known values
    gate_logits = torch.randn(batch_size, seq_len, n_experts)

    routing_weights, routing_indices = router.top_k_routing(gate_logits)

    # Verify top-k selection manually
    probs = F.softmax(gate_logits, dim=-1)
    expected_weights, expected_indices = torch.topk(probs, top_k, dim=-1)
    expected_weights = expected_weights / (
        expected_weights.sum(dim=-1, keepdim=True) + 1e-9
    )

    assert torch.allclose(routing_weights, expected_weights, atol=1e-5), (
        "Routing weights don't match"
    )
    assert torch.equal(routing_indices, expected_indices), "Routing indices don't match"

    # Verify indices are in valid range
    assert (routing_indices >= 0).all() and (routing_indices < n_experts).all()

    # Verify weights sum to 1 (normalized)
    weight_sums = routing_weights.sum(dim=-1)
    assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5), (
        f"Weights don't sum to 1: {weight_sums}"
    )

    print("✓ Top-k routing test passed")


def test_routing_weights_normalized():
    """Test that routing weights are properly normalized."""
    print("Testing routing weight normalization...")

    router = Router(n_embd=128, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 128)

    routing_weights, _, _ = router(x)

    # Weights should sum to 1 for each token
    weight_sums = routing_weights.sum(dim=-1)
    assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5), (
        f"Routing weights don't sum to 1: {weight_sums}"
    )

    # All weights should be positive
    assert (routing_weights >= 0).all(), "Routing weights should be non-negative"

    print("✓ Weight normalization test passed")


def test_aux_loss_disabled():
    """Test that auxiliary loss is zero when disabled."""
    print("Testing auxiliary loss disabled...")

    router = Router(n_embd=128, n_experts=8, top_k=2, use_aux_loss=False)
    x = torch.randn(4, 16, 128)

    _, _, aux_loss = router(x)

    assert aux_loss.item() == 0.0, f"Expected aux_loss=0, got {aux_loss.item()}"

    print("✓ Aux loss disabled test passed")


def test_aux_loss_enabled():
    """Test that auxiliary loss is computed when enabled."""
    print("Testing auxiliary loss enabled...")

    router = Router(n_embd=128, n_experts=8, top_k=2, use_aux_loss=True)
    x = torch.randn(4, 16, 128)

    _, _, aux_loss = router(x)

    # Aux loss should be positive
    assert aux_loss.item() > 0, f"Expected aux_loss > 0, got {aux_loss.item()}"

    # Aux loss should be bounded (for uniform distribution, should be around 1/n_experts)
    # Maximum aux_loss when all tokens go to one expert: n_experts * 1 * 1 = n_experts
    # Minimum aux_loss when perfectly uniform: n_experts * (1/n_experts) * (1/n_experts) = 1/n_experts
    assert aux_loss.item() < router.n_experts, f"Aux loss too large: {aux_loss.item()}"

    print(f"✓ Aux loss enabled test passed (aux_loss={aux_loss.item():.4f})")


def test_load_balancing():
    """Test that load balancing encourages uniform expert utilization."""
    print("Testing load balancing...")

    n_experts = 8
    router = Router(n_embd=128, n_experts=n_experts, top_k=2, use_aux_loss=True)

    # With random initialization, expert usage should be roughly uniform
    # Run multiple batches and collect expert assignments
    num_batches = 10
    expert_counts = torch.zeros(n_experts)

    for _ in range(num_batches):
        x = torch.randn(4, 16, 128)
        routing_weights, routing_indices, _ = router(x)

        # Count expert assignments (using first expert for simplicity)
        for idx in routing_indices[:, :, 0].flatten():
            expert_counts[idx] += 1

    # Check that no expert is completely unused
    # With random data, we expect some variance but no expert should have 0 assignments
    assert expert_counts.min() > 0, f"Some experts unused: {expert_counts}"

    print(f"✓ Load balancing test passed (expert usage: {expert_counts})")


def test_gradient_flow():
    """Test that gradients flow through the router."""
    print("Testing gradient flow...")

    router = Router(n_embd=64, n_experts=4, top_k=2)
    x = torch.randn(2, 4, 64, requires_grad=True)

    routing_weights, routing_indices, _ = router(x)

    # Compute a loss that depends on routing weights
    loss = routing_weights.sum()
    loss.backward()

    # Check gradients exist
    assert x.grad is not None, "No gradient for input"
    assert router.gate.weight.grad is not None, "No gradient for gate weights"

    # Check gradients are not all zeros
    assert x.grad.abs().sum() > 0, "Gradient for input is all zeros"
    assert router.gate.weight.grad.abs().sum() > 0, (
        "Gradient for gate weights is all zeros"
    )

    print("✓ Gradient flow test passed")


def test_router_deterministic():
    """Test that router is deterministic (no temperature)."""
    print("Testing router determinism...")

    router = Router(n_embd=64, n_experts=4, top_k=2)
    router.eval()  # Set to eval mode

    x = torch.randn(2, 4, 64)

    # Run forward twice
    with torch.no_grad():
        weights1, indices1, _ = router(x)
        weights2, indices2, _ = router(x)

    # Should get identical results
    assert torch.equal(weights1, weights2), "Routing weights not deterministic"
    assert torch.equal(indices1, indices2), "Routing indices not deterministic"

    print("✓ Router determinism test passed")


def test_various_top_k():
    """Test various top_k values."""
    print("Testing various top_k values...")

    n_experts = 8

    for top_k in [1, 2, 4, 8]:
        router = Router(n_embd=64, n_experts=n_experts, top_k=top_k)
        x = torch.randn(2, 4, 64)

        routing_weights, routing_indices, _ = router(x)

        assert routing_weights.shape[-1] == top_k, f"Wrong shape for top_k={top_k}"
        assert routing_indices.shape[-1] == top_k, f"Wrong shape for top_k={top_k}"

        # Weights should sum to 1
        weight_sums = routing_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)

    print("✓ Various top_k test passed")


def test_parameter_validation():
    """Test that invalid parameters raise errors."""
    print("Testing parameter validation...")

    # Test invalid n_embd
    try:
        Router(n_embd=-1, n_experts=4, top_k=2)
        assert False, "Should raise ValueError for negative n_embd"
    except ValueError:
        pass

    # Test invalid n_experts
    try:
        Router(n_embd=64, n_experts=0, top_k=2)
        assert False, "Should raise ValueError for zero n_experts"
    except ValueError:
        pass

    # Test invalid top_k (too large)
    try:
        Router(n_embd=64, n_experts=4, top_k=5)
        assert False, "Should raise ValueError for top_k > n_experts"
    except ValueError:
        pass

    # Test invalid top_k (zero)
    try:
        Router(n_embd=64, n_experts=4, top_k=0)
        assert False, "Should raise ValueError for top_k=0"
    except ValueError:
        pass

    print("✓ Parameter validation test passed")


def test_llama_config_compatibility():
    """Test Router with LLaMA-style configuration."""
    print("Testing LLaMA config compatibility...")

    # Use LLaMA_0_1BConfig dimensions
    n_embd = 384
    n_experts = 8  # Common MoE configuration
    top_k = 2

    router = Router(n_embd=n_embd, n_experts=n_experts, top_k=top_k)

    # Simulate a batch of tokens
    batch_size = 4
    seq_len = 256  # LLaMA block_size
    x = torch.randn(batch_size, seq_len, n_embd)

    routing_weights, routing_indices, aux_loss = router(x)

    assert routing_weights.shape == (batch_size, seq_len, top_k)
    assert routing_indices.shape == (batch_size, seq_len, top_k)

    print(f"✓ LLaMA config compatibility test passed")


def run_tests():
    """Run all Router tests."""
    print("\n" + "=" * 60)
    print("Running Router Tests")
    print("=" * 60 + "\n")

    test_router_creation()
    test_router_forward_shape()
    test_top_k_routing()
    test_routing_weights_normalized()
    test_aux_loss_disabled()
    test_aux_loss_enabled()
    test_load_balancing()
    test_gradient_flow()
    test_router_deterministic()
    test_various_top_k()
    test_parameter_validation()
    test_llama_config_compatibility()

    print("\n" + "=" * 60)
    print("All Router tests passed! ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
