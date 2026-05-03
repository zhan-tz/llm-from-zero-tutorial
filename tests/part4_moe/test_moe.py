"""
Unit Tests for MoE (Mixture of Experts) Model
=============================================

Comprehensive tests for MoE model implementation including:
- Router: Tests top-k routing with load balancing
- Expert: Tests 2-layer MLP with SwiGLU activation
- MoEBlock: Tests router + experts integration
- MoE: Tests full model forward/generate
- MoEConfig: Tests configuration validation
- create_moe_0_1b: Tests factory function
- Parameter estimation: Tests parameter counting
- Routing visualization: Tests expert utilization tracking
"""

import torch
import torch.nn as nn

# Handle pytest import gracefully for direct execution
try:
    import pytest
except ImportError:
    pytest = None

from src.shared.router import Router
from src.shared.expert import Expert
from src.shared.moe import MoEBlock
from src.shared.moe_config import MoEConfig, MoE_0_1BConfig, estimate_moe_params
from src.shared.rmsnorm import RMSNorm
from src.part4_moe.moe import (
    MoE,
    MoEAttention,
    MoETransformerBlock,
    create_moe_0_1b,
)


# ============================================================================
# Test Fixtures (for direct execution without pytest)
# ============================================================================


def get_test_config():
    """Get test configuration with default values."""
    return {
        "device": torch.device("cpu"),
        "batch_size": 2,
        "seq_len": 16,
        "vocab_size": 32000,  # MoE uses LLaMA vocab size
        "n_embd": 384,
        "n_experts": 8,
        "top_k": 2,
    }


# ============================================================================
# TestRouter: Top-k Routing Tests
# ============================================================================


class TestRouter:
    """Test Router module for top-k expert selection."""

    def test_router_creation(self):
        """Test that Router can be created with valid parameters."""
        router = Router(n_embd=384, n_experts=8, top_k=2)

        assert router.n_embd == 384
        assert router.n_experts == 8
        assert router.top_k == 2
        assert router.use_aux_loss is False

        # Check gate projection exists
        assert hasattr(router, "gate")
        assert router.gate.in_features == 384
        assert router.gate.out_features == 8
        assert router.gate.bias is None  # No bias by default

    def test_router_forward_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that Router forward produces correct output shapes."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        n_embd = 384
        n_experts = 8
        top_k = 2

        router = Router(n_embd, n_experts, top_k).to(device)
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        routing_weights, routing_indices, aux_loss = router(x)

        # Check shapes
        assert routing_weights.shape == (batch_size, seq_len, top_k)
        assert routing_indices.shape == (batch_size, seq_len, top_k)
        assert aux_loss.item() == 0.0  # Default: aux_loss disabled

    def test_top_k_routing_selection(self):
        """Test that top-k routing selects correct experts."""
        import torch.nn.functional as F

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

        assert torch.allclose(routing_weights, expected_weights, atol=1e-5)
        assert torch.equal(routing_indices, expected_indices)

        # Verify indices are in valid range
        assert (routing_indices >= 0).all() and (routing_indices < n_experts).all()

    def test_routing_weights_normalized(self):
        """Test that routing weights sum to 1."""
        router = Router(n_embd=128, n_experts=4, top_k=2)
        x = torch.randn(2, 8, 128)

        routing_weights, _, _ = router(x)

        # Weights should sum to 1 for each token
        weight_sums = routing_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)

        # All weights should be positive
        assert (routing_weights >= 0).all()

    def test_aux_loss_disabled(self):
        """Test that auxiliary loss is zero when disabled."""
        router = Router(n_embd=128, n_experts=8, top_k=2, use_aux_loss=False)
        x = torch.randn(4, 16, 128)

        _, _, aux_loss = router(x)

        assert aux_loss.item() == 0.0

    def test_aux_loss_enabled(self):
        """Test that auxiliary loss is computed when enabled."""
        router = Router(n_embd=128, n_experts=8, top_k=2, use_aux_loss=True)
        x = torch.randn(4, 16, 128)

        _, _, aux_loss = router(x)

        # Aux loss should be positive
        assert aux_loss.item() > 0

        # Aux loss should be bounded
        assert aux_loss.item() < router.n_experts

    def test_router_load_balancing(self):
        """Test that load balancing encourages uniform expert utilization."""
        n_experts = 8
        router = Router(n_embd=128, n_experts=n_experts, top_k=2, use_aux_loss=True)

        # Run multiple batches and collect expert assignments
        num_batches = 10
        expert_counts = torch.zeros(n_experts)

        for _ in range(num_batches):
            x = torch.randn(4, 16, 128)
            _, routing_indices, _ = router(x)

            # Count expert assignments (using first expert)
            for idx in routing_indices[:, :, 0].flatten():
                expert_counts[idx] += 1

        # No expert should be completely unused
        assert expert_counts.min() > 0, f"Some experts unused: {expert_counts}"

    def test_router_gradient_flow(self):
        """Test that gradients flow through the router."""
        router = Router(n_embd=64, n_experts=4, top_k=2)
        x = torch.randn(2, 4, 64, requires_grad=True)

        routing_weights, routing_indices, _ = router(x)

        # Compute a loss that depends on routing weights
        loss = routing_weights.sum()
        loss.backward()

        # Check gradients exist
        assert x.grad is not None
        assert router.gate.weight.grad is not None
        assert x.grad.abs().sum() > 0
        assert router.gate.weight.grad.abs().sum() > 0

    def test_router_deterministic(self):
        """Test that router is deterministic in eval mode."""
        router = Router(n_embd=64, n_experts=4, top_k=2)
        router.eval()

        x = torch.randn(2, 4, 64)

        with torch.no_grad():
            weights1, indices1, _ = router(x)
            weights2, indices2, _ = router(x)

        assert torch.equal(weights1, weights2)
        assert torch.equal(indices1, indices2)

    def test_router_various_top_k(self):
        """Test Router with various top_k values."""
        n_embd = 64
        n_experts = 8

        for top_k in [1, 2, 4, 8]:
            router = Router(n_embd, n_experts, top_k=top_k)
            x = torch.randn(2, 4, n_embd)

            routing_weights, routing_indices, _ = router(x)

            assert routing_weights.shape[-1] == top_k
            assert routing_indices.shape[-1] == top_k

            # Weights should sum to 1
            weight_sums = routing_weights.sum(dim=-1)
            assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)

    def test_router_parameter_validation(self):
        """Test that invalid parameters raise errors."""
        # Invalid n_embd
        try:
            Router(n_embd=-1, n_experts=4, top_k=2)
            assert False, "Should raise ValueError"
        except ValueError:
            pass

        # Invalid n_experts
        try:
            Router(n_embd=64, n_experts=0, top_k=2)
            assert False, "Should raise ValueError"
        except ValueError:
            pass

        # Invalid top_k (too large)
        try:
            Router(n_embd=64, n_experts=4, top_k=5)
            assert False, "Should raise ValueError"
        except ValueError:
            pass

        # Invalid top_k (zero)
        try:
            Router(n_embd=64, n_experts=4, top_k=0)
            assert False, "Should raise ValueError"
        except ValueError:
            pass


# ============================================================================
# TestExpert: SwiGLU MLP Tests
# ============================================================================


class TestExpert:
    """Test Expert network with SwiGLU activation."""

    def test_expert_creation(self):
        """Test that Expert can be created with valid parameters."""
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

    def test_expert_forward_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that Expert forward produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        n_embd = 384
        n_inner = 1024

        expert = Expert(n_embd, n_inner).to(device)
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        output = expert(x)

        assert output.shape == x.shape

    def test_expert_swiglu_activation(self):
        """Test that SwiGLU activation works correctly."""
        import torch.nn.functional as F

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
        assert torch.allclose(gate_silu, gate_manual, atol=1e-6)

        # Verify elementwise multiplication
        hidden_manual = gate_silu * up
        output_manual = expert.w_down(hidden_manual)

        assert torch.allclose(output, output_manual, atol=1e-6)

    def test_expert_gradient_flow(self):
        """Test that gradients flow through expert network."""
        n_embd = 64
        n_inner = 128
        batch_size = 2
        seq_len = 8

        expert = Expert(n_embd, n_inner)
        x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

        output = expert(x)
        loss = output.sum()
        loss.backward()

        # Check input gradient
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
        assert not torch.isinf(x.grad).any()

        # Check parameter gradients
        for name, param in expert.named_parameters():
            assert param.grad is not None, f"{name} gradient is None"
            assert not torch.isnan(param.grad).any()

    def test_expert_output_shape_various(self):
        """Test output shape for various input shapes."""
        n_embd = 64
        n_inner = 128

        expert = Expert(n_embd, n_inner)

        # Test various input shapes
        test_shapes = [
            (n_embd,),  # 1D
            (1, n_embd),  # 2D
            (2, 8, n_embd),  # 3D (batch, seq, dim)
        ]

        for shape in test_shapes:
            x = torch.randn(*shape)
            output = expert(x)
            assert output.shape == shape

    def test_expert_dropout(self):
        """Test that dropout is applied correctly."""
        n_embd = 64
        n_inner = 128

        # Expert with dropout
        expert = Expert(n_embd, n_inner, dropout=0.5)
        expert.train()

        x = torch.randn(10, 10, n_embd)

        # Multiple forward passes should give different results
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

        assert differs, "Dropout should cause outputs to differ"

        # In eval mode, dropout should be disabled
        expert.eval()
        out1 = expert(x)
        out2 = expert(x)
        assert torch.allclose(out1, out2)

    def test_expert_no_bias(self):
        """Test that Expert has no bias by default."""
        expert = Expert(n_embd=64, n_inner=128, bias=False)

        assert expert.w_gate.bias is None
        assert expert.w_up.bias is None
        assert expert.w_down.bias is None

        # Test with bias=True
        expert_with_bias = Expert(n_embd=64, n_inner=128, bias=True)
        assert expert_with_bias.w_gate.bias is not None
        assert expert_with_bias.w_up.bias is not None
        assert expert_with_bias.w_down.bias is not None

    def test_expert_parameter_validation(self):
        """Test that invalid parameters raise errors."""
        # Invalid n_embd
        try:
            Expert(n_embd=-1, n_inner=128)
            assert False, "Should raise ValueError"
        except ValueError:
            pass

        # Invalid n_inner
        try:
            Expert(n_embd=64, n_inner=0)
            assert False, "Should raise ValueError"
        except ValueError:
            pass

        # Invalid dropout
        try:
            Expert(n_embd=64, n_inner=128, dropout=1.5)
            assert False, "Should raise ValueError"
        except ValueError:
            pass


# ============================================================================
# TestMoEBlock: Router + Experts Integration Tests
# ============================================================================


class TestMoEBlock:
    """Test MoEBlock combining Router and Experts."""

    def test_moe_block_creation(self):
        """Test that MoEBlock can be created with valid parameters."""
        moe = MoEBlock(n_embd=384, n_experts=8, top_k=2)

        assert moe.n_embd == 384
        assert moe.n_experts == 8
        assert moe.top_k == 2
        assert moe.hidden_dim == 384 * 4  # Default: n_embd * 4
        assert moe.use_aux_loss is False

        # Check components exist
        assert hasattr(moe, "router")
        assert hasattr(moe, "experts")
        assert len(moe.experts) == 8

        # Check each expert is an Expert instance
        for expert in moe.experts:
            assert isinstance(expert, Expert)

    def test_moe_block_forward_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that MoEBlock forward produces correct output shapes."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        n_embd = 384
        n_experts = 8
        top_k = 2

        moe = MoEBlock(n_embd, n_experts, top_k).to(device)
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        output, aux_loss = moe(x)

        # Check shapes
        assert output.shape == (batch_size, seq_len, n_embd)
        assert aux_loss.item() == 0.0  # Default: aux_loss disabled

    def test_moe_block_expert_selection(self):
        """Test that MoE uses Router for expert selection."""
        n_embd = 64
        n_experts = 4
        top_k = 2
        batch_size = 2
        seq_len = 8

        moe = MoEBlock(n_embd, n_experts, top_k)
        x = torch.randn(batch_size, seq_len, n_embd)

        with torch.no_grad():
            routing_weights, routing_indices, _ = moe.router(x)

        # Verify routing shapes
        assert routing_weights.shape == (batch_size, seq_len, top_k)
        assert routing_indices.shape == (batch_size, seq_len, top_k)

        # Verify indices are valid
        assert (routing_indices >= 0).all() and (routing_indices < n_experts).all()

        # Verify weights sum to 1
        weight_sums = routing_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)

    def test_moe_block_expert_processing(self):
        """Test that experts process routed tokens correctly."""
        n_embd = 32
        n_experts = 4
        top_k = 2
        batch_size = 2
        seq_len = 4

        moe = MoEBlock(n_embd, n_experts, top_k, hidden_dim=64)
        x = torch.randn(batch_size, seq_len, n_embd)

        with torch.no_grad():
            routing_weights, routing_indices, _ = moe.router(x)

        # Run MoE forward
        output, _ = moe(x)

        # Verify output is not all zeros
        assert output.abs().sum() > 0

        # Manually compute expected output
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

        assert torch.allclose(output, expected_output, atol=1e-5)

    def test_moe_block_output_aggregation(self):
        """Test that output aggregation uses routing weights correctly."""
        n_embd = 32
        n_experts = 4
        top_k = 2

        moe = MoEBlock(n_embd, n_experts, top_k, hidden_dim=64)
        x = torch.randn(1, 1, n_embd)

        output, _ = moe(x)

        with torch.no_grad():
            routing_weights, routing_indices, _ = moe.router(x)

        # Manually compute weighted sum
        expected = torch.zeros(1, 1, n_embd)
        for k in range(top_k):
            expert_idx = routing_indices[0, 0, k].item()
            weight = routing_weights[0, 0, k]
            expert_out = moe.experts[expert_idx](x)
            expected += weight * expert_out

        assert torch.allclose(output, expected, atol=1e-5)

    def test_moe_block_aux_loss_disabled(self):
        """Test that auxiliary loss is zero when disabled."""
        moe = MoEBlock(n_embd=128, n_experts=8, top_k=2, use_aux_loss=False)
        x = torch.randn(4, 16, 128)

        _, aux_loss = moe(x)

        assert aux_loss.item() == 0.0

    def test_moe_block_aux_loss_enabled(self):
        """Test that auxiliary loss is computed when enabled."""
        moe = MoEBlock(n_embd=128, n_experts=8, top_k=2, use_aux_loss=True)
        x = torch.randn(4, 16, 128)

        _, aux_loss = moe(x)

        # Aux loss should be positive
        assert aux_loss.item() > 0

        # Aux loss should be bounded
        assert aux_loss.item() < moe.n_experts

    def test_moe_block_gradient_flow(self):
        """Test that gradients flow through MoE block."""
        n_embd = 64
        n_experts = 4
        top_k = 2

        moe = MoEBlock(n_embd, n_experts, top_k)
        x = torch.randn(2, 4, n_embd, requires_grad=True)

        output, aux_loss = moe(x)
        loss = output.sum() + aux_loss
        loss.backward()

        # Check input gradient
        assert x.grad is not None
        assert x.grad.abs().sum() > 0

        # Check router gradient
        assert moe.router.gate.weight.grad is not None
        assert moe.router.gate.weight.grad.abs().sum() > 0

        # Check at least some expert gradients exist
        has_expert_grad = False
        for expert in moe.experts:
            if expert.w_gate.weight.grad is not None:
                has_expert_grad = True
                break
        assert has_expert_grad

    def test_moe_block_custom_hidden_dim(self):
        """Test MoEBlock with custom hidden dimension."""
        n_embd = 64
        hidden_dim = 256

        moe = MoEBlock(n_embd, n_experts=4, top_k=2, hidden_dim=hidden_dim)

        # Check expert hidden dimensions
        for expert in moe.experts:
            assert expert.n_inner == hidden_dim

        # Test forward pass
        x = torch.randn(2, 4, n_embd)
        output, _ = moe(x)

        assert output.shape == x.shape

    def test_moe_block_various_top_k(self):
        """Test MoEBlock with various top_k values."""
        n_embd = 64
        n_experts = 8

        for top_k in [1, 2, 4, 8]:
            moe = MoEBlock(n_embd, n_experts, top_k=top_k)
            x = torch.randn(2, 4, n_embd)

            output, _ = moe(x)

            assert output.shape == (2, 4, n_embd)

            # Verify router matches
            routing_weights, routing_indices, _ = moe.router(x)
            assert routing_weights.shape[-1] == top_k
            assert routing_indices.shape[-1] == top_k

    def test_moe_block_parameter_validation(self):
        """Test that invalid parameters raise errors."""
        # Invalid n_embd
        try:
            MoEBlock(n_embd=-1, n_experts=4, top_k=2)
            assert False, "Should raise ValueError"
        except ValueError:
            pass

        # Invalid n_experts
        try:
            MoEBlock(n_embd=64, n_experts=0, top_k=2)
            assert False, "Should raise ValueError"
        except ValueError:
            pass

        # Invalid top_k (too large)
        try:
            MoEBlock(n_embd=64, n_experts=4, top_k=5)
            assert False, "Should raise ValueError"
        except ValueError:
            pass

    def test_moe_block_deterministic(self):
        """Test that MoEBlock is deterministic in eval mode."""
        moe = MoEBlock(n_embd=64, n_experts=4, top_k=2)
        moe.eval()

        x = torch.randn(2, 4, 64)

        with torch.no_grad():
            output1, _ = moe(x)
            output2, _ = moe(x)

        assert torch.allclose(output1, output2, atol=1e-6)

    def test_moe_block_sparse_activation(self):
        """Test that only top-k experts are activated per token."""
        n_embd = 32
        n_experts = 8
        top_k = 2

        moe = MoEBlock(n_embd, n_experts, top_k, hidden_dim=64)
        x = torch.randn(1, 1, n_embd)

        with torch.no_grad():
            _, routing_indices, _ = moe.router(x)

        # Count unique experts used
        unique_experts = set(routing_indices.flatten().tolist())

        # Should use at most top_k experts
        assert len(unique_experts) <= top_k


# ============================================================================
# TestMoE: Full Model Tests
# ============================================================================


class TestMoE:
    """Test full MoE model."""

    def test_create_model(self):
        """Test that model can be created."""
        model = create_moe_0_1b()
        assert model is not None
        assert isinstance(model, MoE)

    def test_model_config(self, device=None):
        """Test that model has correct configuration."""
        config = get_test_config()
        device = device or config["device"]

        model = create_moe_0_1b()
        config = model.config

        # MoE_0_1BConfig values
        assert config.vocab_size == 32000
        assert config.block_size == 256
        assert config.n_layer == 6
        assert config.n_head == 6
        assert config.n_embd == 384
        assert config.dropout == 0.0
        assert config.bias is False
        assert config.norm_eps == 1e-6
        assert config.n_kv_head == 2  # GQA

        # MoE-specific values
        assert config.n_experts == 8
        assert config.top_k == 2
        assert config.expert_hidden_dim == 768

    def test_forward_pass_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that forward pass produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_moe_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss, aux_loss = model(idx)

        # Output shape should be (batch, seq_len, vocab_size)
        assert logits.shape == (batch_size, seq_len, config.vocab_size)

        # Loss should be None when no targets provided
        assert loss is None

        # Aux loss should be non-negative
        assert aux_loss.item() >= 0

    def test_forward_pass_with_loss(self, device=None, batch_size=None, seq_len=None):
        """Test forward pass with loss calculation."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_moe_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss, aux_loss = model(idx, targets=targets)

        assert loss is not None
        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0  # Loss should be positive

    def test_generation_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that text generation produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_moe_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        max_new_tokens = 10

        generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=1.0)

        # Output shape should be (batch, seq_len + max_new_tokens)
        expected_shape = (batch_size, seq_len + max_new_tokens)
        assert generated.shape == expected_shape

    def test_generation_different_temperatures(self, device=None, batch_size=None):
        """Test generation with different temperature values."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]

        model = create_moe_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, 8)).to(device)

        # Generate with low temperature (more deterministic)
        gen_low_temp = model.generate(idx, max_new_tokens=5, temperature=0.1)

        # Generate with high temperature (more random)
        gen_high_temp = model.generate(idx, max_new_tokens=5, temperature=2.0)

        assert gen_low_temp.shape == gen_high_temp.shape

    def test_generation_with_top_k(self, device=None, batch_size=None):
        """Test generation with top-k sampling."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]

        model = create_moe_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, 8)).to(device)

        # Generate with top-k
        gen_top_k = model.generate(idx, max_new_tokens=5, temperature=1.0, top_k=10)

        # Generate without top-k
        gen_no_top_k = model.generate(
            idx, max_new_tokens=5, temperature=1.0, top_k=None
        )

        assert gen_top_k.shape == gen_no_top_k.shape

    def test_weight_tying(self, device=None):
        """Test that LM head shares weights with token embedding."""
        config = get_test_config()
        device = device or config["device"]

        model = create_moe_0_1b().to(device)

        # lm_head.weight should be the same as wte.weight
        assert torch.equal(model.lm_head.weight, model.wte.weight)

    def test_max_sequence_length(self, device=None):
        """Test that model respects max sequence length."""
        config = get_test_config()
        device = device or config["device"]

        model = create_moe_0_1b().to(device)
        config = model.config

        # Create sequence longer than block_size
        seq_len = config.block_size + 10
        idx = torch.randint(0, config.vocab_size, (1, seq_len)).to(device)

        # Should raise assertion error
        try:
            model(idx)
            assert False, "Expected AssertionError for sequence too long"
        except AssertionError:
            pass

    def test_no_position_embeddings(self):
        """Test that MoE model doesn't have position embeddings (uses RoPE)."""
        model = create_moe_0_1b()

        # Should not have position embeddings
        assert not hasattr(model, "wpe")

        # Attention should have RoPE
        assert hasattr(model.blocks[0].attn, "rotary_emb")

    def test_rmsnorm_used(self):
        """Test that RMSNorm is used instead of LayerNorm."""
        model = create_moe_0_1b()

        # Final norm should be RMSNorm
        assert isinstance(model.ln_f, RMSNorm)

        # Block norms should be RMSNorm
        for block in model.blocks:
            assert isinstance(block.ln_1, RMSNorm)
            assert isinstance(block.ln_2, RMSNorm)

    def test_moe_block_in_transformer(self):
        """Test that MoE blocks are used in transformer blocks."""
        model = create_moe_0_1b()

        for i, block in enumerate(model.blocks):
            assert hasattr(block, "moe"), f"Block {i} should have MoE layer"
            assert isinstance(block.moe, MoEBlock)

    def test_aux_loss_modes(self):
        """Test MoE with aux_loss enabled and disabled."""
        # Test with aux_loss enabled (default)
        config_with_aux = MoE_0_1BConfig(use_aux_loss=True)
        model_with_aux = MoE(config_with_aux)

        idx = torch.randint(0, config_with_aux.vocab_size, (2, 8))
        _, _, aux_loss_enabled = model_with_aux(idx)

        # Test with aux_loss disabled
        config_no_aux = MoE_0_1BConfig(use_aux_loss=False)
        model_no_aux = MoE(config_no_aux)

        _, _, aux_loss_disabled = model_no_aux(idx)

        # aux_loss should be 0 when disabled
        assert aux_loss_disabled.item() == 0.0

    def test_expert_routing_visualization(self):
        """Test that we can visualize which experts get most traffic."""
        model = create_moe_0_1b()
        model.eval()

        batch_size = 2
        seq_len = 16
        idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))

        # Track expert usage across all layers
        expert_usage = torch.zeros(model.config.n_experts)

        with torch.no_grad():
            tok_emb = model.wte(idx)
            x = model.drop(tok_emb)

            for block in model.blocks:
                # Pass through attention
                x = x + block.attn(block.ln_1(x))

                # Get routing from MoE
                moe_input = block.ln_2(x)
                _, routing_indices, _ = block.moe.router(moe_input)

                # Count expert usage
                for idx_val in routing_indices.flatten():
                    expert_usage[idx_val] += 1

                # Pass through MoE
                moe_out, _ = block.moe(moe_input)
                x = x + moe_out

        # All experts should receive some traffic
        assert expert_usage.min() > 0, f"Some experts unused: {expert_usage}"


# ============================================================================
# TestMoEConfig: Configuration Tests
# ============================================================================


class TestMoEConfig:
    """Test MoE configuration."""

    def test_moe_config_creation(self):
        """Test that MoEConfig can be created with valid parameters."""
        config = MoEConfig(
            vocab_size=32000,
            block_size=256,
            n_layer=6,
            n_head=6,
            n_embd=384,
            dropout=0.0,
            bias=False,
            norm_eps=1e-6,
            n_kv_head=2,
            n_experts=8,
            top_k=2,
            expert_hidden_dim=768,
            use_aux_loss=True,
        )

        assert config.vocab_size == 32000
        assert config.block_size == 256
        assert config.n_layer == 6
        assert config.n_head == 6
        assert config.n_embd == 384
        assert config.n_experts == 8
        assert config.top_k == 2
        assert config.expert_hidden_dim == 768
        assert config.use_aux_loss is True

    def test_moe_config_defaults(self):
        """Test that MoEConfig has correct default values."""
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,
            dropout=0.1,
        )

        # Check MoE defaults
        assert config.n_experts == 8
        assert config.top_k == 2
        assert config.expert_hidden_dim == 512  # 2 * 256
        assert config.use_aux_loss is True

    def test_moe_config_validation(self):
        """Test that MoEConfig validates parameters correctly."""
        # Test negative n_experts
        try:
            MoEConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=4,
                n_head=4,
                n_embd=256,
                dropout=0.0,
                n_experts=-1,
            )
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "n_experts" in str(e)

        # Test negative top_k
        try:
            MoEConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=4,
                n_head=4,
                n_embd=256,
                dropout=0.0,
                top_k=-1,
            )
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "top_k" in str(e)

        # Test top_k > n_experts
        try:
            MoEConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=4,
                n_head=4,
                n_embd=256,
                dropout=0.0,
                n_experts=4,
                top_k=8,
            )
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "top_k" in str(e) and "n_experts" in str(e)

    def test_moe_config_properties(self):
        """Test MoEConfig computed properties."""
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=8,
            n_embd=512,
            dropout=0.0,
            n_kv_head=2,
            n_experts=16,
            top_k=4,
            expert_hidden_dim=1024,
        )

        # Test inherited LLaMA properties
        assert config.head_dim == 64
        assert config.n_rep == 4
        assert config.kv_cache_ratio == 0.25

        # Test MoE-specific properties
        assert config.expert_hidden_mult == 2
        assert config.routing_capacity == 0.25

    def test_moe_0_1b_config(self):
        """Test MoE_0_1BConfig default configuration."""
        config = MoE_0_1BConfig()

        # Check all expected values
        assert config.vocab_size == 32000
        assert config.block_size == 256
        assert config.n_layer == 6
        assert config.n_head == 6
        assert config.n_embd == 384
        assert config.dropout == 0.0
        assert config.bias is False
        assert config.norm_eps == 1e-6
        assert config.n_kv_head == 2

        # Check MoE values
        assert config.n_experts == 8
        assert config.top_k == 2
        assert config.expert_hidden_dim == 768
        assert config.use_aux_loss is True

        # Check properties
        assert config.head_dim == 64
        assert config.n_rep == 3
        assert config.expert_hidden_mult == 2
        assert config.routing_capacity == 0.25


# ============================================================================
# TestParameterEstimation: Parameter Counting Tests
# ============================================================================


class TestParameterEstimation:
    """Test parameter estimation for MoE models."""

    def test_estimate_moe_params(self):
        """Test parameter estimation for MoE models."""
        config = MoE_0_1BConfig()
        params = estimate_moe_params(config)

        # MoE has more params than dense model due to expert parameters
        assert params > 50_000_000, f"Expected >50M params, got {params:,}"

    def test_parameter_count_matches_estimate(self):
        """Test that actual parameter count matches estimate."""
        model = create_moe_0_1b()
        config = model.config

        total_params = sum(p.numel() for p in model.parameters())
        est_params = estimate_moe_params(config)

        # Should be in the same ballpark (within 10%)
        ratio = total_params / est_params
        assert 0.9 < ratio < 1.1, (
            f"Param count mismatch: actual={total_params:,}, estimated={est_params:,}"
        )

    def test_parameter_count_breakdown(self):
        """Test parameter count breakdown by component."""
        model = create_moe_0_1b()

        # Count parameters by component
        embedding_params = sum(p.numel() for p in model.wte.parameters())

        attention_params = 0
        moe_params = 0
        norm_params = 0
        for block in model.blocks:
            attention_params += sum(p.numel() for p in block.attn.parameters())
            moe_params += sum(p.numel() for p in block.moe.parameters())
            norm_params += sum(p.numel() for p in block.ln_1.parameters())
            norm_params += sum(p.numel() for p in block.ln_2.parameters())

        final_norm_params = sum(p.numel() for p in model.ln_f.parameters())
        norm_params += final_norm_params

        actual_total = sum(p.numel() for p in model.parameters())

        # Verify breakdown adds up correctly
        # Due to weight tying (lm_head shares weights with wte),
        # actual_total = embedding_params + attention_params + moe_params + norm_params
        computed_total = embedding_params + attention_params + moe_params + norm_params

        # The totals should match (within floating point tolerance for the count)
        assert actual_total == computed_total, (
            f"Parameter breakdown mismatch: actual={actual_total:,}, computed={computed_total:,}"
        )

        # MoE should have most parameters (experts)
        assert moe_params > attention_params, (
            f"MoE params ({moe_params:,}) should exceed attention params ({attention_params:,})"
        )

        # Print breakdown for verification
        print(f"\n  Parameter breakdown:")
        print(f"    Embeddings: {embedding_params:,}")
        print(f"    Attention:  {attention_params:,}")
        print(f"    MoE:        {moe_params:,}")
        print(f"    Norms:      {norm_params:,}")
        print(f"    Total:      {actual_total:,}")


# ============================================================================
# TestRoutingVisualization: Expert Utilization Tests
# ============================================================================


class TestRoutingVisualization:
    """Test routing visualization and expert utilization tracking."""

    def test_expert_utilization_tracking(self):
        """Test tracking which experts get most traffic."""
        model = create_moe_0_1b()
        model.eval()

        batch_size = 4
        seq_len = 32
        idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))

        # Track expert usage per layer
        layer_expert_usage = []

        with torch.no_grad():
            tok_emb = model.wte(idx)
            x = model.drop(tok_emb)

            for block in model.blocks:
                # Pass through attention
                x = x + block.attn(block.ln_1(x))

                # Get routing from MoE
                moe_input = block.ln_2(x)
                _, routing_indices, _ = block.moe.router(moe_input)

                # Count expert usage for this layer
                expert_counts = torch.zeros(model.config.n_experts)
                for idx_val in routing_indices.flatten():
                    expert_counts[idx_val] += 1

                layer_expert_usage.append(expert_counts)

                # Pass through MoE
                moe_out, _ = block.moe(moe_input)
                x = x + moe_out

        # Check that we have usage for all layers
        assert len(layer_expert_usage) == model.config.n_layer

        # Check that all layers use some experts
        for i, usage in enumerate(layer_expert_usage):
            assert usage.sum() > 0, f"Layer {i} has no expert usage"

    def test_routing_diversity(self):
        """Test that routing is diverse across tokens."""
        router = Router(n_embd=384, n_experts=8, top_k=2)
        x = torch.randn(10, 100, 384)  # 10 batches of 100 tokens

        with torch.no_grad():
            _, routing_indices, _ = router(x)

        # Count unique expert combinations
        # For each position, get the sorted expert indices
        unique_combos = set()
        for b in range(10):
            for s in range(100):
                combo = tuple(sorted(routing_indices[b, s].tolist()))
                unique_combos.add(combo)

        # Should have multiple different combinations
        assert len(unique_combos) > 1, "All tokens routed to same experts"

    def test_routing_balance_with_aux_loss(self):
        """Test that aux_loss encourages balanced routing."""
        # Create config with aux_loss enabled
        config = MoE_0_1BConfig(use_aux_loss=True)
        model = MoE(config)

        batch_size = 4
        seq_len = 32
        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        # Forward pass
        _, loss, aux_loss = model(idx, targets)

        # Total loss includes aux_loss
        total_loss = loss + 0.01 * aux_loss

        # Backward pass
        total_loss.backward()

        # Router should have gradients (learning to balance)
        for block in model.blocks:
            assert block.moe.router.gate.weight.grad is not None


# ============================================================================
# TestDifferentConfigurations: Various MoE Setups
# ============================================================================


class TestDifferentConfigurations:
    """Test MoE with different configurations."""

    def test_small_moe_top1(self):
        """Test small MoE with top-1 routing (Switch Transformer style)."""
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=2,
            n_head=4,
            n_embd=128,
            dropout=0.0,
            n_experts=4,
            top_k=1,
        )

        model = MoE(config)

        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits, loss, aux_loss = model(idx)

        assert logits.shape == (2, 16, config.vocab_size)
        assert config.routing_capacity == 0.25

    def test_medium_moe_top4(self):
        """Test medium MoE with top-4 routing."""
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=2,
            n_head=4,
            n_embd=128,
            dropout=0.0,
            n_experts=8,
            top_k=4,
        )

        model = MoE(config)

        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits, loss, aux_loss = model(idx)

        assert logits.shape == (2, 16, config.vocab_size)
        assert config.routing_capacity == 0.5

    def test_dense_moe_all_experts(self):
        """Test dense MoE where all experts are used (top_k = n_experts)."""
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=2,
            n_head=4,
            n_embd=128,
            dropout=0.0,
            n_experts=4,
            top_k=4,  # All experts
        )

        model = MoE(config)

        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits, loss, aux_loss = model(idx)

        assert logits.shape == (2, 16, config.vocab_size)
        assert config.routing_capacity == 1.0

    def test_various_n_experts(self):
        """Test MoE with various number of experts."""
        for n_experts in [4, 8, 16]:
            config = MoEConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=2,
                n_head=4,
                n_embd=128,
                dropout=0.0,
                n_experts=n_experts,
                top_k=2,
            )

            model = MoE(config)

            idx = torch.randint(0, config.vocab_size, (2, 16))
            logits, _, _ = model(idx)

            assert logits.shape == (2, 16, config.vocab_size)

    def test_various_top_k(self):
        """Test MoE with various top_k values."""
        for top_k in [1, 2, 4, 8]:
            config = MoEConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=2,
                n_head=4,
                n_embd=128,
                dropout=0.0,
                n_experts=8,
                top_k=top_k,
            )

            model = MoE(config)

            idx = torch.randint(0, config.vocab_size, (2, 16))
            logits, _, _ = model(idx)

            assert logits.shape == (2, 16, config.vocab_size)


# ============================================================================
# TestMoETraining: Training Functionality Tests
# ============================================================================


class TestMoETraining:
    """Test MoE training functionality."""

    def test_training_step(self, device=None, batch_size=None, seq_len=None):
        """Test that a single training step works."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_moe_0_1b().to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )
        targets = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )

        # Forward pass
        logits, loss, aux_loss = model(idx, targets=targets)

        # Backward pass
        optimizer.zero_grad()
        total_loss = loss + 0.01 * aux_loss
        total_loss.backward()
        optimizer.step()

        # Check that loss was computed
        assert loss.item() > 0

    def test_gradient_clipping(self, device=None, batch_size=None, seq_len=None):
        """Test that gradient clipping works."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_moe_0_1b().to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )
        targets = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )

        logits, loss, aux_loss = model(idx, targets=targets)

        # Check gradients before clipping
        total_loss = loss + 0.01 * aux_loss
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        assert grad_norm is not None

        optimizer.step()

    def test_full_forward_backward_cycle(
        self, device=None, batch_size=None, seq_len=None
    ):
        """Test complete forward-backward-optimizer cycle."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_moe_0_1b().to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        # Multiple steps
        for _ in range(3):
            idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
                device
            )
            targets = torch.randint(
                0, model.config.vocab_size, (batch_size, seq_len)
            ).to(device)

            logits, loss, aux_loss = model(idx, targets=targets)

            optimizer.zero_grad()
            total_loss = loss + 0.01 * aux_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Model should still work after multiple steps
        assert model is not None

    def test_model_inference_mode(self, device=None, batch_size=None, seq_len=None):
        """Test that model can switch between train and eval mode."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_moe_0_1b().to(device)

        idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )

        # In train mode
        model.train()
        logits_train, _, _ = model(idx)
        assert logits_train is not None

        # In eval mode
        model.eval()
        with torch.no_grad():
            logits_eval, _, _ = model(idx)
            assert logits_eval is not None

        # Shapes should be the same
        assert logits_train.shape == logits_eval.shape


# ============================================================================
# Main function for running tests directly
# ============================================================================


def main():
    """Run all MoE tests."""
    print("Running MoE Model Tests")
    print("=" * 60)

    config = get_test_config()
    device = config["device"]
    batch_size = config["batch_size"]
    seq_len = config["seq_len"]

    # Test Router
    print("\n[1/10] Testing Router...")
    test_router = TestRouter()
    test_router.test_router_creation()
    test_router.test_router_forward_shape(device, batch_size, seq_len)
    test_router.test_top_k_routing_selection()
    test_router.test_routing_weights_normalized()
    test_router.test_router_various_top_k()
    print("  ✓ Router tests passed")

    # Test Expert
    print("\n[2/10] Testing Expert...")
    test_expert = TestExpert()
    test_expert.test_expert_creation()
    test_expert.test_expert_forward_shape(device, batch_size, seq_len)
    test_expert.test_expert_swiglu_activation()
    test_expert.test_expert_gradient_flow()
    print("  ✓ Expert tests passed")

    # Test MoEBlock
    print("\n[3/10] Testing MoEBlock...")
    test_moe_block = TestMoEBlock()
    test_moe_block.test_moe_block_creation()
    test_moe_block.test_moe_block_forward_shape(device, batch_size, seq_len)
    test_moe_block.test_moe_block_expert_selection()
    test_moe_block.test_moe_block_various_top_k()
    print("  ✓ MoEBlock tests passed")

    # Test MoE Model
    print("\n[4/10] Testing MoE Model...")
    test_moe = TestMoE()
    test_moe.test_create_model()
    test_moe.test_model_config(device)
    test_moe.test_forward_pass_shape(device, batch_size, seq_len)
    test_moe.test_forward_pass_with_loss(device, batch_size, seq_len)
    test_moe.test_generation_shape(device, batch_size, seq_len)
    test_moe.test_weight_tying(device)
    print("  ✓ MoE model tests passed")

    # Test MoEConfig
    print("\n[5/10] Testing MoEConfig...")
    test_config = TestMoEConfig()
    test_config.test_moe_config_creation()
    test_config.test_moe_config_defaults()
    test_config.test_moe_config_validation()
    test_config.test_moe_0_1b_config()
    print("  ✓ MoEConfig tests passed")

    # Test Parameter Estimation
    print("\n[6/10] Testing Parameter Estimation...")
    test_params = TestParameterEstimation()
    test_params.test_estimate_moe_params()
    test_params.test_parameter_count_matches_estimate()
    print("  ✓ Parameter estimation tests passed")

    # Test Routing Visualization
    print("\n[7/10] Testing Routing Visualization...")
    test_routing = TestRoutingVisualization()
    test_routing.test_expert_utilization_tracking()
    test_routing.test_routing_diversity()
    print("  ✓ Routing visualization tests passed")

    # Test Different Configurations
    print("\n[8/10] Testing Different Configurations...")
    test_configs = TestDifferentConfigurations()
    test_configs.test_small_moe_top1()
    test_configs.test_medium_moe_top4()
    test_configs.test_dense_moe_all_experts()
    test_configs.test_various_n_experts()
    test_configs.test_various_top_k()
    print("  ✓ Different configuration tests passed")

    # Test Training
    print("\n[9/10] Testing Training...")
    test_training = TestMoETraining()
    test_training.test_training_step(device, batch_size, seq_len)
    test_training.test_full_forward_backward_cycle(device, batch_size, seq_len)
    print("  ✓ Training tests passed")

    # Test Factory Function
    print("\n[10/10] Testing Factory Function...")
    model = create_moe_0_1b()
    assert model is not None
    assert isinstance(model, MoE)
    assert model.config.n_experts == 8
    assert model.config.top_k == 2
    print("  ✓ Factory function tests passed")

    print("\n" + "=" * 60)
    print("All MoE tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
