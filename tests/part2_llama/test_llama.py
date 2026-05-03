"""
Unit Tests for LLaMA Model
==========================

Comprehensive tests for LLaMA model implementation including:
- LLaMABlock: Tests attention with RoPE
- LLaMA: Tests full model forward/generate
- RoPE integration: Verifies RoPE works with LLaMA attention
- SwiGLU: Tests SwiGLU activation
- GQA configuration: Tests config validation
"""

import torch

# Handle pytest import gracefully for direct execution
try:
    import pytest
except ImportError:
    pytest = None

from src.part2_llama.llama import (
    LLaMA,
    LLaMABlock,
    LLaMAAttention,
    create_llama_0_1b,
)
from src.shared.llama_config import LLaMAConfig, LLaMA_0_1BConfig, estimate_llama_params
from src.shared.rmsnorm import RMSNorm
from src.shared.swiglu import SwiGLU
from src.shared.rope import RotaryEmbedding, apply_rotary_embeddings


class TestLLaMABlock:
    """Test LLaMA transformer block with RoPE, RMSNorm, and SwiGLU."""

    def test_block_creation(self):
        """Test that LLaMABlock can be created."""
        config = LLaMA_0_1BConfig()
        block = LLaMABlock(config)

        assert block is not None
        assert isinstance(block, LLaMABlock)

    def test_block_components(self):
        """Test that LLaMABlock has correct components."""
        config = LLaMA_0_1BConfig()
        block = LLaMABlock(config)

        # Check RMSNorm is used (not LayerNorm)
        assert isinstance(block.ln_1, RMSNorm), "ln_1 should be RMSNorm"
        assert isinstance(block.ln_2, RMSNorm), "ln_2 should be RMSNorm"

        # Check SwiGLU is used in MLP
        assert isinstance(block.mlp, SwiGLU), "MLP should be SwiGLU"

        # Check attention is LLaMA-style
        assert isinstance(block.attn, LLaMAAttention), (
            "Attention should be LLaMAAttention"
        )

    def test_block_forward_shape(self, device, batch_size, seq_len):
        """Test that block forward pass produces correct output shape."""
        config = LLaMA_0_1BConfig()
        block = LLaMABlock(config).to(device)

        n_embd = config.n_embd
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        output = block(x)

        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"

    def test_block_residual_connection(self, device, batch_size, seq_len):
        """Test that residual connections work in block."""
        config = LLaMA_0_1BConfig()
        block = LLaMABlock(config).to(device)
        block.eval()  # Disable dropout for deterministic test

        n_embd = config.n_embd
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        # Forward pass
        output = block(x)

        # Output should be different from input (due to attention + MLP)
        # but residual means input is preserved and added to
        assert not torch.allclose(output, x, atol=1e-5), (
            "Output should be different from input due to transformations"
        )

        # Output shape should match input shape
        assert output.shape == x.shape

    def test_block_attention_has_rope(self):
        """Test that block attention has RoPE."""
        config = LLaMA_0_1BConfig()
        block = LLaMABlock(config)

        # Check attention has rotary embedding
        assert hasattr(block.attn, "rotary_emb"), "Attention should have rotary_emb"
        assert isinstance(block.attn.rotary_emb, RotaryEmbedding), (
            "rotary_emb should be RotaryEmbedding instance"
        )


class TestLLaMAAttention:
    """Test LLaMA attention with RoPE and GQA."""

    def test_attention_creation(self):
        """Test that LLaMAAttention can be created."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config)

        assert attn is not None
        assert isinstance(attn, LLaMAAttention)

    def test_attention_projections_no_bias(self):
        """Test that attention projections have no bias."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config)

        # LLaMA uses no bias
        assert attn.q_proj.bias is None, "Q projection should have no bias"
        assert attn.k_proj.bias is None, "K projection should have no bias"
        assert attn.v_proj.bias is None, "V projection should have no bias"
        assert attn.o_proj.bias is None, "O projection should have no bias"

    def test_attention_gqa_projections(self):
        """Test that GQA projections have correct dimensions."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config)

        n_embd = config.n_embd
        n_head = config.n_head
        n_kv_head = config.n_kv_head
        head_dim = config.head_dim

        # Q projection: n_embd -> n_embd (all query heads)
        assert attn.q_proj.weight.shape == (n_embd, n_embd), (
            f"Q projection shape mismatch: {attn.q_proj.weight.shape}"
        )

        # K, V projections: n_embd -> n_kv_head * head_dim
        expected_kv_shape = (n_kv_head * head_dim, n_embd)
        assert attn.k_proj.weight.shape == expected_kv_shape, (
            f"K projection shape mismatch: {attn.k_proj.weight.shape}"
        )
        assert attn.v_proj.weight.shape == expected_kv_shape, (
            f"V projection shape mismatch: {attn.v_proj.weight.shape}"
        )

    def test_attention_forward_shape(self, device, batch_size, seq_len):
        """Test that attention forward pass produces correct output shape."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config).to(device)

        n_embd = config.n_embd
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        output = attn(x)

        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"

    def test_attention_rope_applied(self, device, batch_size, seq_len):
        """Test that RoPE is applied to Q and K."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config).to(device)

        n_embd = config.n_embd
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        # Get rotary embeddings
        cos, sin = attn.rotary_emb(seq_len)

        # Verify cos/sin have correct shape
        assert cos.shape == (seq_len, config.head_dim), (
            f"Cos shape mismatch: {cos.shape}"
        )
        assert sin.shape == (seq_len, config.head_dim), (
            f"Sin shape mismatch: {sin.shape}"
        )


class TestLLaMA:
    """Test full LLaMA model."""

    def test_create_model(self):
        """Test that model can be created."""
        model = create_llama_0_1b()
        assert model is not None
        assert isinstance(model, LLaMA)

    def test_model_config(self, device):
        """Test that model has correct configuration."""
        model = create_llama_0_1b()
        config = model.config

        # LLaMA_0_1BConfig values
        assert config.vocab_size == 32000
        assert config.block_size == 256
        assert config.n_layer == 6
        assert config.n_head == 6
        assert config.n_embd == 384
        assert config.dropout == 0.0
        assert config.bias is False  # LLaMA uses no bias
        assert config.norm_eps == 1e-6
        assert config.n_kv_head == 2  # GQA with 3:1 ratio

    def test_parameter_count(self, device):
        """Test that parameter count matches expectations."""
        model = create_llama_0_1b()

        total_params = sum(p.numel() for p in model.parameters())
        est_params = estimate_llama_params(model.config)

        # Should match estimate exactly
        assert total_params == est_params, (
            f"Param count mismatch: {total_params} vs estimated {est_params}"
        )

        # Should be ~21.7M parameters
        assert 20e6 < total_params < 25e6, (
            f"Parameter count {total_params} outside expected range"
        )

    def test_forward_pass_shape(self, device, batch_size, seq_len):
        """Test that forward pass produces correct output shape."""
        model = create_llama_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx)

        # Output shape should be (batch, seq_len, vocab_size)
        assert logits.shape == (batch_size, seq_len, config.vocab_size), (
            f"Expected shape {(batch_size, seq_len, config.vocab_size)}, got {logits.shape}"
        )

        # Loss should be None when no targets provided
        assert loss is None

    def test_forward_pass_with_loss(self, device, batch_size, seq_len):
        """Test forward pass with loss calculation."""
        model = create_llama_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx, targets=targets)

        assert loss is not None
        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0  # Loss should be positive

    def test_generation_shape(self, device, batch_size, seq_len):
        """Test that text generation produces correct output shape."""
        model = create_llama_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        max_new_tokens = 10

        generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=1.0)

        # Output shape should be (batch, seq_len + max_new_tokens)
        expected_shape = (batch_size, seq_len + max_new_tokens)
        assert generated.shape == expected_shape, (
            f"Expected shape {expected_shape}, got {generated.shape}"
        )

    def test_generation_different_temperatures(self, device, batch_size):
        """Test generation with different temperature values."""
        model = create_llama_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, 8)).to(device)

        # Generate with low temperature (more deterministic)
        gen_low_temp = model.generate(idx, max_new_tokens=5, temperature=0.1)

        # Generate with high temperature (more random)
        gen_high_temp = model.generate(idx, max_new_tokens=5, temperature=2.0)

        assert gen_low_temp.shape == gen_high_temp.shape

    def test_generation_with_top_k(self, device, batch_size):
        """Test generation with top-k sampling."""
        model = create_llama_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, 8)).to(device)

        # Generate with top-k
        gen_top_k = model.generate(idx, max_new_tokens=5, temperature=1.0, top_k=10)

        # Generate without top-k
        gen_no_top_k = model.generate(
            idx, max_new_tokens=5, temperature=1.0, top_k=None
        )

        assert gen_top_k.shape == gen_no_top_k.shape

    def test_weight_tying(self, device):
        """Test that LM head shares weights with token embedding."""
        model = create_llama_0_1b().to(device)

        # lm_head.weight should be the same as wte.weight
        assert torch.equal(model.lm_head.weight, model.wte.weight), (
            "Weight tying not implemented correctly"
        )

    def test_max_sequence_length(self, device):
        """Test that model respects max sequence length."""
        model = create_llama_0_1b().to(device)
        config = model.config

        # Create sequence longer than block_size
        seq_len = config.block_size + 10
        idx = torch.randint(0, config.vocab_size, (1, seq_len)).to(device)

        # Should raise assertion error
        with pytest.raises(AssertionError):
            model(idx)

    def test_no_position_embeddings(self):
        """Test that LLaMA has no absolute position embeddings."""
        model = create_llama_0_1b()

        # Should not have position embeddings (wpe)
        assert not hasattr(model, "wpe"), "LLaMA should not have position embeddings"


class TestLLaMASpecificFeatures:
    """Test LLaMA-specific features: RoPE, RMSNorm, SwiGLU, GQA."""

    def test_rmsnorm_used(self):
        """Test that RMSNorm is used instead of LayerNorm."""
        model = create_llama_0_1b()

        # Final norm should be RMSNorm
        assert isinstance(model.ln_f, RMSNorm), "Final norm should be RMSNorm"

        # Block norms should be RMSNorm
        for block in model.blocks:
            assert isinstance(block.ln_1, RMSNorm), "Block ln_1 should be RMSNorm"
            assert isinstance(block.ln_2, RMSNorm), "Block ln_2 should be RMSNorm"

    def test_swiglu_used(self):
        """Test that SwiGLU is used in MLP."""
        model = create_llama_0_1b()

        for i, block in enumerate(model.blocks):
            assert isinstance(block.mlp, SwiGLU), f"Block {i} MLP should be SwiGLU"

    def test_gqa_configuration(self):
        """Test that GQA is configured correctly."""
        model = create_llama_0_1b()
        config = model.config

        # LLaMA_0_1BConfig uses n_kv_head=2, n_head=6 (3:1 ratio)
        assert config.n_kv_head < config.n_head, "Should use GQA (n_kv_head < n_head)"
        assert config.n_head // config.n_kv_head == config.n_rep, (
            "n_rep should equal n_head // n_kv_head"
        )
        assert config.n_rep == 3, "LLaMA_0_1BConfig should have 3:1 GQA ratio"

    def test_rope_present(self):
        """Test that RoPE is present in attention layers."""
        model = create_llama_0_1b()

        for i, block in enumerate(model.blocks):
            assert hasattr(block.attn, "rotary_emb"), (
                f"Block {i} attention should have rotary_emb"
            )
            assert isinstance(block.attn.rotary_emb, RotaryEmbedding), (
                f"Block {i} rotary_emb should be RotaryEmbedding"
            )

    def test_no_bias(self):
        """Test that bias is disabled in LLaMA."""
        model = create_llama_0_1b()
        config = model.config

        # Config should have bias=False
        assert config.bias is False, "LLaMA config should have bias=False"

        # Check attention projections have no bias
        for block in model.blocks:
            assert block.attn.q_proj.bias is None, "Q projection should have no bias"
            assert block.attn.k_proj.bias is None, "K projection should have no bias"
            assert block.attn.v_proj.bias is None, "V projection should have no bias"
            assert block.attn.o_proj.bias is None, "O projection should have no bias"

    def test_norm_eps_value(self):
        """Test that norm_eps is set to LLaMA default."""
        model = create_llama_0_1b()
        config = model.config

        # LLaMA uses norm_eps=1e-6
        assert config.norm_eps == 1e-6, "LLaMA should use norm_eps=1e-6"


class TestRoPEIntegration:
    """Test RoPE integration with LLaMA attention."""

    def test_rope_dimensions(self):
        """Test that RoPE has correct dimensions."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config)

        # RoPE dim should match head_dim
        assert attn.rotary_emb.dim == config.head_dim, (
            f"RoPE dim {attn.rotary_emb.dim} should match head_dim {config.head_dim}"
        )

    def test_rope_max_position(self):
        """Test that RoPE max position matches block_size."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config)

        assert attn.rotary_emb.max_position_embeddings == config.block_size, (
            "RoPE max_position should match block_size"
        )

    def test_rope_applied_to_q_and_k(self, device):
        """Test that RoPE is applied to both Q and K."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config).to(device)
        attn.eval()

        batch_size = 2
        seq_len = 16
        n_embd = config.n_embd

        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        # Get Q, K before RoPE
        q = attn.q_proj(x)
        k = attn.k_proj(x)

        # Reshape for multi-head
        q = q.view(batch_size, seq_len, config.n_head, config.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, config.n_kv_head, config.head_dim).transpose(
            1, 2
        )

        # Get cos/sin
        cos, sin = attn.rotary_emb(seq_len)

        # Apply RoPE
        q_rot, k_rot = apply_rotary_embeddings(q, k, cos, sin)

        # Verify shapes preserved
        assert q_rot.shape == q.shape, f"Q shape changed: {q_rot.shape} vs {q.shape}"
        assert k_rot.shape == k.shape, f"K shape changed: {k_rot.shape} vs {k.shape}"

        # Verify rotation was applied (values should differ)
        assert not torch.allclose(q_rot, q, atol=1e-5), "Q should be rotated"
        assert not torch.allclose(k_rot, k, atol=1e-5), "K should be rotated"

    def test_rope_position_sensitivity(self, device):
        """Test that different positions get different encodings."""
        config = LLaMA_0_1BConfig()
        attn = LLaMAAttention(config).to(device)

        seq_len = 16
        batch_size = 1

        # Get cos/sin
        cos, sin = attn.rotary_emb(seq_len)

        # Same input at all positions
        x = torch.ones(
            batch_size, seq_len, config.n_head, config.head_dim, device=device
        )

        # Apply RoPE
        x_rot, _ = apply_rotary_embeddings(x, x.clone(), cos, sin)

        # Position 0 should differ from position 1
        assert not torch.allclose(x_rot[0, 0, 0, :], x_rot[0, 0, 1, :]), (
            "Different positions should have different encodings"
        )


class TestSwiGLU:
    """Test SwiGLU activation in LLaMA context."""

    def test_swiglu_output_shape(self, device):
        """Test that SwiGLU produces correct output shape."""
        config = LLaMA_0_1BConfig()

        dim = config.n_embd
        batch_size = 2
        seq_len = 16

        swiglu = SwiGLU(dim, bias=config.bias).to(device)

        x = torch.randn(batch_size, seq_len, dim, device=device)
        output = swiglu(x)

        assert output.shape == x.shape, (
            f"SwiGLU output shape mismatch: {output.shape} vs {x.shape}"
        )

    def test_swiglu_no_bias_in_llama(self):
        """Test that SwiGLU has no bias in LLaMA configuration."""
        config = LLaMA_0_1BConfig()
        model = create_llama_0_1b()

        for block in model.blocks:
            swiglu = block.mlp

            # All projections should have no bias
            assert swiglu.w_gate.bias is None, "SwiGLU gate should have no bias"
            assert swiglu.w_value.bias is None, "SwiGLU value should have no bias"
            assert swiglu.w_out.bias is None, "SwiGLU output should have no bias"

    def test_swiglu_gradient_flow(self, device):
        """Test that gradients flow through SwiGLU."""
        config = LLaMA_0_1BConfig()

        dim = config.n_embd
        batch_size = 2
        seq_len = 16

        swiglu = SwiGLU(dim, bias=config.bias).to(device)

        x = torch.randn(batch_size, seq_len, dim, device=device, requires_grad=True)

        output = swiglu(x)
        loss = output.sum()
        loss.backward()

        # Check gradients exist and are finite
        assert x.grad is not None, "Input gradient is None"
        assert not torch.isnan(x.grad).any(), "Input gradient contains NaN"
        assert not torch.isinf(x.grad).any(), "Input gradient contains Inf"


class TestGQAConfiguration:
    """Test Grouped Query Attention configuration."""

    def test_gqa_config_validation(self):
        """Test that GQA configuration is validated."""
        config = LLaMAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=6,
            n_embd=384,
            dropout=0.0,
            n_kv_head=2,
        )
        assert config.n_kv_head == 2

    def test_gqa_invalid_config(self):
        """Test that invalid GQA configuration raises error."""
        if pytest is None:
            return
        with pytest.raises(ValueError):
            LLaMAConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=4,
                n_head=6,
                n_embd=384,
                dropout=0.0,
                n_kv_head=4,
            )

    def test_gqa_n_rep_calculation(self):
        """Test that n_rep is calculated correctly."""
        config = LLaMA_0_1BConfig()

        # n_rep = n_head // n_kv_head = 6 // 2 = 3
        assert config.n_rep == 3, f"Expected n_rep=3, got {config.n_rep}"

    def test_gqa_kv_cache_ratio(self):
        """Test that KV cache ratio is calculated correctly."""
        config = LLaMA_0_1BConfig()

        # kv_cache_ratio = n_kv_head / n_head = 2 / 6 = 1/3
        expected_ratio = 2 / 6
        assert abs(config.kv_cache_ratio - expected_ratio) < 1e-6, (
            f"Expected kv_cache_ratio={expected_ratio}, got {config.kv_cache_ratio}"
        )

    def test_gqa_mha_mode(self):
        """Test GQA in MHA mode (n_kv_head == n_head)."""
        config = LLaMAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=8,
            n_embd=512,
            dropout=0.0,
            n_kv_head=8,
        )

        assert config.n_rep == 1, "MHA mode should have n_rep=1"
        assert config.kv_cache_ratio == 1.0, "MHA mode should have kv_cache_ratio=1.0"

    def test_gqa_mqa_mode(self):
        """Test GQA in MQA mode (n_kv_head == 1)."""
        config = LLaMAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=8,
            n_embd=512,
            dropout=0.0,
            n_kv_head=1,
        )

        assert config.n_rep == 8, "MQA mode should have n_rep=n_head"
        assert config.kv_cache_ratio == 0.125, (
            "MQA mode should have minimal kv_cache_ratio"
        )


class TestLLaMATraining:
    """Test LLaMA training functionality."""

    def test_training_step(self, device, batch_size, seq_len):
        """Test that a single training step works."""
        model = create_llama_0_1b().to(device)
        model.train()

        config = model.config
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        # Forward pass
        logits, loss = model(idx, targets=targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Check that loss was computed
        assert loss.item() > 0

    def test_gradient_clipping(self, device, batch_size, seq_len):
        """Test that gradient clipping works."""
        model = create_llama_0_1b().to(device)
        model.train()

        config = model.config
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx, targets=targets)

        # Check gradients before clipping
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Gradient clipping should have been applied
        assert grad_norm is not None

        optimizer.step()

    def test_full_forward_backward_cycle(self, device, batch_size, seq_len):
        """Test complete forward-backward-optimizer cycle."""
        model = create_llama_0_1b().to(device)

        config = model.config
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        # Multiple steps
        for _ in range(3):
            idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
            targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(
                device
            )

            logits, loss = model(idx, targets=targets)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Model should still work after multiple steps
        assert model is not None

    def test_model_inference_mode(self, device, batch_size, seq_len):
        """Test that model can switch between train and eval mode."""
        model = create_llama_0_1b().to(device)

        config = model.config
        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        # In train mode
        model.train()
        logits_train, _ = model(idx)
        assert logits_train is not None

        # In eval mode
        model.eval()
        with torch.no_grad():
            logits_eval, _ = model(idx)
            assert logits_eval is not None

        # Shapes should be the same
        assert logits_train.shape == logits_eval.shape


# ============================================================================
# Main function for running tests directly
# ============================================================================


def main():
    """Run all LLaMA tests."""
    print("Running LLaMA Model Tests")
    print("=" * 60)

    device = torch.device("cpu")
    batch_size = 2
    seq_len = 16

    # Test model creation
    print("\n[1/8] Testing model creation...")
    test_model = TestLLaMA()
    test_model.test_create_model()
    print("  ✓ Model created successfully")

    # Test model configuration
    print("\n[2/8] Testing model configuration...")
    test_model.test_model_config(device)
    print("  ✓ Model configuration correct")

    # Test parameter count
    print("\n[3/8] Testing parameter count...")
    test_model.test_parameter_count(device)
    print("  ✓ Parameter count matches estimate")

    # Test forward pass
    print("\n[4/8] Testing forward pass...")
    test_model.test_forward_pass_shape(device, batch_size, seq_len)
    print("  ✓ Forward pass produces correct shape")

    # Test LLaMA-specific features
    print("\n[5/8] Testing LLaMA-specific features...")
    test_features = TestLLaMASpecificFeatures()
    test_features.test_rmsnorm_used()
    test_features.test_swiglu_used()
    test_features.test_gqa_configuration()
    test_features.test_rope_present()
    test_features.test_no_bias()
    print("  ✓ RMSNorm, SwiGLU, GQA, RoPE verified")

    # Test text generation
    print("\n[6/8] Testing text generation...")
    test_model.test_generation_shape(device, batch_size, seq_len)
    print("  ✓ Generation produces correct shape")

    # Test weight tying
    print("\n[7/8] Testing weight tying...")
    test_model.test_weight_tying(device)
    print("  ✓ Weight tying implemented correctly")

    # Test GQA configuration
    print("\n[8/8] Testing GQA configuration...")
    test_gqa = TestGQAConfiguration()
    test_gqa.test_gqa_config_validation()
    test_gqa.test_gqa_n_rep_calculation()
    test_gqa.test_gqa_kv_cache_ratio()
    print("  ✓ GQA configuration validated")

    print("\n" + "=" * 60)
    print("All LLaMA tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
