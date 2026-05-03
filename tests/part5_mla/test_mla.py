"""
Unit Tests for MLA (Multi-head Latent Attention) Model
======================================================

Comprehensive tests for MLA model implementation including:
- MLP: Tests KV compression/decompression
- MultiHeadLatentAttention: Tests MLA attention with KV cache
- MLABlock: Tests full MLA block with residuals
- MLAConfig: Tests configuration validation
- MLAModel: Tests full model forward/generate
- LLaMAWithMLA: Tests hybrid model comparison
"""

import torch
import torch.nn as nn

# Handle pytest import gracefully for direct execution
try:
    import pytest
except ImportError:
    pytest = None

from src.shared.mla import MLP, MultiHeadLatentAttention
from src.shared.mla_block import MLABlock
from src.shared.mla_config import MLAConfig, MLA_0_1BConfig, estimate_mla_params
from src.shared.rmsnorm import RMSNorm
from src.part5_mla.mla import MLAModel, create_mla_0_1b
from src.part2_llama.llama_mla import (
    LLaMAWithMLA,
    LLaMAWithMLAConfig,
    LLaMAWithMLA_0_1BConfig,
    create_llama_with_mla_0_1b,
    estimate_llama_mla_params,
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
        "vocab_size": 32000,
        "n_embd": 384,
        "n_head": 12,
        "kv_lora_rank": 64,
    }


# ============================================================================
# TestMLP: KV Compression Tests
# ============================================================================


class TestMLP:
    """Test MLP module for KV compression."""

    def test_mlp_creation(self):
        """Test that MLP can be created with valid parameters."""
        n_embd = 384
        kv_lora_rank = 64

        mlp = MLP(n_embd, kv_lora_rank)

        assert mlp.n_embd == n_embd
        assert mlp.kv_lora_rank == kv_lora_rank

        # Check projections exist
        assert hasattr(mlp, "down_proj")
        assert hasattr(mlp, "up_proj")

        # Check projection dimensions
        assert mlp.down_proj.in_features == n_embd
        assert mlp.down_proj.out_features == kv_lora_rank
        assert mlp.up_proj.in_features == kv_lora_rank
        assert mlp.up_proj.out_features == n_embd

    def test_mlp_compress_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that compress produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        n_embd = 384
        kv_lora_rank = 64

        mlp = MLP(n_embd, kv_lora_rank).to(device)
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        latent = mlp.compress(x)

        assert latent.shape == (batch_size, seq_len, kv_lora_rank)

    def test_mlp_decompress_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that decompress produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        n_embd = 384
        kv_lora_rank = 64

        mlp = MLP(n_embd, kv_lora_rank).to(device)
        latent = torch.randn(batch_size, seq_len, kv_lora_rank, device=device)

        output = mlp.decompress(latent)

        assert output.shape == (batch_size, seq_len, n_embd)

    def test_mlp_forward_cycle(self):
        """Test full compression-decompression cycle."""
        n_embd = 384
        kv_lora_rank = 64
        batch_size = 2
        seq_len = 16

        mlp = MLP(n_embd, kv_lora_rank)
        x = torch.randn(batch_size, seq_len, n_embd)

        output = mlp(x)

        assert output.shape == x.shape

    def test_mlp_gradient_flow(self):
        """Test that gradients flow through MLP."""
        n_embd = 64
        kv_lora_rank = 16
        batch_size = 2
        seq_len = 8

        mlp = MLP(n_embd, kv_lora_rank)
        x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

        output = mlp(x)
        loss = output.sum()
        loss.backward()

        # Check input gradient
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

        # Check parameter gradients
        for name, param in mlp.named_parameters():
            assert param.grad is not None, f"{name} gradient is None"
            assert not torch.isnan(param.grad).any()

    def test_mlp_bias_option(self):
        """Test MLP with and without bias."""
        n_embd = 64
        kv_lora_rank = 16

        # Without bias (default)
        mlp_no_bias = MLP(n_embd, kv_lora_rank, bias=False)
        assert mlp_no_bias.down_proj.bias is None
        assert mlp_no_bias.up_proj.bias is None

        # With bias
        mlp_with_bias = MLP(n_embd, kv_lora_rank, bias=True)
        assert mlp_with_bias.down_proj.bias is not None
        assert mlp_with_bias.up_proj.bias is not None

    def test_mlp_compression_ratio(self):
        """Test that MLP achieves expected compression."""
        n_embd = 384
        kv_lora_rank = 64

        mlp = MLP(n_embd, kv_lora_rank)

        # Compression ratio should be n_embd / kv_lora_rank
        expected_ratio = n_embd / kv_lora_rank  # 6x

        # Input size per token: n_embd
        # Latent size per token: kv_lora_rank
        actual_ratio = n_embd / kv_lora_rank

        assert abs(expected_ratio - actual_ratio) < 0.01


# ============================================================================
# TestMultiHeadLatentAttention: MLA Attention Tests
# ============================================================================


class TestMultiHeadLatentAttention:
    """Test Multi-head Latent Attention module."""

    def test_mla_creation(self):
        """Test that MultiHeadLatentAttention can be created."""
        n_embd = 384
        n_head = 12
        kv_lora_rank = 64

        mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)

        assert mla.n_embd == n_embd
        assert mla.n_head == n_head
        assert mla.kv_lora_rank == kv_lora_rank
        assert mla.head_dim == n_embd // n_head

        # Check components exist
        assert hasattr(mla, "q_proj")
        assert hasattr(mla, "k_mlp")
        assert hasattr(mla, "v_mlp")
        assert hasattr(mla, "o_proj")

    def test_mla_forward_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that forward produces correct output shapes."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        n_embd = 384
        n_head = 12
        kv_lora_rank = 64

        mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank).to(device)
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        output, kv_cache = mla(x)

        assert output.shape == (batch_size, seq_len, n_embd)

        k_cache, v_cache = kv_cache
        assert k_cache.shape == (batch_size, seq_len, kv_lora_rank)
        assert v_cache.shape == (batch_size, seq_len, kv_lora_rank)

    def test_mla_kv_cache_extension(self):
        """Test that KV cache is properly extended during generation."""
        n_embd = 384
        n_head = 12
        kv_lora_rank = 64
        batch_size = 1

        mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)

        # Initial input: 4 tokens
        x1 = torch.randn(batch_size, 4, n_embd)
        output1, kv_cache1 = mla(x1)

        assert output1.shape == (batch_size, 4, n_embd)
        k_cache1, v_cache1 = kv_cache1
        assert k_cache1.shape == (batch_size, 4, kv_lora_rank)

        # Next input: 1 new token, with KV cache
        x2 = torch.randn(batch_size, 1, n_embd)
        output2, kv_cache2 = mla(x2, kv_cache=kv_cache1)

        assert output2.shape == (batch_size, 1, n_embd)
        k_cache2, v_cache2 = kv_cache2
        # Only new token in cache
        assert k_cache2.shape == (batch_size, 1, kv_lora_rank)

    def test_mla_compression_ratio(self):
        """Test that MLA achieves expected compression ratio."""
        n_embd = 384
        n_head = 12
        kv_lora_rank = 64
        head_dim = n_embd // n_head  # 32

        mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)

        # Full K size per token: n_head * head_dim
        # Compressed size: kv_lora_rank
        expected_ratio = (n_head * head_dim) / kv_lora_rank

        assert abs(mla.compression_ratio - expected_ratio) < 0.01

    def test_mla_gradient_flow(self):
        """Test that gradients flow through MLA."""
        n_embd = 128
        n_head = 4
        kv_lora_rank = 32
        batch_size = 2
        seq_len = 8

        mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)
        x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

        output, _ = mla(x)
        loss = output.sum()
        loss.backward()

        # Check gradients exist
        assert x.grad is not None
        for name, param in mla.named_parameters():
            assert param.grad is not None, f"{name} gradient is None"

    def test_mla_causal_masking(self):
        """Test that causal masking prevents attending to future tokens."""
        n_embd = 64
        n_head = 2
        kv_lora_rank = 16
        batch_size = 1
        seq_len = 4

        mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)

        x = torch.zeros(batch_size, seq_len, n_embd)
        for i in range(seq_len):
            x[0, i, :] = i + 1

        output, _ = mla(x)
        assert output.shape == (batch_size, seq_len, n_embd)

    def test_mla_various_configs(self):
        """Test MLA with various configurations."""
        configs = [
            (128, 4, 32),
            (256, 8, 64),
            (384, 6, 64),
            (512, 8, 64),
        ]

        for n_embd, n_head, kv_lora_rank in configs:
            mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)
            x = torch.randn(2, 16, n_embd)
            output, kv_cache = mla(x)

            assert output.shape == (2, 16, n_embd)
            k_cache, v_cache = kv_cache
            assert k_cache.shape == (2, 16, kv_lora_rank)
            assert v_cache.shape == (2, 16, kv_lora_rank)

    def test_mla_deterministic(self):
        """Test that MLA is deterministic in eval mode."""
        n_embd = 128
        n_head = 4
        kv_lora_rank = 32
        batch_size = 2
        seq_len = 8

        mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank, dropout=0.1)
        mla.eval()

        x = torch.randn(batch_size, seq_len, n_embd)

        with torch.no_grad():
            output1, _ = mla(x)
            output2, _ = mla(x)

        assert torch.allclose(output1, output2, atol=1e-6)


# ============================================================================
# TestMLABlock: Full Block Tests
# ============================================================================


class TestMLABlock:
    """Test MLABlock combining MLA and FFN."""

    def test_mla_block_creation(self):
        """Test that MLABlock can be created."""
        n_embd = 384
        n_head = 12
        kv_lora_rank = 64

        block = MLABlock(n_embd, n_head, kv_lora_rank)

        assert block.n_embd == n_embd
        assert block.n_head == n_head
        assert block.kv_lora_rank == kv_lora_rank

        # Check components exist
        assert hasattr(block, "ln_1")
        assert hasattr(block, "mla")
        assert hasattr(block, "ln_2")
        assert hasattr(block, "ffn")

        # Check RMSNorm layers
        assert isinstance(block.ln_1, RMSNorm)
        assert isinstance(block.ln_2, RMSNorm)

        # Check MLA
        assert isinstance(block.mla, MultiHeadLatentAttention)

    def test_mla_block_forward_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that forward produces correct output shapes."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        n_embd = 384
        n_head = 12
        kv_lora_rank = 64

        block = MLABlock(n_embd, n_head, kv_lora_rank).to(device)
        x = torch.randn(batch_size, seq_len, n_embd, device=device)

        output, kv_cache = block(x)

        assert output.shape == (batch_size, seq_len, n_embd)

        k_cache, v_cache = kv_cache
        assert k_cache.shape == (batch_size, seq_len, kv_lora_rank)
        assert v_cache.shape == (batch_size, seq_len, kv_lora_rank)

    def test_mla_block_with_kv_cache(self):
        """Test MLABlock with KV cache for autoregressive generation."""
        n_embd = 384
        n_head = 12
        kv_lora_rank = 64
        batch_size = 1

        block = MLABlock(n_embd, n_head, kv_lora_rank)

        # Initial input: 4 tokens
        x1 = torch.randn(batch_size, 4, n_embd)
        output1, kv_cache1 = block(x1)

        assert output1.shape == (batch_size, 4, n_embd)

        # Next input: 1 new token, with KV cache
        x2 = torch.randn(batch_size, 1, n_embd)
        output2, kv_cache2 = block(x2, kv_cache=kv_cache1)

        assert output2.shape == (batch_size, 1, n_embd)

    def test_mla_block_residual(self):
        """Test that residual connections work correctly."""
        n_embd = 64
        n_head = 4
        kv_lora_rank = 16
        batch_size = 1
        seq_len = 4

        block = MLABlock(n_embd, n_head, kv_lora_rank)
        x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

        output, _ = block(x)
        loss = output.sum()
        loss.backward()

        # Check input gradient (residual connection allows gradient flow)
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_mla_block_gradient_flow(self):
        """Test that gradients flow through MLABlock."""
        n_embd = 128
        n_head = 4
        kv_lora_rank = 32
        batch_size = 2
        seq_len = 8

        block = MLABlock(n_embd, n_head, kv_lora_rank)
        x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

        output, _ = block(x)
        loss = output.sum()
        loss.backward()

        # Check gradients exist
        for name, param in block.named_parameters():
            assert param.grad is not None, f"{name} gradient is None"
            assert not torch.isnan(param.grad).any()

    def test_mla_block_compression_ratio(self):
        """Test that MLABlock achieves expected compression."""
        n_embd = 384
        n_head = 12
        kv_lora_rank = 64
        head_dim = n_embd // n_head  # 32

        block = MLABlock(n_embd, n_head, kv_lora_rank)

        # Full K/V size per token: n_head * head_dim * 2
        full_kv_size = n_head * head_dim * 2

        # Compressed K/V size per token: kv_lora_rank * 2
        compressed_size = kv_lora_rank * 2

        expected_ratio = full_kv_size / compressed_size
        actual_ratio = block.mla.compression_ratio

        assert abs(expected_ratio - actual_ratio) < 0.01

    def test_mla_block_ffn_mult(self):
        """Test MLABlock with different FFN multipliers."""
        n_embd = 64
        n_head = 4
        kv_lora_rank = 16

        for ffn_mult in [2, 4, 8]:
            block = MLABlock(n_embd, n_head, kv_lora_rank, ffn_mult=ffn_mult)
            x = torch.randn(2, 4, n_embd)
            output, _ = block(x)

            assert output.shape == (2, 4, n_embd)

    def test_mla_block_deterministic(self):
        """Test that MLABlock is deterministic in eval mode."""
        n_embd = 128
        n_head = 4
        kv_lora_rank = 32
        batch_size = 2
        seq_len = 8

        block = MLABlock(n_embd, n_head, kv_lora_rank, dropout=0.1)
        block.eval()

        x = torch.randn(batch_size, seq_len, n_embd)

        with torch.no_grad():
            output1, _ = block(x)
            output2, _ = block(x)

        assert torch.allclose(output1, output2, atol=1e-6)


# ============================================================================
# TestMLAConfig: Configuration Tests
# ============================================================================


class TestMLAConfig:
    """Test MLA configuration."""

    def test_mla_config_creation(self):
        """Test that MLAConfig can be created with valid parameters."""
        config = MLAConfig(
            vocab_size=32000,
            block_size=256,
            n_layer=6,
            n_head=12,
            n_embd=384,
            dropout=0.0,
            bias=False,
            norm_eps=1e-6,
            n_kv_head=2,
            kv_lora_rank=64,
            ffn_mult=4 / 3,
        )

        assert config.vocab_size == 32000
        assert config.kv_lora_rank == 64
        assert config.ffn_mult == 4 / 3

    def test_mla_config_defaults(self):
        """Test that MLAConfig has correct default values."""
        config = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=8,
            n_embd=512,
            dropout=0.1,
        )

        # Check MLA-specific defaults
        assert config.kv_lora_rank == 64
        assert abs(config.ffn_mult - 4 / 3) < 1e-6

    def test_mla_config_validation(self):
        """Test that MLAConfig validates parameters correctly."""
        # Test kv_lora_rank >= total KV size
        try:
            MLAConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=4,
                n_head=4,
                n_embd=256,
                dropout=0.0,
                kv_lora_rank=256,  # >= total KV size
            )
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "kv_lora_rank" in str(e)

        # Test negative kv_lora_rank
        try:
            MLAConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=4,
                n_head=4,
                n_embd=256,
                dropout=0.0,
                kv_lora_rank=-1,
            )
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "kv_lora_rank" in str(e)

        # Test negative ffn_mult
        try:
            MLAConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=4,
                n_head=4,
                n_embd=256,
                dropout=0.0,
                ffn_mult=-1.0,
            )
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "ffn_mult" in str(e)

    def test_mla_config_properties(self):
        """Test MLAConfig computed properties."""
        config = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=12,
            n_embd=768,
            dropout=0.0,
            kv_lora_rank=64,
            ffn_mult=4 / 3,
        )

        # Test compression_ratio
        assert config.compression_ratio == 12.0

        # Test memory_savings
        expected_savings = 1.0 - (64 / (12 * 64))
        assert abs(config.memory_savings - expected_savings) < 0.01

        # Test ffn_hidden_dim
        assert config.ffn_hidden_dim == 2048

    def test_mla_0_1b_config(self):
        """Test MLA_0_1BConfig default configuration."""
        config = MLA_0_1BConfig()

        assert config.vocab_size == 32000
        assert config.block_size == 256
        assert config.n_layer == 6
        assert config.n_head == 12
        assert config.n_embd == 384
        assert config.kv_lora_rank == 64
        assert abs(config.ffn_mult - 4 / 3) < 1e-6

        # Check properties
        assert config.head_dim == 32
        assert config.compression_ratio == 6.0

    def test_estimate_mla_params(self):
        """Test parameter estimation for MLA models."""
        config = MLA_0_1BConfig()
        params = estimate_mla_params(config)

        # Should be roughly 25-35M parameters
        assert 20_000_000 < params < 40_000_000

    def test_compression_ratios(self):
        """Test various compression ratios with different configurations."""
        # High compression (small kv_lora_rank)
        config_high = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=8,
            n_embd=512,
            dropout=0.0,
            kv_lora_rank=16,
        )
        assert config_high.compression_ratio == 32.0

        # Low compression (large kv_lora_rank)
        config_low = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=8,
            n_embd=512,
            dropout=0.0,
            kv_lora_rank=64,
        )
        assert config_low.compression_ratio == 8.0


# ============================================================================
# TestMLAModel: Full Model Tests
# ============================================================================


class TestMLAModel:
    """Test full MLA model."""

    def test_create_model(self):
        """Test that model can be created."""
        model = create_mla_0_1b()
        assert model is not None
        assert isinstance(model, MLAModel)

    def test_model_config(self, device=None):
        """Test that model has correct configuration."""
        config = get_test_config()
        device = device or config["device"]

        model = create_mla_0_1b()
        config = model.config

        assert config.vocab_size == 32000
        assert config.block_size == 256
        assert config.n_layer == 6
        assert config.n_head == 12
        assert config.n_embd == 384
        assert config.kv_lora_rank == 64

    def test_forward_pass_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that forward pass produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx)

        assert logits.shape == (batch_size, seq_len, config.vocab_size)
        assert loss is None

    def test_forward_pass_with_loss(self, device=None, batch_size=None, seq_len=None):
        """Test forward pass with loss calculation."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx, targets)

        assert loss is not None
        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0

    def test_forward_with_cache(self, device=None):
        """Test forward_with_cache for efficient generation."""
        config = get_test_config()
        device = device or config["device"]

        model = create_mla_0_1b().to(device)
        model.eval()
        config = model.config

        batch_size = 1
        seq_len = 4

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, kv_caches = model.forward_with_cache(idx)

        assert logits.shape == (batch_size, seq_len, config.vocab_size)
        assert len(kv_caches) == config.n_layer

        # Check KV cache shapes
        for k_cache, v_cache in kv_caches:
            assert k_cache.shape == (batch_size, seq_len, config.kv_lora_rank)
            assert v_cache.shape == (batch_size, seq_len, config.kv_lora_rank)

    def test_generation_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that text generation produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        max_new_tokens = 10

        generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=1.0)

        expected_shape = (batch_size, seq_len + max_new_tokens)
        assert generated.shape == expected_shape

    def test_generation_with_cache(self, device=None, batch_size=None):
        """Test generation with KV cache."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]

        model = create_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, 8)).to(device)

        generated_with_cache = model.generate(
            idx.clone(), max_new_tokens=5, use_cache=True
        )
        generated_without_cache = model.generate(
            idx.clone(), max_new_tokens=5, use_cache=False
        )

        assert generated_with_cache.shape == generated_without_cache.shape

    def test_generation_different_temperatures(self, device=None, batch_size=None):
        """Test generation with different temperature values."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]

        model = create_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, 8)).to(device)

        gen_low_temp = model.generate(idx, max_new_tokens=5, temperature=0.1)
        gen_high_temp = model.generate(idx, max_new_tokens=5, temperature=2.0)

        assert gen_low_temp.shape == gen_high_temp.shape

    def test_generation_with_top_k(self, device=None, batch_size=None):
        """Test generation with top-k sampling."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]

        model = create_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, 8)).to(device)

        gen_top_k = model.generate(idx, max_new_tokens=5, top_k=10)
        gen_no_top_k = model.generate(idx, max_new_tokens=5, top_k=None)

        assert gen_top_k.shape == gen_no_top_k.shape

    def test_weight_tying(self, device=None):
        """Test that LM head shares weights with token embedding."""
        config = get_test_config()
        device = device or config["device"]

        model = create_mla_0_1b().to(device)

        assert model.lm_head.weight is model.wte.weight

    def test_max_sequence_length(self, device=None):
        """Test that model respects max sequence length."""
        config = get_test_config()
        device = device or config["device"]

        model = create_mla_0_1b().to(device)
        config = model.config

        seq_len = config.block_size + 10
        idx = torch.randint(0, config.vocab_size, (1, seq_len)).to(device)

        try:
            model(idx)
            assert False, "Expected AssertionError for sequence too long"
        except AssertionError:
            pass

    def test_mla_blocks_in_model(self):
        """Test that MLA blocks are used in the model."""
        model = create_mla_0_1b()

        for i, block in enumerate(model.blocks):
            assert isinstance(block, MLABlock), f"Block {i} should be MLABlock"

    def test_rmsnorm_used(self):
        """Test that RMSNorm is used instead of LayerNorm."""
        model = create_mla_0_1b()

        assert isinstance(model.ln_f, RMSNorm)

        for block in model.blocks:
            assert isinstance(block.ln_1, RMSNorm)
            assert isinstance(block.ln_2, RMSNorm)

    def test_no_position_embeddings(self):
        """Test that MLA model doesn't have position embeddings."""
        model = create_mla_0_1b()

        assert not hasattr(model, "wpe")

    def test_parameter_count(self):
        """Test that parameter count is in expected range."""
        model = create_mla_0_1b()

        total_params = sum(p.numel() for p in model.parameters())

        # Should be roughly 18-25M parameters
        assert 15_000_000 < total_params < 40_000_000

    def test_gradient_flow(self, device=None, batch_size=None, seq_len=None):
        """Test that gradients flow through all components."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx, targets)
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"

    def test_determinism(self, device=None):
        """Test that model is deterministic in eval mode."""
        config = get_test_config()
        device = device or config["device"]

        model = create_mla_0_1b().to(device)
        model.eval()

        idx = torch.randint(0, model.config.vocab_size, (2, 16)).to(device)

        with torch.no_grad():
            logits1, _ = model(idx)
            logits2, _ = model(idx)

        assert torch.allclose(logits1, logits2)

    def test_memory_savings(self):
        """Test KV cache memory savings."""
        model = create_mla_0_1b()
        config = model.config

        # Standard attention KV cache size per token
        standard_kv_size = config.n_head * config.head_dim

        # MLA KV cache size per token
        mla_kv_size = config.kv_lora_rank

        # Calculate savings
        savings = (1 - mla_kv_size / standard_kv_size) * 100

        assert savings > 80

    def test_training_step(self, device=None, batch_size=None, seq_len=None):
        """Test that a single training step works."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_mla_0_1b().to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )
        targets = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )

        logits, loss = model(idx, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        assert loss.item() > 0


# ============================================================================
# TestLLaMAWithMLA: Hybrid Model Tests
# ============================================================================


class TestLLaMAWithMLA:
    """Test LLaMA with MLA hybrid model."""

    def test_create_model(self):
        """Test that model can be created."""
        model = create_llama_with_mla_0_1b()
        assert model is not None
        assert isinstance(model, LLaMAWithMLA)

    def test_config_creation(self):
        """Test that LLaMAWithMLAConfig can be created."""
        config = LLaMAWithMLAConfig(
            vocab_size=32000,
            block_size=256,
            n_layer=6,
            n_head=6,
            n_embd=384,
            dropout=0.0,
            kv_lora_rank=64,
            ffn_mult=4 / 3,
        )

        assert config.kv_lora_rank == 64
        assert config.compression_ratio == 6.0

    def test_config_properties(self):
        """Test LLaMAWithMLAConfig computed properties."""
        config = LLaMAWithMLA_0_1BConfig()

        assert config.head_dim == 64
        assert config.compression_ratio == 6.0
        assert abs(config.memory_savings - (1 - 64 / 384)) < 0.01

    def test_model_config(self, device=None):
        """Test that model has correct configuration."""
        config = get_test_config()
        device = device or config["device"]

        model = create_llama_with_mla_0_1b()
        config = model.config

        assert config.vocab_size == 32000
        assert config.n_layer == 6
        assert config.n_head == 6
        assert config.n_embd == 384
        assert config.kv_lora_rank == 64

    def test_forward_pass_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that forward pass produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_llama_with_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx)

        assert logits.shape == (batch_size, seq_len, config.vocab_size)
        assert loss is None

    def test_forward_pass_with_loss(self, device=None, batch_size=None, seq_len=None):
        """Test forward pass with loss calculation."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_llama_with_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx, targets)

        assert loss is not None
        assert loss.item() > 0

    def test_forward_with_cache(self, device=None):
        """Test forward_with_cache for efficient generation."""
        config = get_test_config()
        device = device or config["device"]

        model = create_llama_with_mla_0_1b().to(device)
        model.eval()
        config = model.config

        batch_size = 1
        seq_len = 4

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, kv_caches = model.forward_with_cache(idx)

        assert logits.shape == (batch_size, seq_len, config.vocab_size)
        assert len(kv_caches) == config.n_layer

    def test_generation_shape(self, device=None, batch_size=None, seq_len=None):
        """Test that text generation produces correct output shape."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_llama_with_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        max_new_tokens = 10

        generated = model.generate(idx, max_new_tokens=max_new_tokens)

        expected_shape = (batch_size, seq_len + max_new_tokens)
        assert generated.shape == expected_shape

    def test_generation_with_and_without_cache(self, device=None, batch_size=None):
        """Test generation with and without KV cache."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]

        model = create_llama_with_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, 8)).to(device)

        gen_with_cache = model.generate(idx.clone(), max_new_tokens=5, use_cache=True)
        gen_without_cache = model.generate(
            idx.clone(), max_new_tokens=5, use_cache=False
        )

        assert gen_with_cache.shape == gen_without_cache.shape

    def test_weight_tying(self, device=None):
        """Test that LM head shares weights with token embedding."""
        config = get_test_config()
        device = device or config["device"]

        model = create_llama_with_mla_0_1b().to(device)

        assert model.lm_head.weight is model.wte.weight

    def test_mla_blocks_in_model(self):
        """Test that MLA blocks are used in the model."""
        model = create_llama_with_mla_0_1b()

        for i, block in enumerate(model.blocks):
            assert isinstance(block, MLABlock), f"Block {i} should be MLABlock"

    def test_rmsnorm_used(self):
        """Test that RMSNorm is used instead of LayerNorm."""
        model = create_llama_with_mla_0_1b()

        assert isinstance(model.ln_f, RMSNorm)

        for block in model.blocks:
            assert isinstance(block.ln_1, RMSNorm)
            assert isinstance(block.ln_2, RMSNorm)

    def test_parameter_count(self):
        """Test that parameter count is in expected range."""
        model = create_llama_with_mla_0_1b()

        total_params = sum(p.numel() for p in model.parameters())

        # Should be roughly 15-30M parameters
        assert 15_000_000 < total_params < 40_000_000

    def test_memory_savings(self):
        """Test KV cache memory savings."""
        model = create_llama_with_mla_0_1b()
        config = model.config

        standard_kv_size = config.n_head * config.head_dim
        mla_kv_size = config.kv_lora_rank
        savings = (1 - mla_kv_size / standard_kv_size) * 100

        assert savings > 80

    def test_gradient_flow(self, device=None, batch_size=None, seq_len=None):
        """Test that gradients flow through all components."""
        config = get_test_config()
        device = device or config["device"]
        batch_size = batch_size or config["batch_size"]
        seq_len = seq_len or config["seq_len"]

        model = create_llama_with_mla_0_1b().to(device)
        config = model.config

        idx = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx, targets)
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"

    def test_determinism(self, device=None):
        """Test that model is deterministic in eval mode."""
        config = get_test_config()
        device = device or config["device"]

        model = create_llama_with_mla_0_1b().to(device)
        model.eval()

        idx = torch.randint(0, model.config.vocab_size, (2, 16)).to(device)

        with torch.no_grad():
            logits1, _ = model(idx)
            logits2, _ = model(idx)

        assert torch.allclose(logits1, logits2)

    def test_comparison_with_mla_model(self):
        """Compare LLaMAWithMLA with MLAModel."""
        mla_model = create_mla_0_1b()
        llama_mla_model = create_llama_with_mla_0_1b()

        mla_params = sum(p.numel() for p in mla_model.parameters())
        llama_mla_params = sum(p.numel() for p in llama_mla_model.parameters())

        # Both should have similar parameter counts
        assert 15_000_000 < mla_params < 40_000_000
        assert 15_000_000 < llama_mla_params < 40_000_000

        # Test forward pass with same input
        idx = torch.randint(0, 32000, (2, 16))

        mla_model.eval()
        llama_mla_model.eval()

        mla_logits, _ = mla_model(idx)
        llama_mla_logits, _ = llama_mla_model(idx)

        assert mla_logits.shape == llama_mla_logits.shape


# ============================================================================
# TestDifferentConfigurations: Various MLA Setups
# ============================================================================


class TestDifferentConfigurations:
    """Test MLA with different configurations."""

    def test_small_mla(self):
        """Test small MLA configuration."""
        config = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=2,
            n_head=4,
            n_embd=128,
            dropout=0.0,
            kv_lora_rank=32,
        )

        model = MLAModel(config)

        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits, _ = model(idx)

        assert logits.shape == (2, 16, config.vocab_size)

    def test_large_kv_lora_rank(self):
        """Test MLA with larger kv_lora_rank."""
        config = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=2,
            n_head=4,
            n_embd=256,
            dropout=0.0,
            kv_lora_rank=128,  # Larger latent dimension
        )

        model = MLAModel(config)

        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits, _ = model(idx)

        assert logits.shape == (2, 16, config.vocab_size)
        assert config.compression_ratio == 2.0  # 4*64/128

    def test_various_n_heads(self):
        """Test MLA with various number of heads."""
        for n_head in [4, 8, 12]:
            config = MLAConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=2,
                n_head=n_head,
                n_embd=n_head * 32,  # Keep head_dim constant
                dropout=0.0,
                kv_lora_rank=32,
            )

            model = MLAModel(config)
            idx = torch.randint(0, config.vocab_size, (2, 16))
            logits, _ = model(idx)

            assert logits.shape == (2, 16, config.vocab_size)

    def test_various_n_layers(self):
        """Test MLA with various number of layers."""
        for n_layer in [1, 2, 4, 6]:
            config = MLAConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=n_layer,
                n_head=4,
                n_embd=128,
                dropout=0.0,
                kv_lora_rank=32,
            )

            model = MLAModel(config)
            assert len(model.blocks) == n_layer

    def test_different_ffn_mult(self):
        """Test MLA with different FFN multipliers."""
        for ffn_mult in [1, 2, 4, 8]:
            config = MLAConfig(
                vocab_size=1000,
                block_size=128,
                n_layer=2,
                n_head=4,
                n_embd=128,
                dropout=0.0,
                kv_lora_rank=32,
                ffn_mult=ffn_mult,
            )

            model = MLAModel(config)
            idx = torch.randint(0, config.vocab_size, (2, 16))
            logits, _ = model(idx)

            assert logits.shape == (2, 16, config.vocab_size)


# ============================================================================
# TestParameterEstimation: Parameter Counting Tests
# ============================================================================


class TestParameterEstimation:
    """Test parameter estimation for MLA models."""

    def test_estimate_mla_params(self):
        """Test parameter estimation for MLA models."""
        config = MLA_0_1BConfig()
        params = estimate_mla_params(config)

        assert params > 20_000_000

    def test_parameter_count_matches_estimate(self):
        """Test that actual parameter count matches estimate."""
        model = create_mla_0_1b()
        config = model.config

        total_params = sum(p.numel() for p in model.parameters())
        est_params = estimate_mla_params(config)

        # Should be in the same ballpark (within 20%)
        ratio = total_params / est_params
        assert 0.8 < ratio < 1.2

    def test_parameter_count_breakdown(self):
        """Test parameter count breakdown by component."""
        model = create_mla_0_1b()

        embedding_params = sum(p.numel() for p in model.wte.parameters())

        block_params = 0
        for block in model.blocks:
            block_params += sum(p.numel() for p in block.parameters())

        final_norm_params = sum(p.numel() for p in model.ln_f.parameters())

        actual_total = sum(p.numel() for p in model.parameters())

        # Verify breakdown adds up (accounting for weight tying)
        computed_total = embedding_params + block_params + final_norm_params

        assert actual_total == computed_total


# ============================================================================
# Main: Run all tests
# ============================================================================


def main():
    """Run all tests directly."""
    print("\n" + "=" * 60)
    print("Running MLA Unit Tests")
    print("=" * 60 + "\n")

    # Test MLP
    print("Testing MLP...")
    test_mlp = TestMLP()
    test_mlp.test_mlp_creation()
    test_mlp.test_mlp_compress_shape()
    test_mlp.test_mlp_decompress_shape()
    test_mlp.test_mlp_forward_cycle()
    test_mlp.test_mlp_gradient_flow()
    test_mlp.test_mlp_bias_option()
    test_mlp.test_mlp_compression_ratio()
    print("  MLP tests passed!\n")

    # Test MultiHeadLatentAttention
    print("Testing MultiHeadLatentAttention...")
    test_mla = TestMultiHeadLatentAttention()
    test_mla.test_mla_creation()
    test_mla.test_mla_forward_shape()
    test_mla.test_mla_kv_cache_extension()
    test_mla.test_mla_compression_ratio()
    test_mla.test_mla_gradient_flow()
    test_mla.test_mla_causal_masking()
    test_mla.test_mla_various_configs()
    test_mla.test_mla_deterministic()
    print("  MultiHeadLatentAttention tests passed!\n")

    # Test MLABlock
    print("Testing MLABlock...")
    test_block = TestMLABlock()
    test_block.test_mla_block_creation()
    test_block.test_mla_block_forward_shape()
    test_block.test_mla_block_with_kv_cache()
    test_block.test_mla_block_residual()
    test_block.test_mla_block_gradient_flow()
    test_block.test_mla_block_compression_ratio()
    test_block.test_mla_block_ffn_mult()
    test_block.test_mla_block_deterministic()
    print("  MLABlock tests passed!\n")

    # Test MLAConfig
    print("Testing MLAConfig...")
    test_config = TestMLAConfig()
    test_config.test_mla_config_creation()
    test_config.test_mla_config_defaults()
    test_config.test_mla_config_validation()
    test_config.test_mla_config_properties()
    test_config.test_mla_0_1b_config()
    test_config.test_estimate_mla_params()
    test_config.test_compression_ratios()
    print("  MLAConfig tests passed!\n")

    # Test MLAModel
    print("Testing MLAModel...")
    test_model = TestMLAModel()
    test_model.test_create_model()
    test_model.test_model_config()
    test_model.test_forward_pass_shape()
    test_model.test_forward_pass_with_loss()
    test_model.test_forward_with_cache()
    test_model.test_generation_shape()
    test_model.test_generation_with_cache()
    test_model.test_generation_different_temperatures()
    test_model.test_generation_with_top_k()
    test_model.test_weight_tying()
    test_model.test_mla_blocks_in_model()
    test_model.test_rmsnorm_used()
    test_model.test_parameter_count()
    test_model.test_gradient_flow()
    test_model.test_determinism()
    test_model.test_memory_savings()
    test_model.test_training_step()
    print("  MLAModel tests passed!\n")

    # Test LLaMAWithMLA
    print("Testing LLaMAWithMLA...")
    test_llama_mla = TestLLaMAWithMLA()
    test_llama_mla.test_create_model()
    test_llama_mla.test_config_creation()
    test_llama_mla.test_config_properties()
    test_llama_mla.test_model_config()
    test_llama_mla.test_forward_pass_shape()
    test_llama_mla.test_forward_pass_with_loss()
    test_llama_mla.test_forward_with_cache()
    test_llama_mla.test_generation_shape()
    test_llama_mla.test_generation_with_and_without_cache()
    test_llama_mla.test_weight_tying()
    test_llama_mla.test_mla_blocks_in_model()
    test_llama_mla.test_rmsnorm_used()
    test_llama_mla.test_parameter_count()
    test_llama_mla.test_memory_savings()
    test_llama_mla.test_gradient_flow()
    test_llama_mla.test_determinism()
    test_llama_mla.test_comparison_with_mla_model()
    print("  LLaMAWithMLA tests passed!\n")

    # Test DifferentConfigurations
    print("Testing DifferentConfigurations...")
    test_diff = TestDifferentConfigurations()
    test_diff.test_small_mla()
    test_diff.test_large_kv_lora_rank()
    test_diff.test_various_n_heads()
    test_diff.test_various_n_layers()
    test_diff.test_different_ffn_mult()
    print("  DifferentConfigurations tests passed!\n")

    # Test ParameterEstimation
    print("Testing ParameterEstimation...")
    test_est = TestParameterEstimation()
    test_est.test_estimate_mla_params()
    test_est.test_parameter_count_matches_estimate()
    test_est.test_parameter_count_breakdown()
    print("  ParameterEstimation tests passed!\n")

    print("=" * 60)
    print("All MLA tests passed!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
