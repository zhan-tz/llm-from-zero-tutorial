"""
MLA (Multi-head Latent Attention) Configuration
===============================================

Configuration class for MLA-style models like DeepSeek V2/V3.
Extends LLaMAConfig with MLA-specific parameters for KV cache compression.

Key MLA Concepts:
- kv_lora_rank: Latent dimension for KV compression (default 64)
- Compression: n_heads * head_dim -> kv_lora_rank (e.g., 12*64 -> 64 = 83% reduction)
- ffn_mult: FFN hidden dimension multiplier (default 4/3 for SwiGLU)

Reference: DeepSeek-V2/V3 Technical Report
"""

from dataclasses import dataclass
from typing import Optional

from .llama_config import LLaMAConfig


@dataclass
class MLAConfig(LLaMAConfig):
    """MLA model configuration.

    Extends LLaMAConfig with MLA-specific parameters:
    - kv_lora_rank: Latent dimension for KV compression
    - ffn_mult: Multiplier for FFN hidden dimension (before *2 for SwiGLU)

    MLA uses KV compression to dramatically reduce memory:
    - Standard: K/V each have shape (batch, seq, n_head, head_dim)
    - MLA: K/V latent each have shape (batch, seq, kv_lora_rank)

    Compression ratio = (n_head * head_dim) / kv_lora_rank
    Example: (12 * 64) / 64 = 12x compression (83% memory savings)

    Parameter Constraints:
    - All LLaMAConfig constraints apply
    - kv_lora_rank must be <= head_dim
    - ffn_mult must be > 0
    """

    # MLA-specific parameters
    kv_lora_rank: int = 64  # Latent dimension for KV compression
    ffn_mult: float = 4 / 3  # FFN multiplier (before *2 for SwiGLU)

    def _validate(self):
        """Validate MLA configuration parameters."""
        # Call parent validation first
        super()._validate()

        # Check kv_lora_rank < total KV size (n_head * head_dim)
        # MLA compresses n_head * head_dim -> kv_lora_rank
        total_kv_size = self.n_head * self.head_dim
        if self.kv_lora_rank >= total_kv_size:
            raise ValueError(
                f"kv_lora_rank ({self.kv_lora_rank}) must be < total KV size ({total_kv_size}). "
                f"MLA compresses KV cache from {total_kv_size} to {self.kv_lora_rank} dimensions."
            )

        # Check kv_lora_rank is positive
        if self.kv_lora_rank <= 0:
            raise ValueError(f"kv_lora_rank ({self.kv_lora_rank}) must be positive")

        # Check ffn_mult is positive
        if self.ffn_mult <= 0:
            raise ValueError(f"ffn_mult ({self.ffn_mult}) must be positive")

    @property
    def compression_ratio(self) -> float:
        """KV cache compression ratio compared to standard attention.

        Returns:
            Ratio of standard KV size to MLA KV size.
            E.g., 6.0 means MLA uses 6x less memory.
        """
        # Standard: n_head * head_dim per token for each of K and V
        # MLA: kv_lora_rank per token for each of K_latent and V_latent
        standard_size = self.n_head * self.head_dim
        mla_size = self.kv_lora_rank
        return standard_size / mla_size

    @property
    def memory_savings(self) -> float:
        """Percentage of KV cache memory saved by MLA.

        Returns:
            Percentage saved (0.0 to 1.0).
            E.g., 0.83 means 83% memory savings.
        """
        return 1.0 - (self.kv_lora_rank / (self.n_head * self.head_dim))

    @property
    def ffn_hidden_dim(self) -> int:
        """FFN hidden dimension for SwiGLU.

        SwiGLU uses 3 projections: gate, up, down.
        Hidden dim = n_embd * ffn_mult * 2 (the *2 is for gate+up splitting)
        """
        return int(self.n_embd * self.ffn_mult * 2)


@dataclass
class MLA_0_1BConfig(MLAConfig):
    """MLA 0.1B model configuration (scaled down from DeepSeek V2).

    Based on DeepSeek V2 architecture with KV compression:
    - 12 attention heads with 64-dim latent KV compression
    - SwiGLU MLP with 4/3 * 2 hidden dimension
    - GQA with 2 KV heads (inherited from LLaMA_0_1BConfig)

    Parameters (estimated):
        - Similar to LLaMA_0_1BConfig but with MLA compression
        - KV cache: 83% memory reduction vs standard attention

    Key MLA settings:
        - kv_lora_rank=64: Compress 12 heads to 64-dim latent
        - ffn_mult=4/3: Standard SwiGLU scaling
    """

    vocab_size: int = 32000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 12  # MLA uses 12 heads
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False
    norm_eps: float = 1e-6
    n_kv_head: int = 2  # GQA: 12 query heads share 2 KV heads
    kv_lora_rank: int = 64  # Compress to 64-dim latent
    ffn_mult: float = 4 / 3  # SwiGLU scaling


def estimate_mla_params(config: MLAConfig) -> int:
    """
    Estimate total number of parameters for an MLA model.

    Args:
        config: MLA configuration

    Returns:
        Total parameter count

    Formula (MLA-style with SwiGLU):
        - Embedding: vocab_size * n_embd
        - MLA Attention (per layer):
            - Q projection: n_embd * n_embd
            - KV latent projection: n_embd * kv_lora_rank
            - Output projection: n_embd * n_embd
        - SwiGLU MLP (per layer): 3 * n_embd * ffn_hidden_dim
        - RMSNorm: 2 * n_embd per layer
    """
    vocab_size = config.vocab_size
    n_embd = config.n_embd
    n_layer = config.n_layer
    kv_lora_rank = config.kv_lora_rank
    ffn_hidden_dim = config.ffn_hidden_dim

    # Embedding parameters
    embedding_params = vocab_size * n_embd

    # MLA Attention parameters per layer
    # Q projection: n_embd * n_embd
    # K/V latent: n_embd * kv_lora_rank (compressed)
    # Output: n_embd * n_embd
    attn_params = (
        n_embd * n_embd  # Q projection
        + n_embd * kv_lora_rank  # K latent projection
        + n_embd * kv_lora_rank  # V latent projection
        + n_embd * n_embd  # Output projection
    )

    # SwiGLU MLP parameters per layer
    # gate, up, down projections
    mlp_params = 3 * n_embd * ffn_hidden_dim

    # RMSNorm parameters per layer (2 norms)
    norm_params = 2 * n_embd

    # Final layer norm
    final_norm_params = n_embd

    total_params = (
        embedding_params
        + n_layer * (attn_params + mlp_params + norm_params)
        + final_norm_params
    )

    return total_params


# ============================================================================
# Tests
# ============================================================================


def test_mla_config_creation():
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
    assert config.block_size == 256
    assert config.n_layer == 6
    assert config.n_head == 12
    assert config.n_embd == 384
    assert config.dropout == 0.0
    assert config.bias == False
    assert config.norm_eps == 1e-6
    assert config.n_kv_head == 2
    assert config.kv_lora_rank == 64
    assert config.ffn_mult == 4 / 3
    print("✓ MLAConfig creation test passed")


def test_mla_config_defaults():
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
    assert config.kv_lora_rank == 64, (
        f"Expected kv_lora_rank=64, got {config.kv_lora_rank}"
    )
    assert abs(config.ffn_mult - 4 / 3) < 1e-6, (
        f"Expected ffn_mult=4/3, got {config.ffn_mult}"
    )
    # Check inherited defaults
    assert config.norm_eps == 1e-6, f"Expected norm_eps=1e-6, got {config.norm_eps}"
    assert config.n_kv_head == 1, f"Expected n_kv_head=1, got {config.n_kv_head}"
    assert config.bias == False, f"Expected bias=False, got {config.bias}"
    print("✓ MLAConfig defaults test passed")


def test_mla_config_validation():
    """Test that MLAConfig validates parameters correctly."""
    # Test kv_lora_rank >= total KV size (n_head * head_dim)
    try:
        config = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,  # head_dim = 64, total_kv = 256
            dropout=0.0,
            kv_lora_rank=256,  # 256 >= 256 (total KV size)
        )
        assert False, "Should have raised ValueError for kv_lora_rank >= total KV size"
    except ValueError as e:
        assert "kv_lora_rank" in str(e) and "total KV size" in str(e)
        print("✓ kv_lora_rank validation test passed")

    # Test negative kv_lora_rank
    try:
        config = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,
            dropout=0.0,
            kv_lora_rank=-1,
        )
        assert False, "Should have raised ValueError for negative kv_lora_rank"
    except ValueError as e:
        assert "kv_lora_rank" in str(e)
        print("✓ negative kv_lora_rank validation test passed")

    # Test negative ffn_mult
    try:
        config = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,
            dropout=0.0,
            ffn_mult=-1.0,
        )
        assert False, "Should have raised ValueError for negative ffn_mult"
    except ValueError as e:
        assert "ffn_mult" in str(e)
        print("✓ ffn_mult validation test passed")


def test_mla_config_properties():
    """Test MLAConfig computed properties."""
    config = MLAConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=12,
        n_embd=768,  # head_dim = 64
        dropout=0.0,
        kv_lora_rank=64,
        ffn_mult=4 / 3,
    )

    # Test compression_ratio
    # Standard: 12 * 64 = 768
    # MLA: 64
    # Ratio: 768 / 64 = 12
    assert config.compression_ratio == 12.0, (
        f"Expected compression_ratio=12.0, got {config.compression_ratio}"
    )

    # Test memory_savings
    # Savings: 1 - 64/768 = 1 - 0.0833 = 0.9167
    expected_savings = 1.0 - (64 / (12 * 64))
    assert abs(config.memory_savings - expected_savings) < 0.01, (
        f"Expected memory_savings={expected_savings}, got {config.memory_savings}"
    )

    # Test ffn_hidden_dim
    # n_embd * ffn_mult * 2 = 768 * 4/3 * 2 = 2048
    assert config.ffn_hidden_dim == 2048, (
        f"Expected ffn_hidden_dim=2048, got {config.ffn_hidden_dim}"
    )

    print("✓ MLAConfig properties test passed")


def test_mla_0_1b_config():
    """Test MLA_0_1BConfig default configuration."""
    config = MLA_0_1BConfig()

    # Check all expected values
    assert config.vocab_size == 32000
    assert config.block_size == 256
    assert config.n_layer == 6
    assert config.n_head == 12
    assert config.n_embd == 384
    assert config.dropout == 0.0
    assert config.bias == False
    assert config.norm_eps == 1e-6
    assert config.n_kv_head == 2
    assert config.kv_lora_rank == 64
    assert abs(config.ffn_mult - 4 / 3) < 1e-6

    # Check properties
    assert config.head_dim == 32  # 384 / 12
    assert config.n_rep == 6  # 12 / 2
    assert config.compression_ratio == 6.0  # (12 * 32) / 64 = 6

    print("✓ MLA_0_1BConfig test passed")


def test_estimate_mla_params():
    """Test parameter estimation for MLA models."""
    config = MLA_0_1BConfig()
    params = estimate_mla_params(config)

    # Should be roughly 25-35M parameters
    assert 20_000_000 < params < 40_000_000, f"Expected ~30M params, got {params:,}"

    print(
        f"✓ Parameter estimation test passed: {params:,} params ({params / 1e6:.1f}M)"
    )


def test_compression_ratios():
    """Test various compression ratios with different configurations."""
    # High compression (small kv_lora_rank)
    config_high = MLAConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=8,
        n_embd=512,  # head_dim = 64
        dropout=0.0,
        kv_lora_rank=16,  # 8 * 64 / 16 = 32x compression
    )
    assert config_high.compression_ratio == 32.0
    assert abs(config_high.memory_savings - (1 - 16 / 512)) < 0.01

    # Low compression (large kv_lora_rank)
    config_low = MLAConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=8,
        n_embd=512,  # head_dim = 64
        dropout=0.0,
        kv_lora_rank=64,  # 8 * 64 / 64 = 8x compression
    )
    assert config_low.compression_ratio == 8.0
    assert abs(config_low.memory_savings - (1 - 64 / 512)) < 0.01

    print("✓ Compression ratios test passed")


def test_inheritance():
    """Test that MLAConfig properly inherits from LLaMAConfig."""
    config = MLA_0_1BConfig()

    # Check inherited properties work
    assert hasattr(config, "head_dim")  # From LLaMAConfig
    assert hasattr(config, "n_rep")  # From LLaMAConfig
    assert hasattr(config, "kv_cache_ratio")  # From LLaMAConfig
    assert hasattr(config, "compression_ratio")  # MLA-specific

    # Check that LLaMA validation still works
    try:
        # n_head not divisible by n_kv_head
        bad_config = MLAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=6,
            n_embd=384,
            dropout=0.0,
            n_kv_head=4,  # 6 % 4 != 0
        )
        assert False, "Should have raised ValueError from LLaMAConfig validation"
    except ValueError as e:
        assert "n_head" in str(e) and "n_kv_head" in str(e)
        print("✓ Inheritance validation test passed")


def run_tests():
    """Run all tests."""
    print("\n" + "=" * 50)
    print("Running MLAConfig Tests")
    print("=" * 50 + "\n")

    test_mla_config_creation()
    test_mla_config_defaults()
    test_mla_config_validation()
    test_mla_config_properties()
    test_mla_0_1b_config()
    test_estimate_mla_params()
    test_compression_ratios()
    test_inheritance()

    print("\n" + "=" * 50)
    print("All MLAConfig tests passed! ✓")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    run_tests()
