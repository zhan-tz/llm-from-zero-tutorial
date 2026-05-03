"""
LLaMA Configuration
================

Configuration classes for LLaMA-style models.
Extends GPTConfig with LLaMA-specific parameters.
"""

from dataclasses import dataclass
from typing import Optional

from .config import GPTConfig


@dataclass
class LLaMAConfig(GPTConfig):
    """LLaMA model configuration.

    Extends GPTConfig with LLaMA-specific parameters:
    - norm_eps: epsilon for RMSNorm (default 1e-6, per LLaMA paper)
    - n_kv_head: number of key-value heads for Grouped Query Attention
      (default 1 = Multi-Query Attention, set to n_head for standard MHA)

    LLaMA uses:
    - RMSNorm instead of LayerNorm (norm_eps parameter)
    - SwiGLU instead of GELU in MLP
    - RoPE for position encoding
    - GQA for efficient attention (n_kv_head parameter)
    - No bias in attention and MLP projections

    Parameter Constraints:
    - n_embd % n_head == 0 (embedding divisible by heads)
    - n_head % n_kv_head == 0 (heads divisible by KV heads)
    """

    # LLaMA-specific parameters
    norm_eps: float = 1e-6  # Epsilon for RMSNorm stability
    n_kv_head: int = 1  # KV heads for GQA (1 = MQA, n_head = MHA)

    # Override defaults for LLaMA style
    bias: bool = False  # LLaMA doesn't use bias

    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate()

    def _validate(self):
        """Validate LLaMA configuration parameters."""
        # Check n_embd divisible by n_head
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )

        # Check n_head divisible by n_kv_head
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )

        # Check norm_eps is positive
        if self.norm_eps <= 0:
            raise ValueError(f"norm_eps ({self.norm_eps}) must be positive")

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head."""
        return self.n_embd // self.n_head

    @property
    def n_rep(self) -> int:
        """Number of query heads per KV head (for GQA expansion)."""
        return self.n_head // self.n_kv_head

    @property
    def kv_cache_ratio(self) -> float:
        """Ratio of KV cache size compared to standard MHA (1.0 = full cache)."""
        return self.n_kv_head / self.n_head


@dataclass
class LLaMA_0_1BConfig(LLaMAConfig):
    """LLaMA 0.1B model configuration (scaled down from LLaMA 7B).

    Scaling approach: Proportional scaling to match ~100M parameters.
    Based on GPT2_0_1BConfig dimensions with LLaMA-specific settings.

    Parameters (estimated):
        - Embedding: vocab_size * n_embd = 32000 * 384 ≈ 12.3M
        - Attention (per layer): 4 * n_embd * n_embd ≈ 0.59M
        - SwiGLU MLP (per layer): ~3 * n_embd * hidden_dim ≈ 0.59M
        - Total (6 layers): ~25M (without embedding)

    Key differences from GPT2_0_1BConfig:
        - vocab_size: 32000 (LLaMA tokenizer)
        - bias: False (LLaMA doesn't use bias)
        - norm_eps: 1e-6 (for RMSNorm)
        - n_kv_head: 2 (GQA with 3:1 ratio)
    """

    vocab_size: int = 32000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False
    norm_eps: float = 1e-6
    n_kv_head: int = 2  # GQA: 6 query heads share 2 KV heads (3:1 ratio)


def estimate_llama_params(config: LLaMAConfig) -> int:
    """
    Estimate total number of parameters for a LLaMA model.

    Args:
        config: LLaMA configuration

    Returns:
        Total parameter count

    Formula (LLaMA-style with SwiGLU):
        - Embedding: vocab_size * n_embd
        - Attention (per layer): n_embd * n_embd + n_embd * n_kv_head * head_dim * 2
        - SwiGLU MLP (per layer): 3 * n_embd * hidden_dim (gate, up, down)
        - RMSNorm: 2 * n_embd per layer (2 norms per block)
    """
    vocab_size = config.vocab_size
    n_embd = config.n_embd
    n_layer = config.n_layer
    n_head = config.n_head
    n_kv_head = config.n_kv_head
    head_dim = config.head_dim

    # Embedding parameters
    embedding_params = vocab_size * n_embd

    # Attention parameters per layer (Q, K, V, O projections, no bias)
    # Q: n_embd * n_embd
    # K: n_embd * (n_kv_head * head_dim)
    # V: n_embd * (n_kv_head * head_dim)
    # O: n_embd * n_embd
    attn_params = (
        n_embd * n_embd  # Q projection
        + n_embd * (n_kv_head * head_dim)  # K projection
        + n_embd * (n_kv_head * head_dim)  # V projection
        + n_embd * n_embd  # O projection
    )

    # SwiGLU MLP parameters per layer
    # hidden_dim = int(n_embd * 4/3 * 2) for SwiGLU
    hidden_dim = int(n_embd * 4 / 3 * 2)
    mlp_params = 3 * n_embd * hidden_dim  # gate, up, down projections

    # RMSNorm parameters per layer (2 norms: attention and MLP)
    norm_params = 2 * n_embd  # Only gamma, no bias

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


def test_llama_config_creation():
    """Test that LLaMAConfig can be created with valid parameters."""
    config = LLaMAConfig(
        vocab_size=32000,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.0,
        bias=False,
        norm_eps=1e-6,
        n_kv_head=2,
    )

    assert config.vocab_size == 32000
    assert config.block_size == 256
    assert config.n_layer == 6
    assert config.n_head == 6
    assert config.n_embd == 384
    assert config.dropout == 0.0
    assert config.bias == False
    assert config.norm_eps == 1e-6
    assert config.n_kv_head == 2
    print("✓ LLaMAConfig creation test passed")


def test_llama_config_defaults():
    """Test that LLaMAConfig has correct default values."""
    config = LLaMAConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        dropout=0.1,
    )

    # Check LLaMA-specific defaults
    assert config.norm_eps == 1e-6, f"Expected norm_eps=1e-6, got {config.norm_eps}"
    assert config.n_kv_head == 1, f"Expected n_kv_head=1, got {config.n_kv_head}"
    assert config.bias == False, f"Expected bias=False, got {config.bias}"
    print("✓ LLaMAConfig defaults test passed")


def test_llama_config_validation():
    """Test that LLaMAConfig validates parameters correctly."""
    # Test n_head not divisible by n_kv_head
    try:
        config = LLaMAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=6,
            n_embd=384,
            dropout=0.0,
            n_kv_head=4,  # 6 % 4 != 0
        )
        assert False, "Should have raised ValueError for n_kv_head not dividing n_head"
    except ValueError as e:
        assert "n_head" in str(e) and "n_kv_head" in str(e)
        print("✓ n_kv_head validation test passed")

    # Test n_embd not divisible by n_head
    try:
        config = LLaMAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=5,
            n_embd=384,  # 384 % 5 != 0
            dropout=0.0,
        )
        assert False, "Should have raised ValueError for n_embd not divisible by n_head"
    except ValueError as e:
        assert "n_embd" in str(e) and "n_head" in str(e)
        print("✓ n_embd validation test passed")

    # Test negative norm_eps
    try:
        config = LLaMAConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,
            dropout=0.0,
            norm_eps=-1e-6,
        )
        assert False, "Should have raised ValueError for negative norm_eps"
    except ValueError as e:
        assert "norm_eps" in str(e)
        print("✓ norm_eps validation test passed")


def test_llama_config_properties():
    """Test LLaMAConfig computed properties."""
    config = LLaMAConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=8,
        n_embd=512,
        dropout=0.0,
        n_kv_head=2,
    )

    # Test head_dim
    assert config.head_dim == 64, f"Expected head_dim=64, got {config.head_dim}"

    # Test n_rep (query heads per KV head)
    assert config.n_rep == 4, f"Expected n_rep=4, got {config.n_rep}"

    # Test kv_cache_ratio
    assert config.kv_cache_ratio == 0.25, (
        f"Expected kv_cache_ratio=0.25, got {config.kv_cache_ratio}"
    )

    print("✓ LLaMAConfig properties test passed")


def test_llama_0_1b_config():
    """Test LLaMA_0_1BConfig default configuration."""
    config = LLaMA_0_1BConfig()

    # Check all expected values
    assert config.vocab_size == 32000
    assert config.block_size == 256
    assert config.n_layer == 6
    assert config.n_head == 6
    assert config.n_embd == 384
    assert config.dropout == 0.0
    assert config.bias == False
    assert config.norm_eps == 1e-6
    assert config.n_kv_head == 2

    # Check properties
    assert config.head_dim == 64  # 384 / 6
    assert config.n_rep == 3  # 6 / 2

    print("✓ LLaMA_0_1BConfig test passed")


def test_estimate_llama_params():
    """Test parameter estimation for LLaMA models."""
    config = LLaMA_0_1BConfig()
    params = estimate_llama_params(config)

    # Should be roughly 25-30M parameters
    assert 20_000_000 < params < 35_000_000, f"Expected ~25M params, got {params:,}"

    print(
        f"✓ Parameter estimation test passed: {params:,} params ({params / 1e6:.1f}M)"
    )


def test_gqa_configurations():
    """Test various GQA configurations are valid."""
    # Standard MHA (n_kv_head = n_head)
    config_mha = LLaMAConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=8,
        n_embd=512,
        dropout=0.0,
        n_kv_head=8,
    )
    assert config_mha.n_rep == 1
    assert config_mha.kv_cache_ratio == 1.0

    # GQA with 4:1 ratio
    config_gqa4 = LLaMAConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=8,
        n_embd=512,
        dropout=0.0,
        n_kv_head=2,
    )
    assert config_gqa4.n_rep == 4
    assert config_gqa4.kv_cache_ratio == 0.25

    # MQA (n_kv_head = 1)
    config_mqa = LLaMAConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=8,
        n_embd=512,
        dropout=0.0,
        n_kv_head=1,
    )
    assert config_mqa.n_rep == 8
    assert config_mqa.kv_cache_ratio == 0.125

    print("✓ GQA configurations test passed")


def run_tests():
    """Run all tests."""
    print("\n" + "=" * 50)
    print("Running LLaMAConfig Tests")
    print("=" * 50 + "\n")

    test_llama_config_creation()
    test_llama_config_defaults()
    test_llama_config_validation()
    test_llama_config_properties()
    test_llama_0_1b_config()
    test_estimate_llama_params()
    test_gqa_configurations()

    print("\n" + "=" * 50)
    print("All tests passed! ✓")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    run_tests()
