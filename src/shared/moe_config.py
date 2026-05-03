"""
MoE Configuration
================

Configuration classes for Mixture of Experts (MoE) models.
Extends LLaMAConfig with MoE-specific parameters.
"""

from dataclasses import dataclass
from typing import Optional

from .llama_config import LLaMAConfig


@dataclass
class MoEConfig(LLaMAConfig):
    """Mixture of Experts (MoE) model configuration.

    Extends LLaMAConfig with MoE-specific parameters:
    - n_experts: number of expert networks (default 8)
    - top_k: number of experts to route each token to (default 2)
    - expert_hidden_dim: hidden dimension for each expert (default n_embd * 2)
    - use_aux_loss: whether to use auxiliary load balancing loss (default True)

    MoE Architecture:
    - Replaces dense MLP with sparse MoE layer
    - Each token is routed to top_k experts
    - Expert outputs are weighted by routing probabilities
    - Auxiliary loss encourages balanced expert utilization

    Parameter Constraints:
    - n_embd % n_head == 0 (inherited from LLaMAConfig)
    - n_head % n_kv_head == 0 (inherited from LLaMAConfig)
    - expert_hidden_dim % n_embd == 0 (for efficient expert computation)
    - top_k <= n_experts (cannot route to more experts than exist)

    References:
    - Switch Transformer (Fedus et al., 2021)
    - DeepSeek MoE (DeepSeek-AI, 2024)
    """

    # MoE-specific parameters
    n_experts: int = 8  # Number of expert networks
    top_k: int = 2  # Number of experts to route each token to
    expert_hidden_dim: Optional[int] = (
        None  # Hidden dim for each expert (default: n_embd * 2)
    )
    use_aux_loss: bool = True  # Use auxiliary load balancing loss

    def __post_init__(self):
        """Set defaults and validate configuration after initialization."""
        # Set default expert_hidden_dim based on n_embd
        if self.expert_hidden_dim is None:
            object.__setattr__(self, "expert_hidden_dim", self.n_embd * 2)

        # Call parent validation
        super().__post_init__()

        # Validate MoE-specific parameters
        self._validate_moe()

    def _validate_moe(self):
        """Validate MoE-specific configuration parameters."""
        # Check n_experts is positive
        if self.n_experts <= 0:
            raise ValueError(f"n_experts ({self.n_experts}) must be positive")

        # Check top_k is positive
        if self.top_k <= 0:
            raise ValueError(f"top_k ({self.top_k}) must be positive")

        # Check top_k <= n_experts
        if self.top_k > self.n_experts:
            raise ValueError(
                f"top_k ({self.top_k}) cannot be greater than n_experts ({self.n_experts})"
            )

        # Check expert_hidden_dim divides n_embd evenly
        # By this point, expert_hidden_dim is guaranteed to be set (see __post_init__)
        assert self.expert_hidden_dim is not None
        if self.expert_hidden_dim % self.n_embd != 0:
            raise ValueError(
                f"expert_hidden_dim ({self.expert_hidden_dim}) must be divisible by n_embd ({self.n_embd})"
            )

    @property
    def expert_hidden_mult(self) -> int:
        assert self.expert_hidden_dim is not None
        return self.expert_hidden_dim // self.n_embd

    @property
    def routing_capacity(self) -> float:
        """Routing capacity factor (fraction of experts each token uses)."""
        return self.top_k / self.n_experts


@dataclass
class MoE_0_1BConfig(MoEConfig):
    """MoE 0.1B model configuration.

    Based on LLaMA_0_1BConfig with MoE-specific settings.

    Parameters:
        - Same as LLaMA_0_1BConfig plus MoE parameters
        - n_experts: 8 experts
        - top_k: 2 (each token uses 2 experts)
        - expert_hidden_dim: 768 (2x n_embd)
    """

    # Inherit all LLaMA_0_1BConfig defaults
    vocab_size: int = 32000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False
    norm_eps: float = 1e-6
    n_kv_head: int = 2

    # MoE defaults
    n_experts: int = 8
    top_k: int = 2
    use_aux_loss: bool = True


def estimate_moe_params(config: MoEConfig) -> int:
    """
    Estimate total number of parameters for a MoE model.

    Args:
        config: MoE configuration

    Returns:
        Total parameter count

    Formula (MoE-style):
        - Embedding: vocab_size * n_embd
        - Attention (per layer): same as LLaMA
        - MoE layer (per layer): n_experts * 3 * n_embd * expert_hidden_dim
        - Router (per layer): n_embd * n_experts
        - RMSNorm: 2 * n_embd per layer
    """
    vocab_size = config.vocab_size
    n_embd = config.n_embd
    n_layer = config.n_layer
    n_head = config.n_head
    n_kv_head = config.n_kv_head
    head_dim = config.head_dim
    n_experts = config.n_experts
    expert_hidden_dim = config.expert_hidden_dim
    assert expert_hidden_dim is not None

    # Embedding parameters
    embedding_params = vocab_size * n_embd

    # Attention parameters per layer (same as LLaMA)
    attn_params = (
        n_embd * n_embd  # Q projection
        + n_embd * (n_kv_head * head_dim)  # K projection
        + n_embd * (n_kv_head * head_dim)  # V projection
        + n_embd * n_embd  # O projection
    )

    # MoE parameters per layer
    # Each expert: 3 * n_embd * expert_hidden_dim (gate, up, down)
    # Router: n_embd * n_experts
    moe_params = n_experts * 3 * n_embd * expert_hidden_dim
    router_params = n_embd * n_experts

    # RMSNorm parameters per layer (2 norms: attention and MoE)
    norm_params = 2 * n_embd

    # Final layer norm
    final_norm_params = n_embd

    total_params = (
        embedding_params
        + n_layer * (attn_params + moe_params + router_params + norm_params)
        + final_norm_params
    )

    return total_params


# ============================================================================
# Tests
# ============================================================================


def test_moe_config_creation():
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

    # Check inherited LLaMA parameters
    assert config.vocab_size == 32000
    assert config.block_size == 256
    assert config.n_layer == 6
    assert config.n_head == 6
    assert config.n_embd == 384
    assert config.norm_eps == 1e-6
    assert config.n_kv_head == 2

    # Check MoE-specific parameters
    assert config.n_experts == 8
    assert config.top_k == 2
    assert config.expert_hidden_dim == 768
    assert config.use_aux_loss == True

    print("✓ MoEConfig creation test passed")


def test_moe_config_defaults():
    """Test that MoEConfig has correct default values."""
    config = MoEConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        dropout=0.1,
    )

    # Check LLaMA defaults (inherited)
    assert config.norm_eps == 1e-6
    assert config.n_kv_head == 1
    assert config.bias == False

    # Check MoE defaults
    assert config.n_experts == 8, f"Expected n_experts=8, got {config.n_experts}"
    assert config.top_k == 2, f"Expected top_k=2, got {config.top_k}"
    assert config.expert_hidden_dim == 512, (
        f"Expected expert_hidden_dim=512 (2*256), got {config.expert_hidden_dim}"
    )
    assert config.use_aux_loss == True, (
        f"Expected use_aux_loss=True, got {config.use_aux_loss}"
    )

    print("✓ MoEConfig defaults test passed")


def test_moe_config_validation():
    """Test that MoEConfig validates parameters correctly."""
    # Test negative n_experts
    try:
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,
            dropout=0.0,
            n_experts=-1,
        )
        assert False, "Should have raised ValueError for negative n_experts"
    except ValueError as e:
        assert "n_experts" in str(e)
        print("✓ n_experts validation test passed")

    # Test negative top_k
    try:
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,
            dropout=0.0,
            top_k=-1,
        )
        assert False, "Should have raised ValueError for negative top_k"
    except ValueError as e:
        assert "top_k" in str(e)
        print("✓ top_k validation test passed")

    # Test top_k > n_experts
    try:
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,
            dropout=0.0,
            n_experts=4,
            top_k=8,
        )
        assert False, "Should have raised ValueError for top_k > n_experts"
    except ValueError as e:
        assert "top_k" in str(e) and "n_experts" in str(e)
        print("✓ top_k > n_experts validation test passed")

    # Test expert_hidden_dim not divisible by n_embd
    try:
        config = MoEConfig(
            vocab_size=1000,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=256,
            dropout=0.0,
            expert_hidden_dim=500,  # 500 % 256 != 0
        )
        assert False, (
            "Should have raised ValueError for expert_hidden_dim not dividing n_embd"
        )
    except ValueError as e:
        assert "expert_hidden_dim" in str(e) and "n_embd" in str(e)
        print("✓ expert_hidden_dim validation test passed")


def test_moe_config_properties():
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
    assert config.expert_hidden_mult == 2, (
        f"Expected expert_hidden_mult=2, got {config.expert_hidden_mult}"
    )
    assert config.routing_capacity == 0.25, (
        f"Expected routing_capacity=0.25, got {config.routing_capacity}"
    )

    print("✓ MoEConfig properties test passed")


def test_moe_0_1b_config():
    """Test MoE_0_1BConfig default configuration."""
    config = MoE_0_1BConfig()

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

    # Check MoE values
    assert config.n_experts == 8
    assert config.top_k == 2
    assert config.expert_hidden_dim == 768
    assert config.use_aux_loss == True

    # Check properties
    assert config.head_dim == 64
    assert config.n_rep == 3
    assert config.expert_hidden_mult == 2
    assert config.routing_capacity == 0.25

    print("✓ MoE_0_1BConfig test passed")


def test_estimate_moe_params():
    """Test parameter estimation for MoE models."""
    config = MoE_0_1BConfig()
    params = estimate_moe_params(config)

    # MoE has more params than dense model due to expert parameters
    # 8 experts * 3 * 384 * 768 = 7,077,888 params per layer for experts
    # Plus router: 384 * 8 = 3,072 params per layer
    # Total should be significantly more than dense LLaMA (~21.7M)
    assert params > 20_000_000, f"Expected >20M params, got {params:,}"

    print(
        f"✓ Parameter estimation test passed: {params:,} params ({params / 1e6:.1f}M)"
    )


def test_various_moe_configurations():
    """Test various MoE configurations are valid."""
    # Small MoE (4 experts, top-1)
    config_small = MoEConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        dropout=0.0,
        n_experts=4,
        top_k=1,
    )
    assert config_small.routing_capacity == 0.25
    print("✓ Small MoE config test passed")

    # Large MoE (64 experts, top-8)
    config_large = MoEConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        dropout=0.0,
        n_experts=64,
        top_k=8,
    )
    assert config_large.routing_capacity == 0.125
    print("✓ Large MoE config test passed")

    # Dense MoE (top_k = n_experts, all experts used)
    config_dense = MoEConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        dropout=0.0,
        n_experts=4,
        top_k=4,
    )
    assert config_dense.routing_capacity == 1.0
    print("✓ Dense MoE config test passed")

    # Switch Transformer style (top-1 routing)
    config_switch = MoEConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        dropout=0.0,
        n_experts=8,
        top_k=1,
    )
    assert config_switch.top_k == 1
    assert config_switch.routing_capacity == 0.125
    print("✓ Switch-style MoE config test passed")


def test_moe_without_aux_loss():
    """Test MoE configuration without auxiliary loss."""
    config = MoEConfig(
        vocab_size=1000,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        dropout=0.0,
        n_experts=8,
        top_k=2,
        use_aux_loss=False,
    )

    assert config.use_aux_loss == False
    print("✓ MoE without aux_loss test passed")


def run_tests():
    """Run all tests."""
    print("\n" + "=" * 50)
    print("Running MoEConfig Tests")
    print("=" * 50 + "\n")

    test_moe_config_creation()
    test_moe_config_defaults()
    test_moe_config_validation()
    test_moe_config_properties()
    test_moe_0_1b_config()
    test_estimate_moe_params()
    test_various_moe_configurations()
    test_moe_without_aux_loss()

    print("\n" + "=" * 50)
    print("All tests passed! ✓")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    run_tests()
