"""
Engram Configuration
==================

Configuration classes for Engram (conditional memory) models.
Extends LLaMAConfig with Engram-specific parameters for N-gram hashing and memory lookup.
"""

from dataclasses import dataclass, field
from typing import List

from .llama_config import LLaMAConfig


@dataclass
class EngramConfig(LLaMAConfig):
    """Engram model configuration.

    Engram adds conditional memory through N-gram hashing and lookup tables.
    Extends LLaMAConfig with Engram-specific parameters:
    - ngram_size: maximum N-gram size to extract (default 3 = 2-grams and 3-grams)
    - n_head_per_ngram: number of hash heads per N-gram order (default 8)
    - n_embed_per_head: embedding dimension per hash head (default 64)
    - engram_layer_ids: layer indices that use Engram memory (default [1, 4])
    - memory_table_size: size of each hash table (default 10000)

    Engram uses:
    - N-gram extraction (2-gram and 3-gram)
    - Multi-head hashing (K=8 heads per N-gram)
    - Context-aware gating with RMSNorm
    - Simplified modulo hash (not XOR multiplicative)

    Parameter Constraints:
    - ngram_size >= 2
    - n_head_per_ngram > 0
    - n_embed_per_head > 0
    - All engram_layer_ids in range [0, n_layer)
    """

    # Engram-specific parameters
    ngram_size: int = 3  # Maximum N-gram size (extract 2-gram and 3-gram)
    n_head_per_ngram: int = 8  # Number of hash heads per N-gram order
    n_embed_per_head: int = 64  # Embedding dimension per hash head
    engram_layer_ids: List[int] = field(
        default_factory=lambda: [1, 4]
    )  # Layers with Engram
    memory_table_size: int = 10000  # Size of each hash table

    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate()

    def _validate(self):
        """Validate Engram configuration parameters."""

        # Validate parent LLaMAConfig parameters
        # (already validated by LLaMAConfig._validate())

        # Validate ngram_size
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size ({self.ngram_size}) must be >= 2")

        # Validate n_head_per_ngram
        if self.n_head_per_ngram <= 0:
            raise ValueError(f"n_head_per_ngram ({self.n_head_per_ngram}) must be > 0")

        # Validate n_embed_per_head
        if self.n_embed_per_head <= 0:
            raise ValueError(f"n_embed_per_head ({self.n_embed_per_head}) must be > 0")

        # Validate memory_table_size
        if self.memory_table_size <= 0:
            raise ValueError(
                f"memory_table_size ({self.memory_table_size}) must be > 0"
            )

        # Validate engram_layer_ids
        if not self.engram_layer_ids:
            raise ValueError("engram_layer_ids cannot be empty")

        for layer_id in self.engram_layer_ids:
            if layer_id < 0 or layer_id >= self.n_layer:
                raise ValueError(
                    f"engram_layer_ids contains invalid layer_id {layer_id}, "
                    f"must be in [0, {self.n_layer})"
                )

        # Check for duplicates in engram_layer_ids
        if len(self.engram_layer_ids) != len(set(self.engram_layer_ids)):
            raise ValueError("engram_layer_ids contains duplicates")

    @property
    def ngram_orders(self) -> int:
        """Number of N-gram orders (e.g., ngram_size=3 gives 2 orders: 2-gram, 3-gram)."""
        return self.ngram_size - 1

    @property
    def total_memory_dim(self) -> int:
        """Total memory dimension (sum of all N-gram orders and heads)."""
        return self.ngram_orders * self.n_head_per_ngram * self.n_embed_per_head

    @property
    def engram_table_params(self) -> int:
        """Number of parameters in all Engram hash tables."""
        num_tables = len(self.engram_layer_ids)
        return (
            num_tables
            * self.ngram_orders
            * self.n_head_per_ngram
            * self.memory_table_size
            * self.n_embed_per_head
        )


@dataclass
class Engram_0_1BConfig(EngramConfig):
    """Engram 0.1B model configuration (scaled for demo).

    Scaling approach: Uses LLaMA-0_1B dimensions (~21.7M base params)
    plus Engram memory tables (~20-30M additional params).

    Parameters (estimated):
        - Base LLaMA (6 layers): ~21.7M
        - Engram tables (2 layers): 2 * 2 * 8 * 10000 * 64 ≈ 20.5M
        - Total: ~42M

    Engram-specific settings:
        - ngram_size: 3 (extract 2-gram and 3-gram)
        - n_head_per_ngram: 8 (multi-head hashing)
        - n_embed_per_head: 64 (memory dimension per head)
        - engram_layer_ids: [1, 4] (layers 2 and 5 use Engram)
        - memory_table_size: 10000 (hash table size)
    """

    # LLaMA-specific parameters
    vocab_size: int = 32000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    n_kv_head: int = 2  # GQA with 3:1 ratio
    norm_eps: float = 1e-6
    bias: bool = False
    dropout: float = 0.0


def estimate_engram_params(config: EngramConfig) -> int:
    """
    Estimate total number of parameters for an Engram model.

    Args:
        config: Engram configuration

    Returns:
        Total parameter count

    Formula:
        - Embedding: vocab_size * n_embd
        - Transformer layers (n_layer):
            - For engram layers: EngramBlock (less params, reuses Engram tables)
            - For regular layers: standard LLaMA block
        - Engram memory tables: len(engram_layer_ids) * ngram_orders *
          n_head_per_ngram * memory_table_size * n_embed_per_head
        - Output norm: n_embd
        - LM head: vocab_size * n_embd (tied with embedding)

    Note: LM head weight is tied with embedding, so only counted once.
    """
    # Base parameters (same as LLaMA)
    # Embedding layer
    params = config.vocab_size * config.n_embd

    # Output layer norm
    params += config.n_embd

    # Transformer layers
    # Each layer has:
    #   - Q, K, V, O projections (GQA: n_rep KV heads)
    #   - MLP (SwiGLU): 3 * n_embd * n_inner (n_inner = 4 * n_embd for LLaMA)
    #   - Layer norms (Pre-LN): 2 * n_embd (RMSNorm uses 1 param)
    n_inner = 4 * config.n_embd  # LLaMA uses 4x hidden dimension

    # Attention parameters
    # Q, K, V, O: n_embd * (n_head * head_dim + 2 * n_kv_head * head_dim + n_embd)
    head_dim = config.n_embd // config.n_head
    attn_params_per_layer = (
        config.n_embd * (config.n_head * head_dim)  # Q
        + config.n_embd * (2 * config.n_kv_head * head_dim)  # K, V (GQA)
        + config.n_embd * config.n_embd  # O
    )

    # MLP parameters (SwiGLU)
    mlp_params_per_layer = (
        config.n_embd * n_inner  # gate projection
        + config.n_embd * n_inner  # up projection
        + n_inner * config.n_embd  # down projection
    )

    # Layer norms (Pre-LN: before attn and mlp)
    norm_params_per_layer = 2 * config.n_embd  # 2 RMSNorm layers per block

    # Regular layers (no Engram)
    regular_layer_count = config.n_layer - len(config.engram_layer_ids)
    params += regular_layer_count * (
        attn_params_per_layer + mlp_params_per_layer + norm_params_per_layer
    )

    # Engram layers (with EngramBlock)
    # EngramBlock replaces standard attention with Engram memory lookup
    # Simplified: same parameters as regular layer, plus fusion layer
    engram_layer_count = len(config.engram_layer_ids)
    # Fusion layer: combines hidden + memory -> hidden
    fusion_params = config.n_embd * (config.n_embd + config.total_memory_dim)
    params += engram_layer_count * (
        attn_params_per_layer
        + mlp_params_per_layer
        + norm_params_per_layer
        + fusion_params
    )

    # Engram memory tables (shared across layers)
    params += config.engram_table_params

    return params
