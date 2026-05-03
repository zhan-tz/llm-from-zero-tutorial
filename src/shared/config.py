"""
Configuration for GPT-2 Models
============================

Defines configurations for different model sizes.
Extends chapter3 config with GPT2-0_1B configuration.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class GPTConfig:
    """GPT model configuration."""

    vocab_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embd: int
    dropout: float
    bias: bool


@dataclass
class GPT2_0_1BConfig(GPTConfig):
    """GPT-2 0.1B model configuration (scaled down from GPT-2 Small).

    Scaling approach: Proportional scaling from GPT-2 Small (12 layers, 768 dim).

    Parameters (estimated):
        - Embedding: vocab_size * n_embd = 50304 * 384 ≈ 19.3M
        - Attention (per layer): 4 * n_embd * n_embd = 4 * 384 * 384 ≈ 0.59M
        - MLP (per layer): 2 * n_embd * n_inner + n_embd * n_embd ≈ 0.59M
        - Total (6 layers): 6 * (0.59 + 0.59) ≈ 7.1M
    """

    vocab_size: int = 50304
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = True


def estimate_params(config: GPTConfig) -> int:
    """
    Estimate total number of parameters for a GPT model.

    Args:
        config: GPT configuration

    Returns:
        Total parameter count

    Formula:
        - Embedding: vocab_size * n_embd
        - Attention (per layer): 4 * n_embd * n_embd
        - MLP (per layer): 2 * n_embd * n_inner + n_embd * n_embd
        - Total: embedding + n_layers * (attention + mlp)
    """
    vocab_size = config.vocab_size
    n_embd = config.n_embd
    n_layer = config.n_layer
    n_head = config.n_head
    n_inner = 4 * n_embd  # Default for MLP

    embedding_params = vocab_size * n_embd

    # Attention parameters per layer
    attn_params = 4 * n_embd * n_embd

    # MLP parameters per layer
    mlp_params = 2 * n_embd * n_inner + n_embd * n_embd

    total_params = embedding_params + n_layer * (attn_params + mlp_params)

    return total_params


def get_config(model_type: str = "gpt2-small") -> GPTConfig:
    """
    Get configuration for a specific model type.

    Args:
        model_type: One of 'gpt2-small', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'

    Returns:
        GPTConfig instance

    Raises:
        ValueError if model_type is unknown
    """
    configs = {
        "gpt2-small": GPT2_0_1BConfig(),
    }

    if model_type not in configs:
        raise ValueError(
            f"Unknown model type: {model_type}. Choose from {list(configs.keys())}"
        )

    return configs[model_type]


def get_config(model_type: str = "gpt2-small") -> GPTConfig:
    """
    Get configuration for a specific model type.

    Args:
        model_type: One of 'gpt2-small', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'

    Returns:
        GPTConfig instance

    Raises:
        ValueError if model_type is unknown
    """
    configs = {
        "gpt2-small": GPT2_0_1BConfig(),
    }

    if model_type not in configs:
        raise ValueError(
            f"Unknown model type: {model_type}. Choose from {list(configs.keys())}"
        )

    return configs[model_type]


if __name__ == "__main__":
    # Test configurations
    for model_type in ["gpt2-small"]:
        config = get_config(model_type)
        params = estimate_params(config)
        print(f"\n{model_type}:")
        print(f"  Layers: {config.n_layer}")
        print(f"  Heads: {config.n_head}")
        print(f" Embedding dim: {config.n_embd}")
        print(f" Estimated params: {params:,} ({params / 1e6:.1f}M)")
