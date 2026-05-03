"""
Configuration for GPT-2 Models
==============================

Defines configurations for different model sizes.
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    """GPT model configuration."""

    vocab_size: int = 50304
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self):
        """Validate configuration."""
        assert self.n_embd % self.n_head == 0, (
            f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
        )


def get_config(model_type: str = "gpt2-small") -> GPTConfig:
    """
    Get configuration for a specific model type.

    Args:
        model_type: One of 'gpt2-small', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'

    Returns:
        GPTConfig instance
    """
    configs = {
        "gpt2-small": GPTConfig(
            vocab_size=50304,
            block_size=1024,
            n_layer=12,
            n_head=12,
            n_embd=768,
        ),
        "gpt2-medium": GPTConfig(
            vocab_size=50304,
            block_size=1024,
            n_layer=24,
            n_head=16,
            n_embd=1024,
        ),
        "gpt2-large": GPTConfig(
            vocab_size=50304,
            block_size=1024,
            n_layer=36,
            n_head=20,
            n_embd=1280,
        ),
        "gpt2-xl": GPTConfig(
            vocab_size=50304,
            block_size=1024,
            n_layer=48,
            n_head=25,
            n_embd=1600,
        ),
    }

    if model_type not in configs:
        raise ValueError(
            f"Unknown model type: {model_type}. Choose from {list(configs.keys())}"
        )

    return configs[model_type]


if __name__ == "__main__":
    # Test configurations
    for model_type in ["gpt2-small", "gpt2-medium", "gpt2-large", "gpt2-xl"]:
        config = get_config(model_type)

        # Estimate parameters
        vocab_size = config.vocab_size
        n_embd = config.n_embd
        n_layer = config.n_layer
        n_inner = 4 * n_embd

        embedding_params = vocab_size * n_embd
        layer_params = 4 * n_embd * n_embd + 2 * n_embd * n_inner + n_inner
        total_params = embedding_params + n_layer * layer_params

        print(f"\n{model_type}:")
        print(f"  Layers: {config.n_layer}")
        print(f"  Heads: {config.n_head}")
        print(f"  Embedding dim: {config.n_embd}")
        print(f"  Estimated params: {total_params:,} ({total_params / 1e6:.1f}M)")
