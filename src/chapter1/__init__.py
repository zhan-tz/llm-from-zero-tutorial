"""Chapter 1: Toy Model Implementation."""

try:
    from .attention import CausalSelfAttention
    from .mlp import MLP
    from .block import Block
    from .gpt import GPT
except ImportError:
    from attention import CausalSelfAttention
    from mlp import MLP
    from block import Block
    from gpt import GPT

__all__ = ["CausalSelfAttention", "MLP", "Block", "GPT"]
