"""
Part 5: MLA (Multi-head Latent Attention) Model

This module implements the MLA language model with KV cache compression
from DeepSeek V2/V3 architecture.

Key Components:
- MLAModel: Complete language model with MLA blocks
- create_mla_0_1b: Factory function for 0.1B parameter model

Features:
- 80%+ KV cache memory reduction
- SwiGLU MLP
- RMSNorm normalization
- Weight tying (lm_head shares weights with embeddings)
"""

from src.part5_mla.mla import MLAModel, create_mla_0_1b

__all__ = [
    "MLAModel",
    "create_mla_0_1b",
]
