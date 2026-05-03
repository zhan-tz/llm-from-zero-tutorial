"""
MoE (Mixture of Experts) Module
===============================

Complete MoE language model implementation with sparse expert routing.

Components:
- MoE: Main MoE language model
- MoEAttention: Attention with RoPE and GQA
- MoETransformerBlock: Transformer block with MoE layer
- create_moe_0_1b: Factory function for MoE 0.1B model
"""

from .moe import MoE, MoEAttention, MoETransformerBlock, create_moe_0_1b

__all__ = [
    "MoE",
    "MoEAttention",
    "MoETransformerBlock",
    "create_moe_0_1b",
]
