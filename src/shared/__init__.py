"""
Shared Components Module
==================

Exports all shared LLM building blocks: attention, MLP, block, config, rope, rmsnorm, swiglu, gqa, mla, llama_config, router, expert, moe.
"""

from .attention import CausalSelfAttention
from .mlp import MLP
from .block import Block
from .config import GPTConfig, GPT2_0_1BConfig, estimate_params
from .rope import RotaryEmbedding, apply_rotary_embeddings
from .rmsnorm import RMSNorm
from .swiglu import SwiGLU
from .gqa import GroupedQueryAttention
from .mla import MultiHeadLatentAttention, MLP as MLPMlp
from .mla_block import MLABlock
from .llama_config import LLaMAConfig, LLaMA_0_1BConfig, estimate_llama_params
from .router import Router
from .expert import Expert
from .moe import MoEBlock
from .moe_config import MoEConfig, MoE_0_1BConfig, estimate_moe_params
from .engram_config import EngramConfig, Engram_0_1BConfig, estimate_engram_params
from .engram import (
    NgramHashMapping,
    MultiHeadEmbedding,
    ContextAwareGating,
    EngramBlock,
)
from .mla_config import MLAConfig, MLA_0_1BConfig, estimate_mla_params

__all__ = [
    "CausalSelfAttention",
    "MLP",
    "Block",
    "GPTConfig",
    "GPT2_0_1BConfig",
    "estimate_params",
    "RotaryEmbedding",
    "apply_rotary_embeddings",
    "RMSNorm",
    "SwiGLU",
    "GroupedQueryAttention",
    "MultiHeadLatentAttention",
    "MLPMLp",
    "MLABlock",
    "LLaMAConfig",
    "LLaMA_0_1BConfig",
    "estimate_llama_params",
    "Router",
    "Expert",
    "MoEBlock",
    "MoEConfig",
    "MoE_0_1BConfig",
    "estimate_moe_params",
    "MLAConfig",
    "MLA_0_1BConfig",
    "estimate_mla_params",
    "EngramConfig",
    "Engram_0_1BConfig",
    "estimate_engram_params",
    "NgramHashMapping",
    "MultiHeadEmbedding",
    "ContextAwareGating",
    "EngramBlock",
]

__version__ = "0.1.0"
