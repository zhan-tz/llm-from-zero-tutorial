"""
LLaMA Model Module
==================

Exports LLaMA model and factory function.
Also exports LLaMA with MLA hybrid model.
"""

from .llama import LLaMA, LLaMABlock, LLaMAAttention, create_llama_0_1b
from .llama_mla import (
    LLaMAWithMLA,
    LLaMAWithMLAConfig,
    LLaMAWithMLA_0_1BConfig,
    create_llama_with_mla_0_1b,
    estimate_llama_mla_params,
)

__all__ = [
    # Standard LLaMA
    "LLaMA",
    "LLaMABlock",
    "LLaMAAttention",
    "create_llama_0_1b",
    # LLaMA with MLA hybrid
    "LLaMAWithMLA",
    "LLaMAWithMLAConfig",
    "LLaMAWithMLA_0_1BConfig",
    "create_llama_with_mla_0_1b",
    "estimate_llama_mla_params",
]
