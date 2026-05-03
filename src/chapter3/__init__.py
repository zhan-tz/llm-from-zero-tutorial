"""
Chapter 3: 0.1B GPT-2 Architecture
=================================

Implements the standard GPT-2 small (124M parameters) model.
"""

from .model import GPT, GPTConfig, create_gpt2_small
from .config import get_config

__all__ = ["GPT", "GPTConfig", "create_gpt2_small", "get_config"]
