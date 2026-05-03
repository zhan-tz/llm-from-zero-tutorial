"""
Simple Standard Block for Engram Model (simplified version)
"""

import torch
import torch.nn as nn
from src.shared.rmsnorm import RMSNorm
from src.shared.attention import CausalSelfAttention
from src.shared.mlp import MLP


class SimpleStandardBlock(nn.Module):
    """Simplified standard transformer block for testing."""

    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head

        self.ln1 = RMSNorm(n_embd, epsilon=1e-6)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = RMSNorm(n_embd, epsilon=1e-6)
        self.mlp = MLP(n_embd, 4 * n_embd, dropout)

    def forward(self, x):
        x = self.ln1(x)
        x = self.attn(x)
        x = self.ln2(x)
        x = self.mlp(x)
        return x
