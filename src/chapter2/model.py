"""
12M Parameter GPT Model
===================

Simplified model that imports from shared components.
"""

import torch
import torch.nn as nn

from code.shared.attention import CausalSelfAttention
from code.shared.mlp import MLP
from code.shared.block import Block


class GPT(nn.Module):
    """
    GPT model using shared components.

    Args:
        vocab_size: Size of vocabulary
        block_size: Maximum sequence length
        n_layer: Number of transformer blocks
        n_head: Number of attention heads
        n_embd: Embedding dimension
    """

    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, dropout=0.0):
        super().__init__()

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        self.drop = nn.Dropout(dropout)

    def forward(self, idx):
        """
        Forward pass.

        Args:
            idx: Input token indices of shape (batch, seq_len)

        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        batch, seq_len = idx.shape

        tok_emb = self.wte(idx)
        pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)

        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits
