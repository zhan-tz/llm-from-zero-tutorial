"""
GPT-2 Model Implementation (124M parameters)
===========================================

Uses shared components from code.shared module.
"""

import torch
import torch.nn as nn
import math
from typing import Optional

from code.shared.attention import CausalSelfAttention
from code.shared.mlp import MLP
from code.shared.block import Block
from code.shared.config import GPTConfig


class Block(nn.Module):
    """Transformer block using shared components."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config.n_embd, config.n_head, config.dropout)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config.n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """
    GPT-2 Language Model.

    Args:
        config: GPTConfig instance with model hyperparameters
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights using GPT-2 style."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        """
        Forward pass.

        Args:
            idx: Input token IDs of shape (batch, seq_len)
            targets: Target token IDs for loss calculation (optional)

        Returns:
            logits: Output logits of shape (batch, seq_len, vocab_size)
            loss: Cross-entropy loss if targets provided, else None
        """
        batch, seq_len = idx.size()
        assert seq_len <= self.config.block_size

        tok_emb = self.wte(idx)
        pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)

        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Generate text autoregressively."""
        for _ in range(max_new_tokens):
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]] = -float("inf")

            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def create_gpt2_small():
    """Create GPT-2 small model (124M parameters)."""
    from code.shared.config import get_config

    config = get_config("gpt2-small")
    return GPT(config)


def test_model():
    """Test GPT-2 small model."""
    print("Testing GPT-2 small model...")
    model = create_gpt2_small()

    batch_size = 2
    seq_len = 128
    idx = torch.randint(0, 50304, (batch_size, seq_len))

    logits, loss = model(idx)
    print(f"Output shape: {logits.shape}")

    model.eval()
    generated = model.generate(idx[:, :10], max_new_tokens=20, temperature=1.0)
    print(f"Generated shape: {generated.shape}")

    print("All tests passed!")
