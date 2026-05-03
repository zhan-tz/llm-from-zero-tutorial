"""
Transformer Block Module
=======================

Transformer block with causal self-attention and MLP.
Uses Pre-LN architecture for stable training.
"""

import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .mlp import MLP


class Block(nn.Module):
    """
    Transformer block with causal self-attention and MLP.

    Args:
        n_embd: Embedding dimension
        n_head: Number of attention heads
        n_inner: Hidden dimension for MLP (default: 4 * n_embd)
        dropout: Dropout probability (optional)
    """

    def __init__(self, n_embd, n_head, n_inner=None, dropout=0.0):
        super().__init__()

        if n_inner is None:
            n_inner = 4 * n_embd

        self.n_embd = n_embd
        self.n_head = n_head
        self.n_inner = n_inner

        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, n_inner, dropout)

    def forward(self, x):
        """
        Forward pass of transformer block.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            Output tensor of shape (batch, seq_len, n_embd)

        Note:
            Uses Pre-LN architecture with residual connections.
        """
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ========== TEST & VALIDATION ==========


def test_block():
    """Test Block module with random input."""
    print("Testing Block...")

    n_embd = 128
    n_head = 4
    n_inner = 4 * n_embd
    batch_size = 2
    seq_len = 16

    # Create module
    block = Block(n_embd, n_head)

    # Random input
    x = torch.randn(batch_size, seq_len, n_embd)

    # Forward pass
    output = block(x)

    # Check output shape
    assert output.shape == (batch_size, seq_len, n_embd), (
        f"Expected shape {(batch_size, seq_len, n_embd)}, got {output.shape}"
    )
    print(f"Output shape correct: {output.shape}")

    # Verify residual connection
    assert not torch.allclose(output, x), "Residual connection not working!"

    print("All tests passed!")


if __name__ == "__main__":
    test_block()
