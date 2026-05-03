"""
Transformer Block Module
========================

Transformer block with causal self-attention and MLP.
Uses Pre-LN architecture for stable training.
"""

import torch
import torch.nn as nn

try:
    from .attention import CausalSelfAttention
    from .mlp import MLP
except ImportError:
    from attention import CausalSelfAttention
    from mlp import MLP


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

        self.n_embd = n_embd
        self.n_head = n_head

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


def test_block():
    """Test the block module with random input."""
    print("Testing Transformer Block...")

    n_embd = 128
    n_head = 4
    batch_size = 2
    seq_len = 16

    block = Block(n_embd, n_head)
    x = torch.randn(batch_size, seq_len, n_embd)
    output = block(x)

    assert output.shape == (batch_size, seq_len, n_embd), (
        f"Expected shape {(batch_size, seq_len, n_embd)}, got {output.shape}"
    )
    print(f"Output shape correct: {output.shape}")

    assert not torch.allclose(output, x), "Residual connection not working!"
    print("Residual connection verified")

    print("All tests passed!")


if __name__ == "__main__":
    test_block()
