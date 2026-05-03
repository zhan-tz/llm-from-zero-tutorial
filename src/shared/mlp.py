"""
MLP (Multi-Layer Perceptron) Module
===================================

Standard two-layer feed-forward network with GELU activation.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Two-layer feed-forward network with GELU activation.

    Args:
        n_embd: Embedding dimension
        n_inner: Hidden dimension (typically 4 * n_embd)
        dropout: Dropout probability (optional)
    """

    def __init__(self, n_embd, n_inner=None, dropout=0.0):
        super().__init__()

        if n_inner is None:
            n_inner = 4 * n_embd

        self.n_embd = n_embd
        self.n_inner = n_inner

        self.c_fc = nn.Linear(n_embd, n_inner, bias=True)
        self.act = nn.GELU()
        self.c_proj = nn.Linear(n_inner, n_embd, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Forward pass of MLP.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            Output tensor of shape (batch, seq_len, n_embd)
        """
        hidden = self.c_fc(x)
        hidden = self.act(hidden)
        output = self.c_proj(hidden)
        output = self.dropout(output)
        return output


# ========== TEST & VALIDATION ==========


def test_mlp():
    """Test MLP module with random input."""
    print("Testing MLP...")

    n_embd = 128
    n_inner = 4 * n_embd
    batch_size = 2
    seq_len = 16

    # Create module
    mlp = MLP(n_embd, n_inner)

    # Random input
    x = torch.randn(batch_size, seq_len, n_embd)

    # Forward pass
    output = mlp(x)

    # Check output shape
    assert output.shape == (batch_size, seq_len, n_embd), (
        f"Expected shape {(batch_size, seq_len, n_embd)}, got {output.shape}"
    )
    print(f"Output shape correct: {output.shape}")

    print("All tests passed!")


if __name__ == "__main__":
    test_mlp()
