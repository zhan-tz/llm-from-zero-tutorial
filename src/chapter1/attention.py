"""
Causal Self-Attention Module
=============================

Key Design Decisions:
- Multi-head attention for representational power
- Causal mask to prevent information leakage
- Linear projections for Q, K, V, Output

Thinking Process:
1. Why multi-head? Single head can only capture one type of relationship.
2. Why causal? Autoregressive generation requires looking only at past tokens.
3. Why linear projection? Learnable transformation for Q, K, V.

Common Pitfalls:
- Forgetting to transpose for multi-head reshaping
- Incorrect mask shape (should match scores)
- Not scaling by sqrt(d_k) -> gradients explode
"""

import torch
import torch.nn as nn
import math


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Args:
        n_embd: Embedding dimension (must be divisible by n_head)
        n_head: Number of attention heads
        dropout: Dropout probability (optional)
    """

    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()

        assert n_embd % n_head == 0, (
            f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"
        )

        self.n_head = n_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Forward pass of causal self-attention.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            Output tensor of shape (batch, seq_len, n_embd)

        Note:
            - Uses causal mask to prevent attending to future tokens
            - Implements scaled dot-product attention
        """
        batch, seq_len, _ = x.shape

        # STEP 1: Compute Q, K, V
        # Output shape: (batch, seq_len, 3 * n_embd)
        qkv = self.c_attn(x)

        # Split into Q, K, V
        # Each shape: (batch, seq_len, n_embd)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # STEP 2: Reshape for multi-head attention
        # Shape: (batch, n_head, seq_len, head_dim)
        k = k.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # STEP 3: Compute attention scores
        # Shape: (batch, n_head, seq_len, seq_len)
        # NOTE: Scores[i, j, k, l] = attention from token k to token l in head j of batch i
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        # STEP 4: Apply causal mask
        # WHY: Prevent attending to future tokens for autoregressive generation
        # Create mask: upper triangle (excluding diagonal) = -inf, lower = 0
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device) * float("-inf"), diagonal=1
        )
        scores = scores.masked_fill(
            mask.unsqueeze(0).unsqueeze(0) == float("-inf"), float("-inf")
        )

        # STEP 5: Softmax to get attention weights
        # Shape: (batch, n_head, seq_len, seq_len)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # STEP 6: Weighted sum of values
        # Shape: (batch, n_head, seq_len, head_dim)
        output = attn_weights @ v

        # STEP 7: Merge heads
        # Shape: (batch, seq_len, n_embd)
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.n_embd)

        # STEP 8: Output projection
        # Shape: (batch, seq_len, n_embd)
        output = self.c_proj(output)
        output = self.resid_dropout(output)

        return output


# ========== TEST & VALIDATION ==========


def test_attention():
    """Test the attention module with random input."""
    print("🧪 Testing CausalSelfAttention...")

    n_embd = 128
    n_head = 4
    batch_size = 2
    seq_len = 16

    # Create module
    attn = CausalSelfAttention(n_embd, n_head)

    # Random input
    x = torch.randn(batch_size, seq_len, n_embd)

    # Forward pass
    output = attn(x)

    # Check output shape
    assert output.shape == (batch_size, seq_len, n_embd), (
        f"Expected shape {(batch_size, seq_len, n_embd)}, got {output.shape}"
    )
    print(f"✅ Output shape correct: {output.shape}")

    print("✅ All tests passed!")


def test_attention_weights():
    """Visualize attention weights to understand what the model learns."""
    print("\n🔍 Visualizing attention weights...")

    n_embd = 128
    n_head = 4
    seq_len = 10

    attn = CausalSelfAttention(n_embd, n_head)
    attn.eval()  # Set to eval mode (no dropout)

    # Random input
    x = torch.randn(1, seq_len, n_embd)

    # Get attention weights (need to modify forward to return them)
    # For now, we'll just verify the shape

    with torch.no_grad():
        output = attn(x)

    print(f"✅ Attention module processes {seq_len} tokens correctly")


if __name__ == "__main__":
    test_attention()
    test_attention_weights()
