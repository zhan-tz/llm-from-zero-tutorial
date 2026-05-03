"""
Rotary Position Embedding (RoPE)
================================

Key Design Decisions:
- Encodes position through rotation rather than addition
- Applies rotation to Q and K before attention computation
- Uses sin/cos with geometric progression for frequency bands

Thinking Process:
1. Why rotation? Absolute positions are added to embeddings, but rotation preserves
   relative position information naturally in the dot product.
2. Why sin/cos? Following the original transformer position encoding, but applied
   as rotation matrices to pairs of dimensions.
3. Why geometric progression? Lower dimensions get higher frequencies (fine-grained
   position), higher dimensions get lower frequencies (coarse position).

Common Pitfalls:
- Forgetting to handle the dimension pairing (head_dim must be even)
- Not precomputing cos/sin for efficiency
- Incorrect einsum indices for batched multi-head operations

Reference:
- RoFormer: Enhanced Transformer with Rotary Position Embedding
  https://arxiv.org/abs/2104.09864
- LLaMA: Open and Efficient Foundation Language Models
  https://arxiv.org/abs/2302.13971
"""

import torch
import torch.nn as nn
from typing import Tuple


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) module.

    Generates rotation matrices for encoding position information into
    query and key tensors in attention mechanisms.

    Args:
        dim: Dimension of the rotation (typically head_dim = n_embd // n_head)
        max_position_embeddings: Maximum sequence length supported
        base: Base for the geometric frequency progression (default: 10000)
    """

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
    ):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Compute inverse frequencies: 1 / (base^(2i/d)) for i in [0, d/2)
        # This creates geometric progression: theta_i = base^(-2i/d)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute cos/sin cache for all positions
        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len: int):
        """
        Precompute cos and sin values for all positions up to seq_len.

        Args:
            seq_len: Maximum sequence length to cache
        """
        # Position indices: [0, 1, 2, ..., seq_len-1]
        t = torch.arange(
            seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )

        # Outer product: positions x frequencies
        # Shape: (seq_len, dim/2)
        freqs = torch.outer(t, self.inv_freq)

        # Duplicate frequencies for paired dimensions
        # Shape: (seq_len, dim)
        # This allows us to apply rotation to pairs (x0,x1), (x2,x3), ...
        emb = torch.cat([freqs, freqs], dim=-1)

        # Cache cos and sin values
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get cos and sin values for positions [0, seq_len).

        Args:
            seq_len: Number of positions to return

        Returns:
            Tuple of (cos, sin) tensors, each of shape (seq_len, dim)
        """
        if seq_len > self.max_position_embeddings:
            # Extend cache if needed
            self._set_cos_sin_cache(seq_len)

        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate half the hidden dims of the input.

    Given input [..., x0, x1, x2, x3, ...], returns [..., -x1, x0, -x3, x2, ...]
    This is the rotation component needed for RoPE.

    Args:
        x: Input tensor of shape (..., dim)

    Returns:
        Rotated tensor of same shape
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_embeddings(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embeddings to query and key tensors.

    The rotation is applied as:
        rotated = x * cos(position) + rotate_half(x) * sin(position)

    Args:
        q: Query tensor of shape (batch, n_head, seq_len, head_dim)
        k: Key tensor of shape (batch, n_head, seq_len, head_dim)
        cos: Cosine values of shape (seq_len, head_dim)
        sin: Sine values of shape (seq_len, head_dim)

    Returns:
        Tuple of rotated (q, k) tensors with same shapes as input

    Note:
        - head_dim must be even for the rotation pairing
        - cos/sin are broadcast across batch and head dimensions
    """
    # Get sequence length and head dimension
    seq_len = q.shape[2]
    head_dim = q.shape[-1]

    assert head_dim % 2 == 0, f"head_dim ({head_dim}) must be even for RoPE"

    # Reshape cos/sin for broadcasting
    # From (seq_len, head_dim) to (1, seq_len, head_dim)
    cos = cos[:seq_len].unsqueeze(0)
    sin = sin[:seq_len].unsqueeze(0)

    # Apply rotation
    # q_rot = q * cos + rotate_half(q) * sin
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


# ========== TEST & VALIDATION ==========


def test_rope_basic():
    """Test basic RoPE functionality."""
    print("🧪 Testing RotaryEmbedding basic functionality...")

    dim = 64
    max_seq_len = 256
    batch_size = 2
    n_head = 4
    seq_len = 16

    # Create rotary embedding
    rope = RotaryEmbedding(dim, max_seq_len)

    # Get cos/sin
    cos, sin = rope(seq_len)

    # Check shapes
    assert cos.shape == (seq_len, dim), (
        f"Expected cos shape {(seq_len, dim)}, got {cos.shape}"
    )
    assert sin.shape == (seq_len, dim), (
        f"Expected sin shape {(seq_len, dim)}, got {sin.shape}"
    )
    print(f"✅ Cos/sin shapes correct: {cos.shape}")

    # Create dummy Q, K tensors
    q = torch.randn(batch_size, n_head, seq_len, dim)
    k = torch.randn(batch_size, n_head, seq_len, dim)

    # Apply rotary embeddings
    q_rot, k_rot = apply_rotary_embeddings(q, k, cos, sin)

    # Check output shapes
    assert q_rot.shape == q.shape, f"Q shape mismatch: {q_rot.shape} vs {q.shape}"
    assert k_rot.shape == k.shape, f"K shape mismatch: {k_rot.shape} vs {k.shape}"
    print(f"✅ Output shapes preserved: {q_rot.shape}")

    print("✅ Basic tests passed!")


def test_rope_norm_preservation():
    """Test that rotation preserves vector norms."""
    print("🧪 Testing norm preservation...")

    dim = 64
    seq_len = 32
    batch_size = 2
    n_head = 4

    rope = RotaryEmbedding(dim)
    cos, sin = rope(seq_len)

    # Create Q, K with known norms
    q = torch.randn(batch_size, n_head, seq_len, dim)
    k = torch.randn(batch_size, n_head, seq_len, dim)

    # Compute norms before rotation
    q_norm_before = torch.norm(q, dim=-1)
    k_norm_before = torch.norm(k, dim=-1)

    # Apply rotation
    q_rot, k_rot = apply_rotary_embeddings(q, k, cos, sin)

    # Compute norms after rotation
    q_norm_after = torch.norm(q_rot, dim=-1)
    k_norm_after = torch.norm(k_rot, dim=-1)

    # Rotation should preserve norms (within numerical precision)
    assert torch.allclose(q_norm_before, q_norm_after, atol=1e-5), (
        f"Q norm not preserved: max diff = {(q_norm_before - q_norm_after).abs().max()}"
    )
    assert torch.allclose(k_norm_before, k_norm_after, atol=1e-5), (
        f"K norm not preserved: max diff = {(k_norm_before - k_norm_after).abs().max()}"
    )

    print(
        f"✅ Norms preserved (Q diff: {(q_norm_before - q_norm_after).abs().max():.2e})"
    )
    print("✅ Norm preservation tests passed!")


def test_rope_multi_head():
    """Test multi-head attention compatibility."""
    print("🧪 Testing multi-head compatibility...")

    # Using GPT-2 0.1B config: n_embd=384, n_head=6, head_dim=64
    n_embd = 384
    n_head = 6
    head_dim = n_embd // n_head  # 64

    batch_size = 4
    seq_len = 128

    rope = RotaryEmbedding(head_dim, max_position_embeddings=512)
    cos, sin = rope(seq_len)

    # Simulate multi-head Q, K
    q = torch.randn(batch_size, n_head, seq_len, head_dim)
    k = torch.randn(batch_size, n_head, seq_len, head_dim)

    # Apply RoPE
    q_rot, k_rot = apply_rotary_embeddings(q, k, cos, sin)

    # Verify each head is processed correctly
    assert q_rot.shape == (batch_size, n_head, seq_len, head_dim), (
        f"Q shape mismatch: {q_rot.shape}"
    )
    assert k_rot.shape == (batch_size, n_head, seq_len, head_dim), (
        f"K shape mismatch: {k_rot.shape}"
    )

    # Verify rotation is applied uniformly across heads
    # Same input at same position should get same rotation regardless of head
    same_input = torch.ones(batch_size, n_head, seq_len, head_dim)
    q_same, k_same = apply_rotary_embeddings(same_input, same_input, cos, sin)
    for h in range(1, n_head):
        assert torch.allclose(q_same[0, h, 0, :], q_same[0, 0, 0, :]), (
            "Same input should get same rotation across heads"
        )

    print(f"✅ Multi-head shapes correct: {q_rot.shape}")
    print("✅ Multi-head tests passed!")


def test_rope_position_sensitivity():
    """Test that different positions get different encodings."""
    print("🧪 Testing position sensitivity...")

    dim = 64
    seq_len = 16
    batch_size = 1
    n_head = 1

    rope = RotaryEmbedding(dim)
    cos, sin = rope(seq_len)

    # Same input at all positions
    x = torch.ones(batch_size, n_head, seq_len, dim)
    q, k = x.clone(), x.clone()

    # Apply rotation
    q_rot, k_rot = apply_rotary_embeddings(q, k, cos, sin)

    # Different positions should have different outputs
    # Check that position 0 differs from position 1
    assert not torch.allclose(q_rot[0, 0, 0, :], q_rot[0, 0, 1, :]), (
        "Different positions should have different encodings"
    )

    # Check that position 0 differs from position 15
    assert not torch.allclose(q_rot[0, 0, 0, :], q_rot[0, 0, 15, :]), (
        "Distant positions should have different encodings"
    )

    print(
        f"✅ Position 0 vs 1 differs: diff = {(q_rot[0, 0, 0, :] - q_rot[0, 0, 1, :]).abs().mean():.4f}"
    )
    print("✅ Position sensitivity tests passed!")


def test_rope_extend_cache():
    """Test that cache extends beyond max_position_embeddings."""
    print("🧪 Testing cache extension...")

    dim = 64
    initial_max = 128

    rope = RotaryEmbedding(dim, max_position_embeddings=initial_max)

    # Request beyond initial max
    extended_len = 256
    cos, sin = rope(extended_len)

    assert cos.shape == (extended_len, dim), (
        f"Expected extended shape {(extended_len, dim)}, got {cos.shape}"
    )

    print(f"✅ Cache extended from {initial_max} to {extended_len}")
    print("✅ Cache extension tests passed!")


def run_all_tests():
    """Run all RoPE tests."""
    print("=" * 60)
    print("Running RoPE (Rotary Position Embedding) Tests")
    print("=" * 60)
    print()

    test_rope_basic()
    print()

    test_rope_norm_preservation()
    print()

    test_rope_multi_head()
    print()

    test_rope_position_sensitivity()
    print()

    test_rope_extend_cache()
    print()

    print("=" * 60)
    print("✅ All RoPE tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
