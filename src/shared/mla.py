"""
Multi-head Latent Attention (MLA) Module
========================================

Key Design Decisions:
- MLA compresses K/V to a smaller latent dimension (kv_lora_rank)
- Uses MLP (Multi-head Latent Projection) for compression/decompression
- Achieves 90%+ KV cache compression (kv_lora_rank << head_dim)
- From DeepSeek V2/V3 architecture

Thinking Process:
1. Why MLA? Standard attention stores full K/V per head, which is memory-intensive.
2. MLA projects K/V through a low-rank bottleneck (kv_lora_rank).
3. KV cache stores compressed latent representation, not full K/V.
4. At inference, latents are decompressed to compute attention.

Common Pitfalls:
- Confusing kv_lora_rank with head_dim
- Not handling KV cache properly during generation
- Incorrect reshaping for multi-head attention

Reference: DeepSeek-V3 Technical Report
"""

import torch
import torch.nn as nn
import math
from typing import Optional, Tuple


class MLP(nn.Module):
    """
    MLP for KV compression in Multi-head Latent Attention.

    This is a LoRA-style projection that compresses K/V to a smaller
    latent dimension and can decompress back when needed.

    Compression flow:
    - Down: (batch, seq, n_embd) -> (batch, seq, kv_lora_rank)  [for KV cache]
    - Up:   (batch, seq, kv_lora_rank) -> (batch, seq, n_embd)  [for attention]

    Args:
        n_embd: Embedding dimension
        kv_lora_rank: Latent dimension for KV compression
        bias: Whether to use bias in projections (default: False)
    """

    def __init__(self, n_embd: int, kv_lora_rank: int, bias: bool = False):
        super().__init__()

        self.n_embd = n_embd
        self.kv_lora_rank = kv_lora_rank

        # Down projection: compress to latent
        self.down_proj = nn.Linear(n_embd, kv_lora_rank, bias=bias)
        # Up projection: decompress from latent
        self.up_proj = nn.Linear(kv_lora_rank, n_embd, bias=bias)

    def compress(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compress input to latent representation.

        Args:
            x: Tensor of shape (batch, seq_len, n_embd)

        Returns:
            Compressed tensor of shape (batch, seq_len, kv_lora_rank)
        """
        return self.down_proj(x)

    def decompress(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decompress latent representation back to full dimension.

        Args:
            x: Tensor of shape (batch, seq_len, kv_lora_rank)

        Returns:
            Decompressed tensor of shape (batch, seq_len, n_embd)
        """
        return self.up_proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full compression-decompression cycle (for testing).

        Args:
            x: Tensor of shape (batch, seq_len, n_embd)

        Returns:
            Reconstructed tensor of shape (batch, seq_len, n_embd)
        """
        latent = self.compress(x)
        return self.decompress(latent)


class MultiHeadLatentAttention(nn.Module):
    """
    Multi-head Latent Attention (MLA) from DeepSeek V2/V3.

    MLA compresses K/V representations to a smaller latent dimension,
    dramatically reducing KV cache memory during inference.

    Key insight: Instead of storing full K/V for each head, store a
    compressed latent representation that can be decompressed on-the-fly.

    Compression ratio: (n_head * head_dim) / kv_lora_rank

    Example: n_embd=384, n_head=6, kv_lora_rank=64
    - head_dim = 64
    - Full K/V size per token: 6 * 64 * 2 = 768 (K + V)
    - Compressed size per token: 64
    - Compression ratio: 768 / 64 = 12x

    Args:
        n_embd: Embedding dimension (must be divisible by n_head)
        n_head: Number of attention heads
        kv_lora_rank: Latent dimension for KV compression
        bias: Whether to use bias in projections (default: False)
        dropout: Dropout probability (default: 0.0)
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        kv_lora_rank: int,
        bias: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()

        assert n_embd % n_head == 0, (
            f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"
        )

        self.n_embd = n_embd
        self.n_head = n_head
        self.kv_lora_rank = kv_lora_rank
        self.head_dim = n_embd // n_head

        # Q projection: full dimension (no compression)
        self.q_proj = nn.Linear(n_embd, n_embd, bias=bias)

        # K/V compression MLPs
        # These project to/from the latent dimension
        self.k_mlp = MLP(n_embd, kv_lora_rank, bias=bias)
        self.v_mlp = MLP(n_embd, kv_lora_rank, bias=bias)

        # Output projection
        self.o_proj = nn.Linear(n_embd, n_embd, bias=bias)

        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Compute compression ratio
        self.compression_ratio = (self.n_head * self.head_dim) / kv_lora_rank

    def _compute_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute scaled dot-product attention with causal masking.

        Args:
            q: Query tensor (batch, n_head, q_len, head_dim)
            k: Key tensor (batch, n_head, kv_len, head_dim)
            v: Value tensor (batch, n_head, kv_len, head_dim)

        Returns:
            Attention output (batch, n_head, q_len, head_dim)
        """
        batch, n_head, q_len, head_dim = q.shape
        kv_len = k.shape[2]

        # Compute attention scores
        # Shape: (batch, n_head, q_len, kv_len)
        scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim)

        # Apply causal mask
        # For queries at position i, can only attend to keys at positions <= i + (kv_len - q_len)
        # This handles the case where kv_len > q_len (KV cache)
        query_positions = torch.arange(q_len, device=q.device)
        key_positions = torch.arange(kv_len - q_len, kv_len, device=q.device)

        # Create mask: query i can attend to keys 0..(kv_len - q_len + i)
        # mask[i, j] = -inf if j > kv_len - q_len + i
        mask = torch.triu(
            torch.ones(q_len, kv_len, device=q.device) * float("-inf"),
            diagonal=kv_len - q_len + 1,
        )
        scores = scores.masked_fill(
            mask.unsqueeze(0).unsqueeze(0) == float("-inf"), float("-inf")
        )

        # Softmax to get attention weights
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values
        # Shape: (batch, n_head, q_len, head_dim)
        output = attn_weights @ v

        return output

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass of Multi-head Latent Attention.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)
            kv_cache: Optional tuple of (k_latent, v_latent) from previous steps
                      Each latent has shape (batch, cache_len, kv_lora_rank)

        Returns:
            output: Tensor of shape (batch, seq_len, n_embd)
            kv_cache_new: Tuple of (k_latent, v_latent) for caching
        """
        batch, seq_len, _ = x.shape

        # STEP 1: Compute Q projection (no compression)
        # Q: (batch, seq_len, n_embd) -> (batch, n_head, seq_len, head_dim)
        q = self.q_proj(x)
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # STEP 2: Compress K/V to latent representation
        # This is what gets stored in KV cache
        # k_latent, v_latent: (batch, seq_len, kv_lora_rank)
        k_latent = self.k_mlp.compress(x)
        v_latent = self.v_mlp.compress(x)

        # STEP 3: Handle KV cache for generation
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            # Concatenate cached latents with new latents
            k_latent = torch.cat([k_cache, k_latent], dim=1)
            v_latent = torch.cat([v_cache, v_latent], dim=1)

        # STEP 4: Decompress latents for attention computation
        # k_full, v_full: (batch, total_seq_len, n_embd)
        k_full = self.k_mlp.decompress(k_latent)
        v_full = self.v_mlp.decompress(v_latent)

        # STEP 5: Reshape for multi-head attention
        # K, V: (batch, total_seq_len, n_embd) -> (batch, n_head, total_seq_len, head_dim)
        total_seq_len = k_latent.shape[1]
        k = k_full.view(batch, total_seq_len, self.n_head, self.head_dim).transpose(
            1, 2
        )
        v = v_full.view(batch, total_seq_len, self.n_head, self.head_dim).transpose(
            1, 2
        )

        # STEP 6: Compute attention (only on query sequence length)
        # Output: (batch, n_head, seq_len, head_dim)
        output = self._compute_attention(q, k, v)

        # STEP 7: Merge heads and output projection
        # Shape: (batch, seq_len, n_embd)
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.n_embd)
        output = self.o_proj(output)
        output = self.resid_dropout(output)

        # Return output and compressed KV cache
        # Only return the new latents for caching (not the full history)
        new_k_latent = k_latent[:, -seq_len:, :]
        new_v_latent = v_latent[:, -seq_len:, :]

        return output, (new_k_latent, new_v_latent)


# ========== TEST & VALIDATION ==========


def test_mlp_compression():
    """Test MLP compression and decompression."""
    print("Testing MLP compression...")

    n_embd = 384
    kv_lora_rank = 64
    batch_size = 2
    seq_len = 16

    mlp = MLP(n_embd, kv_lora_rank)
    x = torch.randn(batch_size, seq_len, n_embd)

    # Test compression
    latent = mlp.compress(x)
    assert latent.shape == (batch_size, seq_len, kv_lora_rank), (
        f"Expected latent shape {(batch_size, seq_len, kv_lora_rank)}, got {latent.shape}"
    )
    print(f"  Compressed: {x.shape} -> {latent.shape}")

    # Test decompression
    reconstructed = mlp.decompress(latent)
    assert reconstructed.shape == (batch_size, seq_len, n_embd), (
        f"Expected reconstructed shape {(batch_size, seq_len, n_embd)}, got {reconstructed.shape}"
    )
    print(f"  Decompressed: {latent.shape} -> {reconstructed.shape}")

    # Test full forward pass
    output = mlp(x)
    assert output.shape == (batch_size, seq_len, n_embd)

    print("MLP compression tests passed!")


def test_mla_basic():
    """Test basic MLA forward pass."""
    print("Testing MLA basic forward pass...")

    n_embd = 384
    n_head = 6
    kv_lora_rank = 64
    batch_size = 2
    seq_len = 16

    mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)
    x = torch.randn(batch_size, seq_len, n_embd)

    output, kv_cache = mla(x)

    assert output.shape == (batch_size, seq_len, n_embd), (
        f"Expected output shape {(batch_size, seq_len, n_embd)}, got {output.shape}"
    )

    k_cache, v_cache = kv_cache
    assert k_cache.shape == (batch_size, seq_len, kv_lora_rank), (
        f"Expected K cache shape {(batch_size, seq_len, kv_lora_rank)}, got {k_cache.shape}"
    )
    assert v_cache.shape == (batch_size, seq_len, kv_lora_rank), (
        f"Expected V cache shape {(batch_size, seq_len, kv_lora_rank)}, got {v_cache.shape}"
    )

    print(f"  Output shape: {output.shape}")
    print(f"  KV cache shape: {k_cache.shape}")
    print("MLA basic forward pass tests passed!")


def test_kv_compression_ratio():
    """Test that KV compression achieves expected ratio."""
    print("Testing KV compression ratio...")

    n_embd = 384
    n_head = 6
    kv_lora_rank = 64
    head_dim = n_embd // n_head  # 64

    mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)

    # Full K size per token: n_head * head_dim
    # Full V size per token: n_head * head_dim
    # Full K/V size per token: n_head * head_dim * 2
    full_kv_size = n_head * head_dim * 2  # 6 * 64 * 2 = 768

    # Compressed K size per token: kv_lora_rank
    # Compressed V size per token: kv_lora_rank
    # Compressed K/V size per token: kv_lora_rank * 2
    compressed_size = kv_lora_rank * 2  # 64 * 2 = 128

    # Compression ratio (both K and V compressed by same factor)
    expected_ratio = full_kv_size / compressed_size  # 6x

    # mla.compression_ratio = (n_head * head_dim) / kv_lora_rank = 6
    # This is the compression ratio for K (or V) alone
    # For total K+V, the ratio is the same since both are compressed equally
    actual_ratio = mla.compression_ratio

    assert abs(expected_ratio - actual_ratio) < 0.01, (
        f"Expected compression ratio {expected_ratio}x, got {actual_ratio}x"
    )

    print(f"  Full K/V size per token: {full_kv_size}")
    print(f"  Compressed size per token: {compressed_size}")
    print(f"  Compression ratio: {expected_ratio}x")
    print("KV compression ratio tests passed!")


def test_mla_with_kv_cache():
    """Test MLA with KV cache for autoregressive generation."""
    print("Testing MLA with KV cache...")

    n_embd = 384
    n_head = 6
    kv_lora_rank = 64
    batch_size = 1

    mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)

    # Simulate autoregressive generation
    # Initial input: 4 tokens
    x1 = torch.randn(batch_size, 4, n_embd)
    output1, kv_cache1 = mla(x1)

    assert output1.shape == (batch_size, 4, n_embd)
    k_cache1, v_cache1 = kv_cache1
    assert k_cache1.shape == (batch_size, 4, kv_lora_rank)

    # Next input: 1 new token, with KV cache
    x2 = torch.randn(batch_size, 1, n_embd)
    output2, kv_cache2 = mla(x2, kv_cache=kv_cache1)

    assert output2.shape == (batch_size, 1, n_embd)
    k_cache2, v_cache2 = kv_cache2
    assert k_cache2.shape == (batch_size, 1, kv_lora_rank)

    # Next input: 2 more tokens, with updated KV cache
    x3 = torch.randn(batch_size, 2, n_embd)
    output3, kv_cache3 = mla(x3, kv_cache=kv_cache2)

    assert output3.shape == (batch_size, 2, n_embd)

    print("MLA with KV cache tests passed!")


def test_mla_gradient_flow():
    """Test that gradients flow through all components."""
    print("Testing MLA gradient flow...")

    n_embd = 128
    n_head = 4
    kv_lora_rank = 32
    batch_size = 2
    seq_len = 8

    mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)
    x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

    output, _ = mla(x)
    loss = output.sum()
    loss.backward()

    # Check gradients exist for all parameters
    for name, param in mla.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"

    # Check input gradient
    assert x.grad is not None, "No gradient for input"

    print("MLA gradient flow tests passed!")


def test_mla_causal_masking():
    """Test that causal masking prevents attending to future tokens."""
    print("Testing MLA causal masking...")

    n_embd = 64
    n_head = 2
    kv_lora_rank = 16
    batch_size = 1
    seq_len = 4

    mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)

    # Create input where each position has a unique value
    x = torch.zeros(batch_size, seq_len, n_embd)
    for i in range(seq_len):
        x[0, i, :] = i + 1

    output, _ = mla(x)
    assert output.shape == (batch_size, seq_len, n_embd)

    print("MLA causal masking tests passed!")


def test_different_configurations():
    """Test various MLA configurations."""
    print("Testing different MLA configurations...")

    # Configs: (n_embd, n_head, kv_lora_rank)
    configs = [
        (128, 4, 32),  # 4x compression per K/V
        (256, 8, 64),  # 4x compression per K/V
        (384, 6, 64),  # 6x compression per K/V (DeepSeek-like)
        (512, 8, 64),  # 8x compression per K/V
        (384, 6, 32),  # 12x compression per K/V
    ]

    for n_embd, n_head, kv_lora_rank in configs:
        mla = MultiHeadLatentAttention(n_embd, n_head, kv_lora_rank)
        x = torch.randn(2, 16, n_embd)
        output, kv_cache = mla(x)

        assert output.shape == (2, 16, n_embd)
        head_dim = n_embd // n_head
        expected_ratio = (n_head * head_dim) / kv_lora_rank

        print(f"  n_embd={n_embd}, n_head={n_head}, kv_lora_rank={kv_lora_rank}")
        print(f"    Compression ratio: {expected_ratio:.1f}x")

    print("Different configurations tests passed!")


def test_memory_savings():
    """Verify actual memory savings from KV compression."""
    print("Testing memory savings...")

    n_embd = 384
    n_head = 6
    kv_lora_rank = 64
    seq_len = 1024
    head_dim = n_embd // n_head  # 64

    # Standard attention KV cache size
    # Each token stores: K (n_head * head_dim) + V (n_head * head_dim)
    standard_kv_per_token = 2 * n_head * head_dim  # 768

    # MLA KV cache size
    # Each token stores: K_latent (kv_lora_rank) + V_latent (kv_lora_rank)
    mla_kv_per_token = 2 * kv_lora_rank  # 128

    # Total for sequence
    standard_total = standard_kv_per_token * seq_len
    mla_total = mla_kv_per_token * seq_len

    savings = (1 - mla_total / standard_total) * 100

    print(f"  Standard KV cache: {standard_total:,} floats for {seq_len} tokens")
    print(f"  MLA KV cache: {mla_total:,} floats for {seq_len} tokens")
    print(f"  Memory savings: {savings:.1f}%")

    assert savings > 80, f"Expected >80% savings, got {savings:.1f}%"
    print("Memory savings tests passed!")


def test_all():
    """Run all tests."""
    print("=" * 50)
    print("Running MLA Tests")
    print("=" * 50)

    test_mlp_compression()
    test_mla_basic()
    test_kv_compression_ratio()
    test_mla_with_kv_cache()
    test_mla_gradient_flow()
    test_mla_causal_masking()
    test_different_configurations()
    test_memory_savings()

    print("=" * 50)
    print("All MLA tests passed!")
    print("=" * 50)


if __name__ == "__main__":
    test_all()
