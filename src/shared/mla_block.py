"""
MLA Transformer Block
=====================

Key Design Decisions:
- Uses Multi-head Latent Attention (MLA) instead of standard attention
- Pre-LN architecture with RMSNorm (like LLaMA)
- FFN MLP for feed-forward computation
- Residual connections around attention and MLP

Structure:
    Input ──┬──→ RMSNorm ──→ MLA Attention ──┬──→ + ──┐
            │                                │         │
            └────────────────────────────────┘         │
                                                        ├──→ Output
            ┌────────────────────────────────┐         │
            │                                │         │
    Input ──┴──→ RMSNorm ──→ FFN MLP ────────┴──→ + ──┘

Thinking Process:
1. Why Pre-LN? Better training stability than Post-LN.
2. Why RMSNorm? More efficient than LayerNorm, used in LLaMA.
3. Why MLA? Dramatically reduces KV cache memory.
4. Why residual? Enables training of very deep networks.

Common Pitfalls:
- Forgetting residual connections
- Applying norm after attention/MLP (Post-LN) instead of before (Pre-LN)
- Not matching dimensions for residual addition

Reference: DeepSeek-V3 Technical Report, LLaMA paper
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

# Handle both relative and absolute imports
try:
    from .mla import MultiHeadLatentAttention, MLP
    from .rmsnorm import RMSNorm
except ImportError:
    from mla import MultiHeadLatentAttention, MLP
    from rmsnorm import RMSNorm


class MLABlock(nn.Module):
    """
    Transformer block with Multi-head Latent Attention.

    This is a standard transformer block architecture with:
    - Pre-LN (RMSNorm before attention and MLP)
    - Multi-head Latent Attention for memory-efficient attention
    - Feed-forward network (FFN) with GELU activation
    - Residual connections

    The key difference from standard transformer blocks is the use of
    MLA which compresses K/V to reduce memory usage.

    Args:
        n_embd: Embedding dimension
        n_head: Number of attention heads
        kv_lora_rank: Latent dimension for KV compression
        dropout: Dropout probability (default: 0.0)
        bias: Whether to use bias in projections (default: False)
        ffn_mult: Multiplier for FFN hidden dimension (default: 4)
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        kv_lora_rank: int,
        dropout: float = 0.0,
        bias: bool = False,
        ffn_mult: int = 4,
    ):
        super().__init__()

        self.n_embd = n_embd
        self.n_head = n_head
        self.kv_lora_rank = kv_lora_rank

        # Pre-attention RMSNorm
        self.ln_1 = RMSNorm(n_embd)

        # Multi-head Latent Attention
        self.mla = MultiHeadLatentAttention(
            n_embd=n_embd,
            n_head=n_head,
            kv_lora_rank=kv_lora_rank,
            bias=bias,
            dropout=dropout,
        )

        # Pre-MLP RMSNorm
        self.ln_2 = RMSNorm(n_embd)

        # Feed-forward network (FFN)
        # Standard FFN: up_proj → GELU → down_proj
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, ffn_mult * n_embd, bias=bias),
            nn.GELU(),
            nn.Linear(ffn_mult * n_embd, n_embd, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass of MLA Block.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)
            kv_cache: Optional tuple of (k_latent, v_latent) from previous steps

        Returns:
            output: Tensor of shape (batch, seq_len, n_embd)
            kv_cache_new: Tuple of (k_latent, v_latent) for caching
        """
        # Pre-LN + MLA Attention + Residual
        # Shape: (batch, seq_len, n_embd)
        attn_output, kv_cache_new = self.mla(self.ln_1(x), kv_cache)
        x = x + attn_output

        # Pre-LN + FFN + Residual
        # Shape: (batch, seq_len, n_embd)
        ffn_output = self.ffn(self.ln_2(x))
        x = x + ffn_output

        return x, kv_cache_new


# ========== TEST & VALIDATION ==========


def test_mla_block_basic():
    """Test basic MLABlock forward pass."""
    print("Testing MLABlock basic forward pass...")

    n_embd = 384
    n_head = 6
    kv_lora_rank = 64
    batch_size = 2
    seq_len = 16

    block = MLABlock(n_embd, n_head, kv_lora_rank)
    x = torch.randn(batch_size, seq_len, n_embd)

    output, kv_cache = block(x)

    # Check output shape
    assert output.shape == (batch_size, seq_len, n_embd), (
        f"Expected output shape {(batch_size, seq_len, n_embd)}, got {output.shape}"
    )
    print(f"  Output shape: {output.shape}")

    # Check KV cache shape
    k_cache, v_cache = kv_cache
    assert k_cache.shape == (batch_size, seq_len, kv_lora_rank), (
        f"Expected K cache shape {(batch_size, seq_len, kv_lora_rank)}, got {k_cache.shape}"
    )
    assert v_cache.shape == (batch_size, seq_len, kv_lora_rank), (
        f"Expected V cache shape {(batch_size, seq_len, kv_lora_rank)}, got {v_cache.shape}"
    )
    print(f"  KV cache shape: {k_cache.shape}")

    print("MLABlock basic forward pass tests passed!")


def test_mla_block_with_kv_cache():
    """Test MLABlock with KV cache for autoregressive generation."""
    print("Testing MLABlock with KV cache...")

    n_embd = 384
    n_head = 6
    kv_lora_rank = 64
    batch_size = 1

    block = MLABlock(n_embd, n_head, kv_lora_rank)

    # Initial input: 4 tokens
    x1 = torch.randn(batch_size, 4, n_embd)
    output1, kv_cache1 = block(x1)

    assert output1.shape == (batch_size, 4, n_embd)
    print(f"  First pass: output shape {output1.shape}")

    # Next input: 1 new token, with KV cache
    x2 = torch.randn(batch_size, 1, n_embd)
    output2, kv_cache2 = block(x2, kv_cache=kv_cache1)

    assert output2.shape == (batch_size, 1, n_embd)
    print(f"  Second pass with cache: output shape {output2.shape}")

    # Next input: 2 more tokens
    x3 = torch.randn(batch_size, 2, n_embd)
    output3, kv_cache3 = block(x3, kv_cache=kv_cache2)

    assert output3.shape == (batch_size, 2, n_embd)
    print(f"  Third pass with cache: output shape {output3.shape}")

    print("MLABlock with KV cache tests passed!")


def test_mla_block_residual():
    """Test that residual connections work correctly."""
    print("Testing residual connections...")

    n_embd = 64
    n_head = 4
    kv_lora_rank = 16
    batch_size = 1
    seq_len = 4

    block = MLABlock(n_embd, n_head, kv_lora_rank)

    # Create input with requires_grad to track gradient flow
    x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

    output, _ = block(x)

    # Compute loss and backward
    loss = output.sum()
    loss.backward()

    # Check that input gradient exists (residual connection allows gradient flow)
    assert x.grad is not None, "No gradient for input - residual may be broken"
    assert not torch.isnan(x.grad).any(), "Input gradient contains NaN"
    print(f"  Gradient flows through residual connections")

    print("Residual connection tests passed!")


def test_mla_block_components():
    """Test that all components are correctly initialized."""
    print("Testing component initialization...")

    n_embd = 256
    n_head = 4
    kv_lora_rank = 32

    block = MLABlock(n_embd, n_head, kv_lora_rank)

    # Check RMSNorm layers
    assert isinstance(block.ln_1, RMSNorm), "ln_1 should be RMSNorm"
    assert isinstance(block.ln_2, RMSNorm), "ln_2 should be RMSNorm"
    assert block.ln_1.dim == n_embd, f"ln_1 dim should be {n_embd}"
    assert block.ln_2.dim == n_embd, f"ln_2 dim should be {n_embd}"
    print(f"  RMSNorm layers initialized correctly")

    # Check MLA
    assert isinstance(block.mla, MultiHeadLatentAttention), (
        "mla should be MultiHeadLatentAttention"
    )
    assert block.mla.n_embd == n_embd, f"mla n_embd should be {n_embd}"
    assert block.mla.n_head == n_head, f"mla n_head should be {n_head}"
    assert block.mla.kv_lora_rank == kv_lora_rank, (
        f"mla kv_lora_rank should be {kv_lora_rank}"
    )
    print(f"  MLA initialized correctly")

    # Check FFN
    assert isinstance(block.ffn, nn.Sequential), "ffn should be Sequential"
    print(f"  FFN initialized correctly")

    print("Component initialization tests passed!")


def test_mla_block_gradient_flow():
    """Test that gradients flow through all components."""
    print("Testing gradient flow...")

    n_embd = 128
    n_head = 4
    kv_lora_rank = 32
    batch_size = 2
    seq_len = 8

    block = MLABlock(n_embd, n_head, kv_lora_rank)
    x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

    output, _ = block(x)
    loss = output.sum()
    loss.backward()

    # Check gradients exist for all parameters
    for name, param in block.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"
    print(f"  All parameters have valid gradients")

    # Check input gradient
    assert x.grad is not None, "No gradient for input"
    assert not torch.isnan(x.grad).any(), "NaN gradient for input"
    print(f"  Input gradient is valid")

    print("Gradient flow tests passed!")


def test_mla_block_compression_ratio():
    """Test that MLABlock achieves expected compression."""
    print("Testing compression ratio...")

    n_embd = 384
    n_head = 6
    kv_lora_rank = 64
    head_dim = n_embd // n_head  # 64

    block = MLABlock(n_embd, n_head, kv_lora_rank)

    # Full K/V size per token: n_head * head_dim * 2 (K + V)
    full_kv_size = n_head * head_dim * 2  # 768

    # Compressed K/V size per token: kv_lora_rank * 2 (K_latent + V_latent)
    compressed_size = kv_lora_rank * 2  # 128

    # Compression ratio
    expected_ratio = full_kv_size / compressed_size  # 6x

    # Check MLA compression ratio
    actual_ratio = block.mla.compression_ratio

    assert abs(expected_ratio - actual_ratio) < 0.01, (
        f"Expected compression ratio {expected_ratio}x, got {actual_ratio}x"
    )

    print(f"  Full K/V size per token: {full_kv_size}")
    print(f"  Compressed size per token: {compressed_size}")
    print(f"  Compression ratio: {expected_ratio}x")

    print("Compression ratio tests passed!")


def test_mla_block_different_configs():
    """Test MLABlock with different configurations."""
    print("Testing different configurations...")

    # Configs: (n_embd, n_head, kv_lora_rank, ffn_mult)
    configs = [
        (256, 4, 32, 4),
        (384, 6, 64, 4),
        (512, 8, 64, 4),
        (384, 6, 32, 4),
        (256, 4, 32, 2),  # Smaller FFN
    ]

    for n_embd, n_head, kv_lora_rank, ffn_mult in configs:
        block = MLABlock(n_embd, n_head, kv_lora_rank, ffn_mult=ffn_mult)
        x = torch.randn(2, 8, n_embd)
        output, kv_cache = block(x)

        assert output.shape == (2, 8, n_embd), (
            f"Output shape mismatch for config ({n_embd}, {n_head}, {kv_lora_rank})"
        )

        # Count parameters
        total_params = sum(p.numel() for p in block.parameters())
        print(
            f"  n_embd={n_embd}, n_head={n_head}, kv_lora_rank={kv_lora_rank}, "
            f"ffn_mult={ffn_mult} -> {total_params:,} params"
        )

    print("Different configurations tests passed!")


def test_mla_block_deterministic():
    """Test that MLABlock is deterministic in eval mode."""
    print("Testing determinism in eval mode...")

    n_embd = 128
    n_head = 4
    kv_lora_rank = 32
    batch_size = 2
    seq_len = 8

    block = MLABlock(n_embd, n_head, kv_lora_rank, dropout=0.1)
    block.eval()  # Set to eval mode (no dropout)

    x = torch.randn(batch_size, seq_len, n_embd)

    # Run twice
    output1, _ = block(x)
    output2, _ = block(x)

    # Should be identical in eval mode
    assert torch.allclose(output1, output2), (
        "Outputs differ in eval mode - not deterministic"
    )
    print(f"  Outputs are deterministic in eval mode")

    print("Determinism tests passed!")


def test_mla_block_memory_efficiency():
    """Test memory efficiency of MLA Block."""
    print("Testing memory efficiency...")

    n_embd = 384
    n_head = 6
    kv_lora_rank = 64
    seq_len = 512

    # Standard attention would store: seq_len * n_head * head_dim * 2 (K + V)
    head_dim = n_embd // n_head
    standard_kv_memory = seq_len * n_head * head_dim * 2

    # MLA stores: seq_len * kv_lora_rank * 2 (K_latent + V_latent)
    mla_kv_memory = seq_len * kv_lora_rank * 2

    savings = (1 - mla_kv_memory / standard_kv_memory) * 100

    print(f"  Standard KV cache: {standard_kv_memory:,} floats for {seq_len} tokens")
    print(f"  MLA KV cache: {mla_kv_memory:,} floats for {seq_len} tokens")
    print(f"  Memory savings: {savings:.1f}%")

    assert savings > 80, f"Expected >80% savings, got {savings:.1f}%"

    print("Memory efficiency tests passed!")


def test_all():
    """Run all tests."""
    print("=" * 60)
    print("Running MLABlock Tests")
    print("=" * 60)
    print()

    test_mla_block_basic()
    print()

    test_mla_block_with_kv_cache()
    print()

    test_mla_block_residual()
    print()

    test_mla_block_components()
    print()

    test_mla_block_gradient_flow()
    print()

    test_mla_block_compression_ratio()
    print()

    test_mla_block_different_configs()
    print()

    test_mla_block_deterministic()
    print()

    test_mla_block_memory_efficiency()
    print()

    print("=" * 60)
    print("All MLABlock tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    test_all()
