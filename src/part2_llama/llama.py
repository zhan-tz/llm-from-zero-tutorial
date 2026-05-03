"""
LLaMA Model (0.1B parameters)
============================

LLaMA model implementation using:
- RoPE (Rotary Position Embedding) for position encoding
- RMSNorm instead of LayerNorm
- SwiGLU instead of GELU MLP
- Grouped Query Attention (GQA) for efficient inference
- No bias in projections

Key differences from GPT-2:
1. No absolute position embeddings (uses RoPE)
2. RMSNorm instead of LayerNorm
3. SwiGLU instead of GELU MLP
4. GQA for reduced KV cache during inference
5. No bias in attention and MLP projections
"""

import torch
import torch.nn as nn
import math
from typing import Optional

from src.shared.llama_config import LLaMAConfig, LLaMA_0_1BConfig, estimate_llama_params
from src.shared.rmsnorm import RMSNorm
from src.shared.swiglu import SwiGLU
from src.shared.rope import RotaryEmbedding, apply_rotary_embeddings


class LLaMAAttention(nn.Module):
    """
    LLaMA-style attention with RoPE and GQA.

    Combines:
    - Grouped Query Attention (GQA) for efficient KV cache
    - Rotary Position Embedding (RoPE) for position encoding
    - No bias in projections (LLaMA style)

    Args:
        config: LLaMAConfig instance
    """

    def __init__(self, config: LLaMAConfig):
        super().__init__()

        self.config = config
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.n_rep = config.n_rep  # Query heads per KV head

        # Q projection: n_embd -> n_head * head_dim = n_embd
        self.q_proj = nn.Linear(self.n_embd, self.n_embd, bias=config.bias)
        # K, V projections: n_embd -> n_kv_head * head_dim
        self.k_proj = nn.Linear(
            self.n_embd, self.n_kv_head * self.head_dim, bias=config.bias
        )
        self.v_proj = nn.Linear(
            self.n_embd, self.n_kv_head * self.head_dim, bias=config.bias
        )

        # Output projection
        self.o_proj = nn.Linear(self.n_embd, self.n_embd, bias=config.bias)

        # Dropout
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # RoPE - Rotary Position Embedding
        self.rotary_emb = RotaryEmbedding(
            dim=self.head_dim,
            max_position_embeddings=config.block_size,
        )

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Expand K or V from (batch, n_kv_head, seq, head_dim) to (batch, n_head, seq, head_dim).

        Each KV head is repeated n_rep times to match the number of query heads.

        Args:
            x: Tensor of shape (batch, n_kv_head, seq_len, head_dim)

        Returns:
            Tensor of shape (batch, n_head, seq_len, head_dim)
        """
        if self.n_rep == 1:
            return x

        batch, n_kv_head, seq_len, head_dim = x.shape
        # Expand: (batch, n_kv_head, seq, head_dim) -> (batch, n_kv_head, n_rep, seq, head_dim)
        x = x.unsqueeze(2).expand(batch, n_kv_head, self.n_rep, seq_len, head_dim)
        # Reshape: (batch, n_kv_head * n_rep, seq, head_dim) = (batch, n_head, seq, head_dim)
        x = x.reshape(batch, self.n_head, seq_len, head_dim)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of LLaMA attention.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            Output tensor of shape (batch, seq_len, n_embd)
        """
        batch, seq_len, _ = x.shape

        # STEP 1: Compute Q, K, V projections
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # STEP 2: Reshape for multi-head attention
        # Q: (batch, n_head, seq_len, head_dim)
        # K, V: (batch, n_kv_head, seq_len, head_dim)
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        # STEP 3: Apply RoPE to Q and K
        cos, sin = self.rotary_emb(seq_len)
        q, k = apply_rotary_embeddings(q, k, cos, sin)

        # STEP 4: Expand K, V to match Q heads (GQA)
        k = self._expand_kv(k)
        v = self._expand_kv(v)

        # STEP 5: Compute attention scores
        # Shape: (batch, n_head, seq_len, seq_len)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        # STEP 6: Apply causal mask
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))

        # STEP 7: Softmax to get attention weights
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # STEP 8: Weighted sum of values
        # Shape: (batch, n_head, seq_len, head_dim)
        output = attn_weights @ v

        # STEP 9: Merge heads and output projection
        # Shape: (batch, seq_len, n_embd)
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.n_embd)
        output = self.o_proj(output)
        output = self.resid_dropout(output)

        return output


class LLaMABlock(nn.Module):
    """
    LLaMA Transformer Block.

    Uses:
    - RMSNorm for normalization (not LayerNorm)
    - LLaMAAttention with RoPE and GQA
    - SwiGLU for MLP (not GELU)
    - Pre-norm architecture with residual connections

    Args:
        config: LLaMAConfig instance
    """

    def __init__(self, config: LLaMAConfig):
        super().__init__()

        self.config = config

        # RMSNorm for attention and MLP
        self.ln_1 = RMSNorm(config.n_embd, epsilon=config.norm_eps)
        self.attn = LLaMAAttention(config)

        self.ln_2 = RMSNorm(config.n_embd, epsilon=config.norm_eps)
        self.mlp = SwiGLU(config.n_embd, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of LLaMA block.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            Output tensor of shape (batch, seq_len, n_embd)
        """
        # Pre-norm attention with residual
        x = x + self.attn(self.ln_1(x))
        # Pre-norm MLP with residual
        x = x + self.mlp(self.ln_2(x))
        return x


class LLaMA(nn.Module):
    """
    LLaMA Language Model.

    Key features:
    1. Token embeddings only (no position embeddings - RoPE handles positions)
    2. RMSNorm instead of LayerNorm
    3. SwiGLU MLP instead of GELU
    4. Grouped Query Attention with RoPE
    5. Weight tying (lm_head shares weights with wte)

    Args:
        config: LLaMAConfig instance with model hyperparameters
    """

    def __init__(self, config: LLaMAConfig):
        super().__init__()

        self.config = config

        # Token embeddings only (no position embeddings - RoPE handles positions)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        # Transformer blocks with LLaMA-specific components
        self.blocks = nn.ModuleList([LLaMABlock(config) for _ in range(config.n_layer)])

        # Final RMSNorm (not LayerNorm)
        self.ln_f = RMSNorm(config.n_embd, epsilon=config.norm_eps)

        # Language modeling head
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: lm_head shares weights with wte
        self.lm_head.weight = self.wte.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        Initialize weights using LLaMA style.

        LLaMA uses specific initialization:
        - Linear: normal(0, std) with std based on model dimension
        - Embedding: normal(0, std)
        - RMSNorm: weight=1 (no bias)
        """
        if isinstance(module, nn.Linear):
            # LLaMA uses smaller std for linear layers
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # RMSNorm initializes gamma to ones in its own __init__

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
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

        # Ensure sequence doesn't exceed block size
        assert seq_len <= self.config.block_size, (
            f"Sequence length {seq_len} exceeds block size {self.config.block_size}"
        )

        # Get token embeddings (no position embeddings - RoPE handles positions)
        tok_emb = self.wte(idx)  # (batch, seq_len, n_embd)

        # Apply dropout
        x = self.drop(tok_emb)

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final RMSNorm and projection
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.

        Args:
            idx: Input token IDs of shape (batch, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top-k tokens

        Returns:
            Generated token IDs of shape (batch, seq_len + max_new_tokens)
        """
        self.eval()

        for _ in range(max_new_tokens):
            # Crop to block size if needed
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )

            # Get logits for next token
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # (batch, vocab_size)

            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            # Sample and append
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def create_llama_0_1b() -> LLaMA:
    """
    Create LLaMA 0.1B model using shared config.

    Returns:
        LLaMA model configured for ~22M parameters
    """
    config = LLaMA_0_1BConfig()
    return LLaMA(config)


def test_model() -> None:
    """
    Test LLaMA 0.1B model with random input.

    Verifies:
    1. Model can be instantiated
    2. Forward pass produces correct output shapes
    3. LLaMA-specific features work (RoPE, RMSNorm, SwiGLU, GQA)
    4. Generation works correctly
    """
    print("Testing LLaMA 0.1B model...")

    # Create model
    model = create_llama_0_1b()
    config = model.config

    # Print configuration
    print(f"\nModel Configuration:")
    print(f"  Vocab size: {config.vocab_size}")
    print(f"  Block size: {config.block_size}")
    print(f"  Layers: {config.n_layer}")
    print(f"  Heads: {config.n_head}")
    print(f"  KV heads: {config.n_kv_head} (GQA ratio: {config.n_rep}:1)")
    print(f"  Embedding dim: {config.n_embd}")
    print(f"  Head dim: {config.head_dim}")
    print(f"  RMSNorm eps: {config.norm_eps}")
    print(f"  Bias: {config.bias}")

    # Estimate parameters
    total_params = sum(p.numel() for p in model.parameters())
    est_params = estimate_llama_params(config)

    print(f"\nParameter count:")
    print(f"  Actual: {total_params:,} ({total_params / 1e6:.1f}M)")
    print(f"  Estimated: {est_params:,} ({est_params / 1e6:.1f}M)")

    # Test forward pass
    batch_size = 2
    seq_len = 16
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    logits, loss = model(idx, targets)

    print(f"\nForward pass:")
    print(f"  Input shape: {idx.shape}")
    print(f"  Output shape: {logits.shape}")
    print(f"  Loss: {loss.item():.4f}")

    assert logits.shape == (batch_size, seq_len, config.vocab_size), (
        f"Expected shape {(batch_size, seq_len, config.vocab_size)}, got {logits.shape}"
    )

    # Test LLaMA-specific features
    print("\nTesting LLaMA-specific features:")

    # 1. Check RMSNorm is used (not LayerNorm)
    assert isinstance(model.ln_f, RMSNorm), "Final norm should be RMSNorm"
    assert isinstance(model.blocks[0].ln_1, RMSNorm), "Block norm should be RMSNorm"
    print("  ✓ RMSNorm used instead of LayerNorm")

    # 2. Check SwiGLU is used in MLP
    assert isinstance(model.blocks[0].mlp, SwiGLU), "MLP should be SwiGLU"
    print("  ✓ SwiGLU used in MLP")

    # 3. Check GQA configuration
    assert config.n_kv_head < config.n_head, "Should use GQA (n_kv_head < n_head)"
    print(f"  ✓ GQA enabled: {config.n_head} query heads, {config.n_kv_head} KV heads")

    # 4. Check RoPE is in attention
    assert hasattr(model.blocks[0].attn, "rotary_emb"), "Attention should have RoPE"
    print("  ✓ RoPE (Rotary Position Embedding) enabled")

    # 5. Check no position embeddings
    assert not hasattr(model, "wpe"), "Should not have position embeddings"
    print("  ✓ No absolute position embeddings (RoPE handles positions)")

    # 6. Check bias is disabled
    assert config.bias == False, "LLaMA should not use bias"
    print("  ✓ No bias in projections")

    # Test generation
    model.eval()
    generated = model.generate(idx[:, :8], max_new_tokens=10, temperature=1.0, top_k=40)

    print(f"\nGeneration:")
    print(f"  Input shape: {idx[:, :8].shape}")
    print(f"  Generated shape: {generated.shape}")

    assert generated.shape == (batch_size, 8 + 10), (
        f"Expected shape {(batch_size, 18)}, got {generated.shape}"
    )

    print("\n✓ All tests passed!")


if __name__ == "__main__":
    test_model()
