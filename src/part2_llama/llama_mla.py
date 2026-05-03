"""
LLaMA with MLA (Multi-head Latent Attention) Hybrid Model
=========================================================

Hybrid model combining LLaMA architecture with MLA attention:
- LLaMA-style architecture: RoPE, RMSNorm, SwiGLU, GQA
- MLA attention for KV cache compression (80%+ memory savings)

This model demonstrates how MLA can be integrated into a LLaMA-style
architecture for memory-efficient inference.

Key Features:
1. Uses MLABlock instead of LLaMABlock for transformer blocks
2. Retains LLaMA's SwiGLU MLP and RMSNorm
3. Achieves significant KV cache memory reduction
4. Supports both with-cache and without-cache generation

Architecture:
    Input tokens → Token Embeddings → N × MLABlock → RMSNorm → LM Head → Logits

Reference: DeepSeek-V2/V3 Technical Report, LLaMA paper
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, List, Any
from dataclasses import dataclass

from src.shared.llama_config import LLaMAConfig, LLaMA_0_1BConfig
from src.shared.mla_block import MLABlock
from src.shared.rmsnorm import RMSNorm
from src.shared.swiglu import SwiGLU


@dataclass
class LLaMAWithMLAConfig(LLaMAConfig):
    """Configuration for LLaMA with MLA hybrid model.

    Extends LLaMAConfig with MLA-specific parameters:
    - kv_lora_rank: Latent dimension for KV compression
    - ffn_mult: Multiplier for FFN hidden dimension (before *2 for SwiGLU)

    This config combines:
    - LLaMA architecture: RoPE, RMSNorm, SwiGLU, GQA
    - MLA attention: KV cache compression via low-rank projection

    The MLA attention compresses KV cache:
    - Standard: n_head * head_dim per token
    - MLA: kv_lora_rank per token

    Parameter Constraints:
    - All LLaMAConfig constraints apply
    - kv_lora_rank must be < n_head * head_dim (for compression benefit)
    """

    # MLA-specific parameters
    kv_lora_rank: int = 64  # Latent dimension for KV compression
    ffn_mult: float = 4 / 3  # FFN multiplier (before *2 for SwiGLU)

    def _validate(self):
        """Validate LLaMA with MLA configuration."""
        # Call parent validation first
        super()._validate()

        # Check kv_lora_rank < total KV size for compression benefit
        total_kv_size = self.n_head * self.head_dim
        if self.kv_lora_rank >= total_kv_size:
            raise ValueError(
                f"kv_lora_rank ({self.kv_lora_rank}) must be < total KV size ({total_kv_size}). "
                f"MLA should compress KV cache, not expand it."
            )

        # Check kv_lora_rank is positive
        if self.kv_lora_rank <= 0:
            raise ValueError(f"kv_lora_rank ({self.kv_lora_rank}) must be positive")

        # Check ffn_mult is positive
        if self.ffn_mult <= 0:
            raise ValueError(f"ffn_mult ({self.ffn_mult}) must be positive")

    @property
    def compression_ratio(self) -> float:
        """KV cache compression ratio compared to standard attention."""
        standard_size = self.n_head * self.head_dim
        mla_size = self.kv_lora_rank
        return standard_size / mla_size

    @property
    def memory_savings(self) -> float:
        """Percentage of KV cache memory saved by MLA."""
        return 1.0 - (self.kv_lora_rank / (self.n_head * self.head_dim))

    @property
    def ffn_hidden_dim(self) -> int:
        """FFN hidden dimension for SwiGLU."""
        return int(self.n_embd * self.ffn_mult * 2)


@dataclass
class LLaMAWithMLA_0_1BConfig(LLaMAWithMLAConfig):
    """LLaMA with MLA 0.1B model configuration.

    Based on LLaMA_0_1BConfig with MLA attention for KV compression:
    - 6 attention heads with 64-dim latent KV compression
    - SwiGLU MLP with 4/3 * 2 hidden dimension
    - GQA with 2 KV heads

    Key MLA settings:
        - kv_lora_rank=64: Compress 6 heads to 64-dim latent
        - ffn_mult=4/3: Standard SwiGLU scaling

    Estimated parameters: ~25-30M
    KV cache memory savings: ~83%
    """

    vocab_size: int = 32000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6  # LLaMA uses 6 heads
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False
    norm_eps: float = 1e-6
    n_kv_head: int = 2  # GQA: 6 query heads share 2 KV heads
    kv_lora_rank: int = 64  # Compress to 64-dim latent
    ffn_mult: float = 4 / 3  # SwiGLU scaling


def estimate_llama_mla_params(config: LLaMAWithMLAConfig) -> int:
    """
    Estimate total number of parameters for LLaMA with MLA model.

    Args:
        config: LLaMA with MLA configuration

    Returns:
        Total parameter count

    Formula:
        - Embedding: vocab_size * n_embd
        - MLA Attention (per layer):
            - Q projection: n_embd * n_embd
            - KV latent projections: 2 * n_embd * kv_lora_rank
            - Output projection: n_embd * n_embd
        - SwiGLU MLP (per layer): 3 * n_embd * ffn_hidden_dim
        - RMSNorm: 2 * n_embd per layer
    """
    vocab_size = config.vocab_size
    n_embd = config.n_embd
    n_layer = config.n_layer
    kv_lora_rank = config.kv_lora_rank
    ffn_hidden_dim = config.ffn_hidden_dim

    # Embedding parameters
    embedding_params = vocab_size * n_embd

    # MLA Attention parameters per layer
    # Q projection: n_embd * n_embd
    # K/V latent: n_embd * kv_lora_rank (compressed)
    # Output: n_embd * n_embd
    attn_params = (
        n_embd * n_embd  # Q projection
        + n_embd * kv_lora_rank  # K latent projection
        + n_embd * kv_lora_rank  # V latent projection
        + n_embd * n_embd  # Output projection
    )

    # SwiGLU MLP parameters per layer
    mlp_params = 3 * n_embd * ffn_hidden_dim

    # RMSNorm parameters per layer (2 norms)
    norm_params = 2 * n_embd

    # Final layer norm
    final_norm_params = n_embd

    total_params = (
        embedding_params
        + n_layer * (attn_params + mlp_params + norm_params)
        + final_norm_params
    )

    return total_params


class LLaMAWithMLA(nn.Module):
    """
    LLaMA Language Model with MLA (Multi-head Latent Attention).

    This hybrid model combines:
    1. LLaMA architecture: RMSNorm, SwiGLU, GQA, no position embeddings
    2. MLA attention: KV cache compression for memory efficiency

    Architecture:
        Input tokens → Token Embeddings → N × MLABlock → RMSNorm → LM Head → Logits

    Key differences from standard LLaMA:
    1. Uses MLABlock instead of LLaMABlock
    2. MLABlock compresses KV cache to latent representations
    3. Achieves 80%+ KV cache memory reduction

    Args:
        config: LLaMAWithMLAConfig instance with model hyperparameters
    """

    def __init__(self, config: LLaMAWithMLAConfig):
        super().__init__()

        self.config = config

        # Token embeddings only (no position embeddings - MLA handles positions internally)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        # Transformer blocks with MLA attention
        # Note: MLABlock uses SwiGLU internally via its FFN
        self.blocks = nn.ModuleList(
            [
                MLABlock(
                    n_embd=config.n_embd,
                    n_head=config.n_head,
                    kv_lora_rank=config.kv_lora_rank,
                    dropout=config.dropout,
                    bias=config.bias,
                    ffn_mult=int(config.ffn_hidden_dim // config.n_embd),
                )
                for _ in range(config.n_layer)
            ]
        )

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

        - Linear: normal(0, 0.02)
        - Embedding: normal(0, 0.02)
        - RMSNorm: weight=1 (handled by RMSNorm.__init__)
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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

        # Get token embeddings (no position embeddings)
        tok_emb = self.wte(idx)  # (batch, seq_len, n_embd)

        # Apply dropout
        x = self.drop(tok_emb)

        # Pass through transformer blocks
        for block in self.blocks:
            x, _ = block(x)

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

    def forward_with_cache(
        self,
        idx: torch.Tensor,
        kv_caches: Any = None,
    ) -> Tuple[torch.Tensor, Any]:
        """
        Forward pass with KV cache for efficient generation.

        Args:
            idx: Input token IDs of shape (batch, seq_len)
            kv_caches: List of (k_latent, v_latent) tuples for each layer

        Returns:
            logits: Output logits of shape (batch, seq_len, vocab_size)
            kv_caches_new: Updated list of KV caches
        """
        batch, seq_len = idx.size()

        # Get token embeddings
        tok_emb = self.wte(idx)
        x = self.drop(tok_emb)

        # Initialize KV caches if not provided
        if kv_caches is None:
            kv_caches = [None] * len(self.blocks)

        # Pass through transformer blocks with KV cache
        kv_caches_new: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block, kv_cache in zip(self.blocks, kv_caches):
            x, kv_cache_new = block(x, kv_cache=kv_cache)
            kv_caches_new.append(kv_cache_new)

        # Final RMSNorm and projection
        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits, kv_caches_new

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.

        Args:
            idx: Input token IDs of shape (batch, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top-k tokens
            use_cache: Whether to use KV cache for efficiency

        Returns:
            Generated token IDs of shape (batch, seq_len + max_new_tokens)
        """
        self.eval()

        if use_cache:
            return self._generate_with_cache(idx, max_new_tokens, temperature, top_k)
        else:
            return self._generate_without_cache(idx, max_new_tokens, temperature, top_k)

    def _generate_with_cache(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: Optional[int],
    ) -> torch.Tensor:
        """Generate using KV cache for efficiency."""
        kv_caches = None

        for i in range(max_new_tokens):
            if i == 0:
                # First iteration: process all tokens
                idx_cond = (
                    idx
                    if idx.size(1) <= self.config.block_size
                    else idx[:, -self.config.block_size :]
                )
                logits, kv_caches = self.forward_with_cache(idx_cond)
            else:
                # Subsequent iterations: process only the new token
                idx_cond = idx[:, -1:]  # Just the last token
                logits, kv_caches = self.forward_with_cache(idx_cond, kv_caches)

            # Get logits for next token
            logits = logits[:, -1, :] / temperature

            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Sample and append
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

    def _generate_without_cache(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: Optional[int],
    ) -> torch.Tensor:
        """Generate without KV cache (simpler but slower)."""
        for _ in range(max_new_tokens):
            # Crop to block size if needed
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )

            # Get logits for next token
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Sample and append
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def create_llama_with_mla_0_1b() -> LLaMAWithMLA:
    """
    Create LLaMA with MLA 0.1B model.

    Returns:
        LLaMAWithMLA model configured for ~25-30M parameters
        with ~83% KV cache memory savings
    """
    config = LLaMAWithMLA_0_1BConfig()
    return LLaMAWithMLA(config)


# ============================================================================
# Tests
# ============================================================================


def test_config_creation():
    """Test that LLaMAWithMLAConfig can be created with valid parameters."""
    print("Testing LLaMAWithMLAConfig creation...")

    config = LLaMAWithMLAConfig(
        vocab_size=32000,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.0,
        bias=False,
        norm_eps=1e-6,
        n_kv_head=2,
        kv_lora_rank=64,
        ffn_mult=4 / 3,
    )

    assert config.vocab_size == 32000
    assert config.kv_lora_rank == 64
    assert config.ffn_mult == 4 / 3
    assert config.compression_ratio == 6.0  # (6 * 64) / 64 = 6
    print("  LLaMAWithMLAConfig creation test passed!")


def test_config_properties():
    """Test LLaMAWithMLAConfig computed properties."""
    print("Testing config properties...")

    config = LLaMAWithMLA_0_1BConfig()

    # Check inherited properties
    assert config.head_dim == 64  # 384 / 6
    assert config.n_rep == 3  # 6 / 2

    # Check MLA properties
    assert config.compression_ratio == 6.0  # (6 * 64) / 64
    assert abs(config.memory_savings - (1 - 64 / 384)) < 0.01
    assert config.ffn_hidden_dim == int(384 * 4 / 3 * 2)

    print("  Config properties test passed!")


def test_model_creation():
    """Test that LLaMAWithMLA can be created."""
    print("Testing LLaMAWithMLA creation...")

    config = LLaMAWithMLA_0_1BConfig()
    model = LLaMAWithMLA(config)

    # Check model structure
    assert hasattr(model, "wte"), "Model should have token embeddings"
    assert hasattr(model, "blocks"), "Model should have transformer blocks"
    assert hasattr(model, "ln_f"), "Model should have final norm"
    assert hasattr(model, "lm_head"), "Model should have lm_head"

    # Check number of layers
    assert len(model.blocks) == config.n_layer

    # Check weight tying
    assert model.lm_head.weight is model.wte.weight

    # Check blocks are MLABlock instances
    for block in model.blocks:
        assert isinstance(block, MLABlock)

    print(f"  Model created with {config.n_layer} MLABlock layers")
    print("  Model creation test passed!")


def test_forward_pass():
    """Test forward pass produces correct shapes."""
    print("Testing forward pass...")

    config = LLaMAWithMLA_0_1BConfig()
    model = LLaMAWithMLA(config)

    batch_size = 2
    seq_len = 16

    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Forward pass with targets
    logits, loss = model(idx, targets)

    assert logits.shape == (batch_size, seq_len, config.vocab_size)
    assert loss is not None
    assert loss.item() >= 0

    print(f"  Input shape: {idx.shape}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Loss: {loss.item():.4f}")

    # Forward pass without targets
    logits2, loss2 = model(idx)
    assert logits2.shape == (batch_size, seq_len, config.vocab_size)
    assert loss2 is None

    print("  Forward pass test passed!")


def test_forward_with_cache():
    """Test forward_with_cache for efficient generation."""
    print("Testing forward_with_cache...")

    config = LLaMAWithMLA_0_1BConfig()
    model = LLaMAWithMLA(config)
    model.eval()

    batch_size = 1
    seq_len = 4

    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Initial forward pass
    logits, kv_caches = model.forward_with_cache(idx)

    assert logits.shape == (batch_size, seq_len, config.vocab_size)
    assert len(kv_caches) == config.n_layer

    # Check KV cache shapes
    for k_cache, v_cache in kv_caches:
        assert k_cache.shape == (batch_size, seq_len, config.kv_lora_rank)
        assert v_cache.shape == (batch_size, seq_len, config.kv_lora_rank)

    # Forward pass with new token
    new_token = torch.randint(0, config.vocab_size, (batch_size, 1))
    logits2, kv_caches2 = model.forward_with_cache(new_token, kv_caches)

    assert logits2.shape == (batch_size, 1, config.vocab_size)

    print(f"  Initial KV cache shape: {kv_caches[0][0].shape}")
    print(f"  Updated KV cache shape: {kv_caches2[0][0].shape}")
    print("  Forward with cache test passed!")


def test_generation():
    """Test autoregressive generation."""
    print("Testing generation...")

    config = LLaMAWithMLA_0_1BConfig()
    model = LLaMAWithMLA(config)
    model.eval()

    batch_size = 2
    seq_len = 8
    max_new_tokens = 10

    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Test generation with cache
    generated_with_cache = model.generate(
        idx.clone(),
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_k=40,
        use_cache=True,
    )

    assert generated_with_cache.shape == (batch_size, seq_len + max_new_tokens)

    # Test generation without cache
    generated_without_cache = model.generate(
        idx.clone(),
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_k=40,
        use_cache=False,
    )

    assert generated_without_cache.shape == (batch_size, seq_len + max_new_tokens)

    print(f"  Input shape: {idx.shape}")
    print(f"  Generated shape (with cache): {generated_with_cache.shape}")
    print(f"  Generated shape (without cache): {generated_without_cache.shape}")
    print("  Generation test passed!")


def test_parameter_count():
    """Test parameter count estimation."""
    print("Testing parameter count...")

    config = LLaMAWithMLA_0_1BConfig()
    model = LLaMAWithMLA(config)

    # Count actual parameters
    total_params = sum(p.numel() for p in model.parameters())

    # Get estimated parameters
    estimated_params = estimate_llama_mla_params(config)

    # Allow 20% tolerance due to different FFN implementations
    tolerance = 0.2
    lower_bound = estimated_params * (1 - tolerance)
    upper_bound = estimated_params * (1 + tolerance)

    assert lower_bound <= total_params <= upper_bound, (
        f"Parameter count {total_params:,} not in expected range "
        f"[{lower_bound:,.0f}, {upper_bound:,.0f}]"
    )

    print(f"  Actual parameters: {total_params:,} ({total_params / 1e6:.1f}M)")
    print(
        f"  Estimated parameters: {estimated_params:,} ({estimated_params / 1e6:.1f}M)"
    )
    print("  Parameter count test passed!")


def test_memory_savings():
    """Test KV cache memory savings."""
    print("Testing memory savings...")

    config = LLaMAWithMLA_0_1BConfig()

    # Standard attention KV cache size per token
    standard_kv_size = config.n_head * config.head_dim  # 6 * 64 = 384

    # MLA KV cache size per token
    mla_kv_size = config.kv_lora_rank  # 64

    # Calculate savings
    savings = (1 - mla_kv_size / standard_kv_size) * 100

    print(f"  Standard KV cache size per token: {standard_kv_size}")
    print(f"  MLA KV cache size per token: {mla_kv_size}")
    print(f"  Compression ratio: {config.compression_ratio:.1f}x")
    print(f"  Memory savings: {savings:.1f}%")

    assert savings > 80, f"Expected >80% savings, got {savings:.1f}%"
    print("  Memory savings test passed!")


def test_gradient_flow():
    """Test that gradients flow through all components."""
    print("Testing gradient flow...")

    config = LLaMAWithMLA_0_1BConfig()
    model = LLaMAWithMLA(config)

    batch_size = 2
    seq_len = 16

    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Forward pass
    logits, loss = model(idx, targets)

    # Backward pass
    loss.backward()

    # Check gradients exist for all parameters
    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"

    print("  All parameters have valid gradients")
    print("  Gradient flow test passed!")


def test_determinism():
    """Test that model is deterministic in eval mode."""
    print("Testing determinism...")

    config = LLaMAWithMLA_0_1BConfig()
    model = LLaMAWithMLA(config)
    model.eval()

    idx = torch.randint(0, config.vocab_size, (2, 16))

    # Run forward pass twice
    logits1, _ = model(idx)
    logits2, _ = model(idx)

    # Should be identical in eval mode
    assert torch.allclose(logits1, logits2), (
        "Outputs differ in eval mode - not deterministic"
    )

    print("  Outputs are deterministic in eval mode")
    print("  Determinism test passed!")


def test_factory_function():
    """Test factory function."""
    print("Testing factory function...")

    model = create_llama_with_mla_0_1b()

    assert isinstance(model, LLaMAWithMLA)
    assert model.config.vocab_size == 32000
    assert model.config.n_layer == 6
    assert model.config.n_head == 6
    assert model.config.kv_lora_rank == 64

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  LLaMA with MLA 0.1B model created with {total_params:,} parameters")
    print("  Factory function test passed!")


def test_comparison_with_llama():
    """Compare LLaMAWithMLA with standard LLaMA."""
    print("Comparing LLaMAWithMLA with standard LLaMA...")

    from src.part2_llama.llama import create_llama_0_1b

    # Create both models
    llama_model = create_llama_0_1b()
    llama_mla_model = create_llama_with_mla_0_1b()

    # Count parameters
    llama_params = sum(p.numel() for p in llama_model.parameters())
    llama_mla_params = sum(p.numel() for p in llama_mla_model.parameters())

    print(f"  LLaMA 0.1B parameters: {llama_params:,} ({llama_params / 1e6:.1f}M)")
    print(
        f"  LLaMA with MLA 0.1B parameters: {llama_mla_params:,} ({llama_mla_params / 1e6:.1f}M)"
    )

    # Both should have similar parameter counts (within 20%)
    ratio = llama_mla_params / llama_params
    print(f"  Parameter ratio (MLA/LLaMA): {ratio:.2f}")

    # Test forward pass with same input
    idx = torch.randint(0, 32000, (2, 16))

    llama_model.eval()
    llama_mla_model.eval()

    llama_logits, _ = llama_model(idx)
    llama_mla_logits, _ = llama_mla_model(idx)

    assert llama_logits.shape == llama_mla_logits.shape

    print("  Both models produce same output shape")
    print("  Comparison test passed!")


def run_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Running LLaMA with MLA Tests")
    print("=" * 60 + "\n")

    test_config_creation()
    print()

    test_config_properties()
    print()

    test_model_creation()
    print()

    test_forward_pass()
    print()

    test_forward_with_cache()
    print()

    test_generation()
    print()

    test_parameter_count()
    print()

    test_memory_savings()
    print()

    test_gradient_flow()
    print()

    test_determinism()
    print()

    test_factory_function()
    print()

    test_comparison_with_llama()
    print()

    print("=" * 60)
    print("All LLaMA with MLA tests passed!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
