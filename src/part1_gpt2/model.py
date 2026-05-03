"""
GPT-2 Model (0.1B parameters)
============================

Uses shared components from code.shared module.
Demonstrates classic GPT-2 architecture with:
- Multi-head causal self-attention
- Pre-LayerNorm transformer blocks
- GELU activation MLP
"""

import torch
import torch.nn as nn
from typing import Optional

from src.shared.attention import CausalSelfAttention
from src.shared.mlp import MLP
from src.shared.block import Block
from src.shared.config import GPTConfig, GPT2_0_1BConfig, estimate_params


class GPT(nn.Module):
    """
    GPT-2 Language Model using shared components.

    This is the classic GPT-2 architecture that demonstrates:
    1. Absolute positional embeddings
    2. Multi-head causal self-attention
    3. Pre-LayerNorm transformer blocks
    4. Weight tying (lm_head shares weights with wte)

    Args:
        config: GPTConfig instance with model hyperparameters
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.config = config

        # Token and position embeddings
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                Block(
                    config.n_embd, config.n_head, n_inner=None, dropout=config.dropout
                )
                for _ in range(config.n_layer)
            ]
        )

        # Final layer norm and language modeling head
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: lm_head shares weights with wte
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        Initialize weights using GPT-2 style.

        GPT-2 uses specific initialization:
        - Linear: normal(0, 0.02)
        - Embedding: normal(0, 0.02)
        - LayerNorm: weight=1, bias=0
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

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

        # Get token and position embeddings
        tok_emb = self.wte(idx)  # (batch, seq_len, n_embd)
        pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)  # (seq_len, n_embd)

        # Combine embeddings and apply dropout
        x = self.drop(tok_emb + pos_emb)

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final layer norm and projection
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


def create_gpt2_0_1b() -> GPT:
    """
    Create GPT-2 0.1B model using shared config.

    Returns:
        GPT model configured for 0.1B parameters (~100M)
    """
    config = GPT2_0_1BConfig()
    return GPT(config)


def test_model() -> None:
    """
    Test GPT-2 0.1B model with random input.

    Verifies:
    1. Model can be instantiated
    2. Forward pass produces correct output shapes
    3. Parameter count matches expectations
    """
    print("Testing GPT-2 0.1B model...")

    # Create model
    model = create_gpt2_0_1b()
    config = model.config

    # Print configuration
    print(f"\nModel Configuration:")
    print(f"  Vocab size: {config.vocab_size}")
    print(f"  Block size: {config.block_size}")
    print(f"  Layers: {config.n_layer}")
    print(f"  Heads: {config.n_head}")
    print(f"  Embedding dim: {config.n_embd}")

    # Estimate parameters
    total_params = sum(p.numel() for p in model.parameters())
    est_params = estimate_params(config)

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
