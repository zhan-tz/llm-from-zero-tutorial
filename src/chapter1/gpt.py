"""
GPT Model Module
================

Full GPT model with token and position embeddings,
stacked transformer blocks, and output projection.
"""

import torch
import torch.nn as nn

try:
    from .block import Block
except ImportError:
    from block import Block


class GPT(nn.Module):
    """
    GPT (Generative Pre-trained Transformer) model.

    Args:
        vocab_size: Size of the vocabulary
        block_size: Maximum sequence length (context window)
        n_layer: Number of transformer blocks
        n_head: Number of attention heads
        n_embd: Embedding dimension
        n_inner: Hidden dimension for MLP (default: 4 * n_embd)
        dropout: Dropout probability (optional)
    """

    def __init__(
        self, vocab_size, block_size, n_layer, n_head, n_embd, n_inner=None, dropout=0.0
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)

        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, n_inner, dropout) for _ in range(n_layer)]
        )

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights using GPT-2 style initialization."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, idx):
        """
        Forward pass of GPT model.

        Args:
            idx: Input token IDs of shape (batch, seq_len)

        Returns:
            logits: Output logits of shape (batch, seq_len, vocab_size)
        """
        batch, seq_len = idx.shape
        assert seq_len <= self.block_size, (
            f"Sequence length {seq_len} exceeds block size {self.block_size}"
        )

        tok_emb = self.wte(idx)
        pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)

        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate text autoregressively.

        Args:
            idx: Input token IDs of shape (batch, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Top-k sampling (if None, use greedy)

        Returns:
            Generated token IDs of shape (batch, seq_len + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            idx_crop = (
                idx if idx.size(1) <= self.block_size else idx[:, -self.block_size :]
            )

            logits = self(idx_crop)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def test_gpt():
    """Test the GPT model with random input."""
    print("Testing GPT Model...")

    vocab_size = 50304
    block_size = 256
    n_layer = 6
    n_head = 4
    n_embd = 128
    batch_size = 2
    seq_len = 16

    model = GPT(vocab_size, block_size, n_layer, n_head, n_embd)
    idx = torch.randint(0, vocab_size, (batch_size, seq_len))

    logits = model(idx)

    expected_shape = (batch_size, seq_len, vocab_size)
    assert logits.shape == expected_shape, (
        f"Expected shape {expected_shape}, got {logits.shape}"
    )
    print(f"Logits shape correct: {logits.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    model.eval()
    generated = model.generate(idx, max_new_tokens=5, temperature=1.0)
    assert generated.shape == (batch_size, seq_len + 5), (
        f"Expected shape {(batch_size, seq_len + 5)}, got {generated.shape}"
    )
    print(f"Generation works: generated 5 tokens")

    print("All tests passed!")


if __name__ == "__main__":
    test_gpt()
