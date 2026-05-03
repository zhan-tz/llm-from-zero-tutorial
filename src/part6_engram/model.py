"""
Engram Model (Fixed version with working integration)
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from src.shared.engram_config import (
    EngramConfig,
    Engram_0_1BConfig,
    estimate_engram_params,
)
from src.shared.engram import EngramBlock
from src.shared.rmsnorm import RMSNorm
from src.shared.block import CausalSelfAttention
from src.shared.mlp import MLP


class Engram(nn.Module):
    """
    Engram Language Model (Fixed version).

    Architecture:
        Input tokens → Token Embeddings → N × EngramBlock → RMSNorm → LM Head → Logits

    Key features:
        - Engram memory blocks in specified layers
        - Simplified standard blocks for other layers
        - Context-aware gating
        - Weight tying

    Args:
        config: Engram configuration
    """

    def __init__(self, config: EngramConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)

        # Transformer blocks
        self.blocks = nn.ModuleList()
        for layer_idx in range(config.n_layer):
            if layer_idx in config.engram_layer_ids:
                # Engram layer with conditional memory
                block = EngramBlock(config, layer_idx)
            else:
                # Standard block - create directly with correct params
                # Use CausalSelfAttention with config parameters
                block = nn.ModuleDict(
                    {
                        "ln1": RMSNorm(config.n_embd, epsilon=config.norm_eps),
                        "attn": CausalSelfAttention(
                            config.n_embd, config.n_head, config.dropout
                        ),
                        "ln2": RMSNorm(config.n_embd, epsilon=config.norm_eps),
                        "mlp": MLP(config.n_embd, 4 * config.n_embd, config.dropout),
                    }
                )
            self.blocks.append(block)

        # Final RMSNorm
        self.ln_f = RMSNorm(config.n_embd, epsilon=config.norm_eps)

        # Language modeling head
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.wte.weight

        # Dropout
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len = idx.size()

        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block size {self.config.block_size}"
            )

        x = self.wte(idx)
        x = self.drop(x)

        for block in self.blocks:
            if isinstance(block, EngramBlock):
                # Engram block: needs input_ids for hashing
                x = block(x, idx)
            else:
                # Standard block: forward without extra args
                x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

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
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 40,
    ) -> torch.Tensor:
        batch_size, seq_len = idx.size()

        for _ in range(max_new_tokens):
            logits, _ = self(idx)

            logits = logits[:, -1, :]

            if temperature > 0:
                logits = logits / temperature

            if top_k < logits.size(-1):
                top_k_values, top_k_indices = torch.topk(logits, top_k)
                full_logits = torch.full_like(logits, float("-inf"))
                full_logits.scatter_(1, top_k_indices, top_k_values)
                logits = full_logits

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)

        return idx


def create_engram_0_1b_fixed() -> Engram:
    """Create Engram 0.1B model configuration and instance."""
    config = Engram_0_1BConfig()
    model = Engram(config)

    # Print parameter count
    total_params = estimate_engram_params(config)
    print(f"Engram-0.1B model (fixed): ~{total_params / 1e6:.1f}M parameters")

    return model
