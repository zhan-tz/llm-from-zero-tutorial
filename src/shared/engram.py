"""
Engram Components
==================

Core components for Engram (conditional memory) architecture.
Includes N-gram hashing, multi-head embedding, context-aware gating, and Engram block.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple


class NgramHashMapping:
    """N-gram hashing with multi-head lookup.

    Extracts N-grams from token sequences and hashes them to table indices
    using simple modulo hashing (not XOR multiplicative hash).
    """

    def __init__(
        self,
        layer_ids: List[int],
        max_ngram_size: int = 3,
        n_head_per_ngram: int = 8,
        table_size: int = 10000,
    ):
        """Initialize N-gram hashing module.

        Args:
            layer_ids: Layer indices that use Engram
            max_ngram_size: Maximum N-gram size (extract 2-gram to n-gram)
            n_head_per_ngram: Number of hash heads per N-gram order
            table_size: Size of each hash table
        """
        self.layer_ids = layer_ids
        self.max_ngram_size = max_ngram_size
        self.n_head_per_ngram = n_head_per_ngram
        self.table_size = table_size

        # Create layer-specific hash multipliers (prime numbers for better distribution)
        # Each layer and each head gets a different multiplier
        self._init_multipliers()

    def _init_multipliers(self):
        """Initialize hash multipliers for each layer and head."""
        # Use prime numbers as multipliers
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
        num_multipliers = (
            len(self.layer_ids) * (self.max_ngram_size - 1) * self.n_head_per_ngram
        )

        self.multipliers = []
        idx = 0
        for _ in self.layer_ids:
            for ngram_order in range(2, self.max_ngram_size + 1):
                for head in range(self.n_head_per_ngram):
                    multiplier = primes[idx % len(primes)]
                    self.multipliers.append(multiplier)
                    idx += 1

    def hash(self, input_ids: torch.Tensor, layer_id: int) -> Dict[int, torch.Tensor]:
        """Hash N-grams from input sequence.

        Args:
            input_ids: Token IDs, shape (batch, seq_len)
            layer_id: Layer index for Engram (must be in layer_ids)

        Returns:
            Dictionary mapping n-gram order to hash indices tensor
            Each tensor has shape (batch, seq_len - n + 1, n_head_per_ngram)
        """
        batch_size, seq_len = input_ids.shape

        result = {}
        for n in range(2, self.max_ngram_size + 1):
            # Extract N-grams using unfold
            ngrams = input_ids.unfold(1, n, 1)  # (batch, seq-n+1, n)

            # Flatten for hashing: (batch * (seq-n+1), n)
            ngrams_flat = ngrams.view(batch_size, -1, n)

            # Compute hash for each head
            hashes_per_head = []
            for head in range(self.n_head_per_ngram):
                # Get multiplier for this layer, n-gram order, and head
                idx = self.layer_ids.index(layer_id)
                head_idx = (
                    idx * (self.max_ngram_size - 1) * self.n_head_per_ngram + head
                )
                multiplier = self.multipliers[head_idx % len(self.multipliers)]

                # Simple modulo hash: hash = sum(tokens * multipliers) % table_size
                # (batch, n) -> (batch, n)
                hash_sum = (ngrams_flat * multiplier).sum(dim=-1)
                hash_idx = torch.fmod(hash_sum, self.table_size).long()
                hashes_per_head.append(hash_idx)

            # Stack heads: (n_head, batch, seq-n+1) -> (batch, seq-n+1, n_head)
            hashes_all_heads = torch.stack(hashes_per_head, dim=-1).permute(1, 2, 0)

            result[n] = hashes_all_heads

        return result


class MultiHeadEmbedding:
    """Multi-head embedding table for Engram memory.

    Looks up embeddings from hash indices and concatenates all heads and orders.
    """

    def __init__(
        self,
        ngram_size: int = 3,
        n_head_per_ngram: int = 8,
        n_embed_per_head: int = 64,
        table_size: int = 10000,
    ):
        """Initialize multi-head embedding.

        Args:
            ngram_size: Maximum N-gram size
            n_head_per_ngram: Number of hash heads per N-gram order
            n_embed_per_head: Embedding dimension per head
            table_size: Size of each hash table
        """
        self.ngram_size = ngram_size
        self.n_head_per_ngram = n_head_per_ngram
        self.n_embed_per_head = n_embed_per_head

        # Create embedding table for each N-gram order and each head
        # Total tables = (ngram_size - 1) * n_head_per_ngram
        n_tables = (ngram_size - 1) * n_head_per_ngram

        # Each embedding: (table_size, n_embed_per_head)
        # Combine all: (n_tables, table_size, n_embed_per_head)
        self.embeddings = nn.Parameter(
            torch.randn(table_size, n_embed_per_head) * 0.02  # Small initialization
        )

    def forward(self, hash_indices: Dict[int, torch.Tensor]) -> torch.Tensor:
        """Look up embeddings from hash indices.

        Args:
            hash_indices: Dictionary mapping n-gram order to hash indices
                Each tensor shape: (batch, seq_len - n + 1, n_head_per_ngram)

        Returns:
            Concatenated embeddings, shape (batch, seq_len, total_memory_dim)
            where total_memory_dim = (ngram_size - 1) * n_head_per_ngram * n_embed_per_head
        """
        embeddings_list = []
        for n in range(2, self.ngram_size + 1):
            if n not in hash_indices:
                continue

            # Get hash indices for this N-gram order: (batch, seq, n_head)
            indices = hash_indices[n]  # (batch, seq_n+1, n_head)

            # Look up: (batch, seq_n+1, n_head) -> (batch, seq_n+1, n_head, embed)
            # Embedding has shape (table_size, embed)
            # Gather: For each (batch, seq, head), lookup embedding from table
            batch_size, seq_len_n, num_heads = indices.shape
            # Flatten gather indices
            flat_indices = indices.view(-1)  # (batch * seq * head)

            # Gather embeddings
            emb = self.embeddings[flat_indices]  # (batch * seq * head, embed)
            emb = emb.view(batch_size, seq_len_n, num_heads, -1)

            embeddings_list.append(emb)

        # Concatenate all N-gram orders: list of (batch, seq_n, n_head, embed)
        # Concatenate along embed dimension
        # First align sequences by padding (each N-gram order has different seq length)
        max_seq_len = max(emb.shape[1] for emb in embeddings_list)

        # Pad all embeddings to same seq length
        padded_embeddings = []
        for emb in embeddings_list:
            _, seq_len, num_heads, embed_dim = emb.shape
            pad_len = max_seq_len - seq_len

            if pad_len > 0:
                # Pad at the end (N-grams are extracted from prefix)
                # Shape: (batch, seq_len, n_head, embed)
                # Pad: (batch, pad_len, n_head, embed)
                padding = torch.zeros(
                    emb.shape[0],
                    pad_len,
                    num_heads,
                    embed_dim,
                    device=emb.device,
                    dtype=emb.dtype,
                )
                emb = torch.cat([emb, padding], dim=1)

            padded_embeddings.append(emb)

        # Stack: (ngram_orders, batch, max_seq_len, n_head, embed)
        stacked = torch.stack(padded_embeddings, dim=0)

        # Flatten: (batch, max_seq_len, ngram_orders * n_head * embed)
        batch_size, max_seq_len, _, num_heads, embed_dim = stacked.shape

        result = stacked.permute(1, 0, 2, 3).contiguous()
        result = result.view(batch_size, max_seq_len, -1)

        return result


class ContextAwareGating(nn.Module):
    """Context-aware gating for Engram memory.

    Uses RMSNorm and sigmoid to gate memory retrieval based on hidden states.
    """

    def __init__(self, hidden_size: int, memory_dim: int):
        """Initialize context-aware gating.

        Args:
            hidden_size: Hidden state dimension
            memory_dim: Memory embedding dimension
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.memory_dim = memory_dim

        # Project hidden state to gate key
        self.key_proj = nn.Linear(hidden_size, memory_dim, bias=False)

        # Store last gate values for debugging/verification
        self.last_gates = None

    def forward(self, hidden: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Apply gating to memory based on hidden state.

        Args:
            hidden: Hidden states, shape (batch, seq, hidden_size)
            memory: Memory embeddings, shape (batch, seq, memory_dim)

        Returns:
            Gated memory, shape (batch, seq, memory_dim)
        """
        # Compute gate: sigmoid(hidden @ key / sqrt(hidden_size))
        key = self.key_proj(hidden)  # (batch, seq, memory_dim)

        # Normalize by hidden dimension (avoid scaling issues)
        gate = torch.sigmoid(key / (self.hidden_size**0.5))

        # Store for verification
        self.last_gates = gate

        # Apply gate: gate * memory
        gated = gate * memory

        return gated


class EngramBlock(nn.Module):
    """Engram memory block combining N-gram hashing, embedding, and gating.

    Replaces or augments standard transformer attention in specified layers.
    """

    def __init__(self, config, layer_id: int):
        """Initialize Engram block.

        Args:
            config: Engram configuration
            layer_id: Layer index for this block
        """
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.n_embd = config.n_embd
        self.memory_dim = config.total_memory_dim

        # Initialize components
        self.hasher = NgramHashMapping(
            layer_ids=config.engram_layer_ids,
            max_ngram_size=config.ngram_size,
            n_head_per_ngram=config.n_head_per_ngram,
            table_size=config.memory_table_size,
        )

        self.embedding = MultiHeadEmbedding(
            ngram_size=config.ngram_size,
            n_head_per_ngram=config.n_head_per_ngram,
            n_embed_per_head=config.n_embed_per_head,
            table_size=config.memory_table_size,
        )

        self.gating = ContextAwareGating(
            hidden_size=config.n_embd, memory_dim=config.memory_dim
        )

        # Fusion layer: combine hidden + memory -> hidden
        self.fusion = nn.Linear(
            config.n_embd + config.memory_dim, config.n_embd, bias=False
        )

    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through Engram block.

        Args:
            hidden: Hidden states from previous layer, shape (batch, seq, n_embd)
            input_ids: Original token IDs, shape (batch, seq)

        Returns:
            Updated hidden states, shape (batch, seq, n_embd)
        """
        # Hash input_ids
        hash_indices = self.hasher.hash(input_ids, self.layer_id)

        # Lookup embeddings
        memory = self.embedding(hash_indices)  # (batch, seq, memory_dim)

        # Gate memory based on hidden states
        gated = self.gating(hidden, memory)  # (batch, seq, memory_dim)

        # Fuse: concat(hidden, gated) -> projection -> hidden
        # (batch, seq, n_embd + memory_dim) -> (batch, seq, n_embd)
        combined = torch.cat([hidden, gated], dim=-1)
        fused = self.fusion(combined)

        return fused
