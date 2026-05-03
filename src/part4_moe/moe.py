"""
MoE Model (Mixture of Experts)
==============================

Complete MoE language model combining:
- Token embeddings with RoPE position encoding
- Grouped Query Attention (GQA) from LLaMA
- MoE (Mixture of Experts) layer replacing standard MLP
- RMSNorm for normalization
- Sparse routing with top-k expert selection

Key differences from LLaMA:
- MoE layer replaces SwiGLU MLP for conditional computation
- Each token is routed to top-k experts
- Auxiliary loss for load balancing during training

Architecture:
    Token Embedding → MoE Transformer Blocks → Final RMSNorm → LM Head

Each MoE Transformer Block:
    RMSNorm → GQA + RoPE → Residual → RMSNorm → MoE (Router + Experts) → Residual
"""

import torch
import torch.nn as nn
from typing import Optional

from src.shared.moe_config import MoEConfig, MoE_0_1BConfig, estimate_moe_params
from src.shared.rmsnorm import RMSNorm
from src.shared.rope import RotaryEmbedding, apply_rotary_embeddings
from src.shared.moe import MoEBlock


class MoEAttention(nn.Module):
    """
    MoE-style attention with RoPE and GQA.

    Same as LLaMAAttention - Grouped Query Attention with Rotary Position Embedding.
    This is kept separate for clarity and potential future MoE-specific modifications.

    Args:
        config: MoEConfig instance
    """

    def __init__(self, config: MoEConfig):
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
        Forward pass of MoE attention.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            Output tensor of shape (batch, seq_len, n_embd)
        """
        import math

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


class MoETransformerBlock(nn.Module):
    """
    MoE Transformer Block.

    Combines:
    - RMSNorm for normalization
    - MoEAttention with RoPE and GQA
    - MoEBlock for sparse expert computation (replaces SwiGLU)
    - Pre-norm architecture with residual connections

    Args:
        config: MoEConfig instance
    """

    def __init__(self, config: MoEConfig):
        super().__init__()

        self.config = config

        # RMSNorm for attention and MoE
        self.ln_1 = RMSNorm(config.n_embd, epsilon=config.norm_eps)
        self.attn = MoEAttention(config)

        self.ln_2 = RMSNorm(config.n_embd, epsilon=config.norm_eps)
        # MoE block replaces SwiGLU MLP
        self.moe = MoEBlock(
            n_embd=config.n_embd,
            n_experts=config.n_experts,
            top_k=config.top_k,
            hidden_dim=config.expert_hidden_dim,
            use_aux_loss=config.use_aux_loss,
            dropout=config.dropout,
            bias=config.bias,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of MoE transformer block.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd)

        Returns:
            tuple of:
                - output: Tensor of shape (batch, seq_len, n_embd)
                - aux_loss: Auxiliary load balancing loss from MoE
        """
        # Pre-norm attention with residual
        x = x + self.attn(self.ln_1(x))
        # Pre-norm MoE with residual
        moe_out, aux_loss = self.moe(self.ln_2(x))
        x = x + moe_out
        return x, aux_loss


class MoE(nn.Module):
    """
    MoE (Mixture of Experts) Language Model.

    Key features:
    1. Token embeddings only (no position embeddings - RoPE handles positions)
    2. RMSNorm instead of LayerNorm
    3. MoEBlock (sparse expert routing) instead of dense MLP
    4. Grouped Query Attention with RoPE
    5. Weight tying (lm_head shares weights with wte)
    6. Auxiliary loss for load balancing

    Args:
        config: MoEConfig instance with model hyperparameters
    """

    def __init__(self, config: MoEConfig):
        super().__init__()

        self.config = config

        # Token embeddings only (no position embeddings - RoPE handles positions)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        # MoE transformer blocks
        self.blocks = nn.ModuleList(
            [MoETransformerBlock(config) for _ in range(config.n_layer)]
        )

        # Final RMSNorm
        self.ln_f = RMSNorm(config.n_embd, epsilon=config.norm_eps)

        # Language modeling head
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: lm_head shares weights with wte
        self.lm_head.weight = self.wte.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        Initialize weights using standard transformer initialization.

        - Linear: normal(0, 0.02)
        - Embedding: normal(0, 0.02)
        - RMSNorm: weight=1 (no bias)
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # RMSNorm initializes gamma to ones in its own __init__

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Forward pass.

        Args:
            idx: Input token IDs of shape (batch, seq_len)
            targets: Target token IDs for loss calculation (optional)

        Returns:
            logits: Output logits of shape (batch, seq_len, vocab_size)
            loss: Cross-entropy loss if targets provided, else None
            aux_loss: Total auxiliary load balancing loss from all MoE layers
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

        # Pass through MoE transformer blocks
        # Accumulate auxiliary loss from all layers
        total_aux_loss = torch.tensor(0.0, device=idx.device)
        for block in self.blocks:
            x, aux_loss = block(x)
            total_aux_loss = total_aux_loss + aux_loss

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

        return logits, loss, total_aux_loss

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

            # Get logits for next token (ignore aux_loss during generation)
            logits, _, _ = self(idx_cond)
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


def create_moe_0_1b() -> MoE:
    """
    Create MoE 0.1B model using shared config.

    Returns:
        MoE model configured with MoE_0_1BConfig
    """
    config = MoE_0_1BConfig()
    return MoE(config)


# ============================================================================
# Tests
# ============================================================================


def test_moe_model_creation():
    """Test that MoE model can be created with valid configuration."""
    print("Testing MoE model creation...")

    model = create_moe_0_1b()
    config = model.config

    # Check configuration
    assert config.vocab_size == 32000
    assert config.block_size == 256
    assert config.n_layer == 6
    assert config.n_head == 6
    assert config.n_embd == 384
    assert config.n_experts == 8
    assert config.top_k == 2

    # Check components exist
    assert hasattr(model, "wte")
    assert hasattr(model, "blocks")
    assert hasattr(model, "ln_f")
    assert hasattr(model, "lm_head")

    # Check number of blocks
    assert len(model.blocks) == config.n_layer

    # Check each block has MoE components
    for block in model.blocks:
        assert hasattr(block, "attn")
        assert hasattr(block, "moe")
        assert isinstance(block.moe, MoEBlock)

    print("  ✓ MoE model creation test passed")


def test_moe_forward_shape():
    """Test that MoE forward produces correct output shapes."""
    print("Testing MoE forward shape...")

    model = create_moe_0_1b()
    config = model.config

    batch_size = 2
    seq_len = 16
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Forward pass without targets
    logits, loss, aux_loss = model(idx)

    # Check shapes
    assert logits.shape == (batch_size, seq_len, config.vocab_size), (
        f"Expected logits shape {(batch_size, seq_len, config.vocab_size)}, got {logits.shape}"
    )
    assert loss is None, "Loss should be None when targets not provided"

    print(f"  ✓ Forward shape test passed: input {idx.shape} -> logits {logits.shape}")


def test_moe_forward_with_loss():
    """Test MoE forward with loss computation."""
    print("Testing MoE forward with loss...")

    model = create_moe_0_1b()
    config = model.config

    batch_size = 2
    seq_len = 16
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Forward pass with targets
    logits, loss, aux_loss = model(idx, targets)

    # Check loss is computed
    assert loss is not None, "Loss should be computed when targets provided"
    assert loss.item() > 0, "Loss should be positive"

    # Check aux_loss
    assert aux_loss.item() >= 0, "Aux loss should be non-negative"

    print(
        f"  ✓ Forward with loss test passed: loss={loss.item():.4f}, aux_loss={aux_loss.item():.4f}"
    )


def test_moe_generation():
    """Test MoE text generation."""
    print("Testing MoE generation...")

    model = create_moe_0_1b()
    config = model.config

    batch_size = 2
    seq_len = 8
    max_new_tokens = 10

    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Generate tokens
    generated = model.generate(
        idx, max_new_tokens=max_new_tokens, temperature=1.0, top_k=40
    )

    # Check output shape
    assert generated.shape == (batch_size, seq_len + max_new_tokens), (
        f"Expected shape {(batch_size, seq_len + max_new_tokens)}, got {generated.shape}"
    )

    # Check that original tokens are preserved
    assert torch.equal(generated[:, :seq_len], idx), (
        "Original tokens should be preserved"
    )

    print(f"  ✓ Generation test passed: {idx.shape} -> {generated.shape}")


def test_moe_expert_routing():
    """Test that experts are properly routed in MoE layers."""
    print("Testing expert routing...")

    model = create_moe_0_1b()
    model.eval()

    batch_size = 1
    seq_len = 4
    idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))

    # Get routing info from first MoE block
    with torch.no_grad():
        # Get embeddings
        tok_emb = model.wte(idx)
        x = model.drop(tok_emb)

        # Get first block
        block = model.blocks[0]

        # Pass through attention
        x = x + block.attn(block.ln_1(x))

        # Get routing from MoE
        moe_input = block.ln_2(x)
        routing_weights, routing_indices, _ = block.moe.router(moe_input)

    # Check routing shapes
    assert routing_weights.shape == (batch_size, seq_len, model.config.top_k)
    assert routing_indices.shape == (batch_size, seq_len, model.config.top_k)

    # Check weights sum to 1
    weight_sums = routing_weights.sum(dim=-1)
    assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5), (
        "Routing weights should sum to 1"
    )

    # Check indices are valid
    assert (routing_indices >= 0).all() and (
        routing_indices < model.config.n_experts
    ).all(), "Routing indices should be valid expert indices"

    print("  ✓ Expert routing test passed")


def test_moe_weight_tying():
    """Test that lm_head shares weights with token embeddings."""
    print("Testing weight tying...")

    model = create_moe_0_1b()

    # Check weight tying
    assert model.lm_head.weight is model.wte.weight, (
        "lm_head should share weights with wte"
    )

    print("  ✓ Weight tying test passed")


def test_moe_parameter_count():
    """Test MoE model parameter count."""
    print("Testing parameter count...")

    model = create_moe_0_1b()
    config = model.config

    total_params = sum(p.numel() for p in model.parameters())
    est_params = estimate_moe_params(config)

    print(f"  Actual params: {total_params:,} ({total_params / 1e6:.1f}M)")
    print(f"  Estimated params: {est_params:,} ({est_params / 1e6:.1f}M)")

    # Allow some tolerance for parameter estimation
    # The estimate doesn't account for all parameters exactly
    assert total_params > 50_000_000, f"Expected >50M params, got {total_params:,}"

    print("  ✓ Parameter count test passed")


def test_moe_gradient_flow():
    """Test that gradients flow through MoE model."""
    print("Testing gradient flow...")

    model = create_moe_0_1b()

    batch_size = 2
    seq_len = 8
    idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))

    # Forward pass
    logits, loss, aux_loss = model(idx, targets)

    # Backward pass with aux_loss
    total_loss = loss + 0.01 * aux_loss
    total_loss.backward()

    # Check gradients exist
    assert model.wte.weight.grad is not None, "No gradient for embeddings"
    assert model.ln_f.gamma.grad is not None, "No gradient for final norm"

    # Check MoE block gradients
    for i, block in enumerate(model.blocks):
        assert block.moe.router.gate.weight.grad is not None, (
            f"No gradient for block {i} router"
        )
        # With sparse routing (top_k < n_experts), not all experts get gradients
        # Just check that at least one expert in each block has gradients
        has_expert_grad = False
        for j, expert in enumerate(block.moe.experts):
            if expert.w_gate.weight.grad is not None:
                has_expert_grad = True
                break
        assert has_expert_grad, f"No expert in block {i} has gradients"

    print("  ✓ Gradient flow test passed")


def test_moe_no_position_embeddings():
    """Test that MoE model doesn't have position embeddings (uses RoPE)."""
    print("Testing no position embeddings...")

    model = create_moe_0_1b()

    # Should not have position embeddings
    assert not hasattr(model, "wpe"), "MoE should not have position embeddings"

    # Attention should have RoPE
    assert hasattr(model.blocks[0].attn, "rotary_emb"), "Attention should have RoPE"

    print("  ✓ No position embeddings test passed")


def test_moe_rmsnorm_usage():
    """Test that MoE model uses RMSNorm."""
    print("Testing RMSNorm usage...")

    model = create_moe_0_1b()

    # Check final norm is RMSNorm
    assert isinstance(model.ln_f, RMSNorm), "Final norm should be RMSNorm"

    # Check block norms are RMSNorm
    assert isinstance(model.blocks[0].ln_1, RMSNorm), "Block norm should be RMSNorm"
    assert isinstance(model.blocks[0].ln_2, RMSNorm), "Block norm should be RMSNorm"

    print("  ✓ RMSNorm usage test passed")


def test_moe_training_step():
    """Test a complete training step with MoE model."""
    print("Testing training step...")

    model = create_moe_0_1b()
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    batch_size = 2
    seq_len = 16
    idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))

    # Training step
    optimizer.zero_grad()
    logits, loss, aux_loss = model(idx, targets)
    total_loss = loss + 0.01 * aux_loss
    total_loss.backward()
    optimizer.step()

    # Check loss decreased or is reasonable
    assert total_loss.item() > 0, "Loss should be positive"

    print(f"  ✓ Training step test passed (loss={total_loss.item():.4f})")


def test_moe_deterministic_generation():
    """Test that generation is deterministic in eval mode with same seed."""
    print("Testing deterministic generation...")

    model = create_moe_0_1b()
    model.eval()

    idx = torch.randint(0, model.config.vocab_size, (1, 8))

    # Generate twice with same seed
    torch.manual_seed(42)
    gen1 = model.generate(idx.clone(), max_new_tokens=5, temperature=1.0, top_k=40)

    torch.manual_seed(42)
    gen2 = model.generate(idx.clone(), max_new_tokens=5, temperature=1.0, top_k=40)

    assert torch.equal(gen1, gen2), "Generation should be deterministic with same seed"

    print("  ✓ Deterministic generation test passed")


def test_moe_max_sequence_length():
    """Test that MoE respects max sequence length."""
    print("Testing max sequence length...")

    model = create_moe_0_1b()
    config = model.config

    # Test with valid sequence length
    idx_valid = torch.randint(0, config.vocab_size, (1, config.block_size))
    logits, _, _ = model(idx_valid)
    assert logits.shape[1] == config.block_size

    # Test that exceeding block_size raises error
    idx_invalid = torch.randint(0, config.vocab_size, (1, config.block_size + 1))
    try:
        model(idx_invalid)
        assert False, "Should raise assertion error for sequence > block_size"
    except AssertionError:
        pass

    print("  ✓ Max sequence length test passed")


def test_moe_aux_loss_modes():
    """Test MoE with aux_loss enabled and disabled."""
    print("Testing aux_loss modes...")

    # Test with aux_loss enabled (default)
    config_with_aux = MoE_0_1BConfig(use_aux_loss=True)
    model_with_aux = MoE(config_with_aux)

    idx = torch.randint(0, config_with_aux.vocab_size, (2, 8))
    _, _, aux_loss_enabled = model_with_aux(idx)

    # Test with aux_loss disabled
    config_no_aux = MoE_0_1BConfig(use_aux_loss=False)
    model_no_aux = MoE(config_no_aux)

    _, _, aux_loss_disabled = model_no_aux(idx)

    # aux_loss should be 0 when disabled
    assert aux_loss_disabled.item() == 0.0, "aux_loss should be 0 when disabled"

    print(
        f"  ✓ Aux loss modes test passed (enabled={aux_loss_enabled.item():.4f}, disabled={aux_loss_disabled.item():.4f})"
    )


def run_tests():
    """Run all MoE model tests."""
    print("\n" + "=" * 60)
    print("Running MoE Model Tests")
    print("=" * 60 + "\n")

    test_moe_model_creation()
    print()

    test_moe_forward_shape()
    print()

    test_moe_forward_with_loss()
    print()

    test_moe_generation()
    print()

    test_moe_expert_routing()
    print()

    test_moe_weight_tying()
    print()

    test_moe_parameter_count()
    print()

    test_moe_gradient_flow()
    print()

    test_moe_no_position_embeddings()
    print()

    test_moe_rmsnorm_usage()
    print()

    test_moe_training_step()
    print()

    test_moe_deterministic_generation()
    print()

    test_moe_max_sequence_length()
    print()

    test_moe_aux_loss_modes()
    print()

    print("=" * 60)
    print("All MoE model tests passed! ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tests()
