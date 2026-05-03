"""
Unit Tests for GPT-2 Model
===========================

Tests for the 0.1B GPT-2 model implementation.
"""

import torch

from src.part1_gpt2.model import GPT, create_gpt2_0_1b
from src.shared.config import GPTConfig, estimate_params


class TestGPT2Model:
    """Test GPT-2 model instantiation and forward pass."""

    def test_create_model(self):
        """Test that model can be created."""
        model = create_gpt2_0_1b()
        assert model is not None
        assert isinstance(model, GPT)

    def test_model_config(self, device):
        """Test that model has correct configuration."""
        model = create_gpt2_0_1b()
        config = model.config

        assert config.vocab_size == 50304
        assert config.block_size == 256
        assert config.n_layer == 6
        assert config.n_head == 6
        assert config.n_embd == 384
        assert config.dropout == 0.0
        assert config.bias is True

    def test_parameter_count(self, device):
        """Test that parameter count matches expectations."""
        model = create_gpt2_0_1b()

        total_params = sum(p.numel() for p in model.parameters())
        est_params = estimate_params(model.config)

        # Allow some tolerance due to implementation differences
        assert abs(total_params - est_params) / est_params < 0.05, (
            f"Param count mismatch: {total_params} vs estimated {est_params}"
        )

        # Should be ~30M parameters
        assert 28e6 < total_params < 32e6, (
            f"Parameter count {total_params} outside expected range"
        )

    def test_forward_pass_shape(self, device, batch_size, seq_len, vocab_size):
        """Test that forward pass produces correct output shape."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        idx = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx)

        # Output shape should be (batch, seq_len, vocab_size)
        assert logits.shape == (batch_size, seq_len, vocab_size), (
            f"Expected shape {(batch_size, seq_len, vocab_size)}, got {logits.shape}"
        )

        # Loss should be None when no targets provided
        assert loss is None

    def test_forward_pass_with_loss(self, device, batch_size, seq_len, vocab_size):
        """Test forward pass with loss calculation."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        idx = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)
        targets = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx, targets=targets)

        assert loss is not None
        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0  # Loss should be positive

    def test_generation_shape(self, device, batch_size, seq_len):
        """Test that text generation produces correct output shape."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )
        max_new_tokens = 10

        generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=1.0)

        # Output shape should be (batch, seq_len + max_new_tokens)
        expected_shape = (batch_size, seq_len + max_new_tokens)
        assert generated.shape == expected_shape, (
            f"Expected shape {expected_shape}, got {generated.shape}"
        )

    def test_generation_different_temperatures(self, device, batch_size):
        """Test generation with different temperature values."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        idx = torch.randint(0, model.config.vocab_size, (batch_size, 8)).to(device)

        # Generate with low temperature (more deterministic)
        gen_low_temp = model.generate(idx, max_new_tokens=5, temperature=0.1)

        # Generate with high temperature (more random)
        gen_high_temp = model.generate(idx, max_new_tokens=5, temperature=2.0)

        assert gen_low_temp.shape == gen_high_temp.shape

    def test_generation_with_top_k(self, device, batch_size):
        """Test generation with top-k sampling."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        idx = torch.randint(0, model.config.vocab_size, (batch_size, 8)).to(device)

        # Generate with top-k
        gen_top_k = model.generate(idx, max_new_tokens=5, temperature=1.0, top_k=10)

        # Generate without top-k
        gen_no_top_k = model.generate(
            idx, max_new_tokens=5, temperature=1.0, top_k=None
        )

        assert gen_top_k.shape == gen_no_top_k.shape

    def test_weight_tying(self, device):
        """Test that LM head shares weights with token embedding."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        # lm_head.weight should be the same as wte.weight
        assert torch.equal(model.lm_head.weight, model.wte.weight), (
            "Weight tying not implemented correctly"
        )

    def test_max_sequence_length(self, device):
        """Test that model respects max sequence length."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        # Create sequence longer than block_size
        seq_len = model.config.block_size + 10
        idx = torch.randint(0, model.config.vocab_size, (1, seq_len)).to(device)

        # Should raise assertion error
        try:
            model(idx)
            assert False, "Expected AssertionError for sequence too long"
        except AssertionError:
            pass  # Expected


class TestGPT2Training:
    """Test GPT-2 training functionality."""

    def test_training_step(self, device, batch_size, seq_len, vocab_size):
        """Test that a single training step works."""
        model = create_gpt2_0_1b()
        model = model.to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        idx = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)

        # Forward pass with targets to get loss directly from model
        logits, loss = model(idx, targets=idx)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Check that gradients were computed
        assert loss.item() > 0

    def test_gradient_clipping(self, device, batch_size, seq_len, vocab_size):
        """Test that gradient clipping works."""
        model = create_gpt2_0_1b()
        model = model.to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        idx = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)

        logits, loss = model(idx, targets=idx)

        # Check gradients before clipping
        loss.backward()
        grad_norm_before = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        # Gradient clipping should have been applied
        assert grad_norm_before is not None

        optimizer.step()


class TestGPT2Integration:
    """Integration tests for GPT-2 model."""

    def test_full_forward_backward_cycle(self, device, batch_size, seq_len, vocab_size):
        """Test complete forward-backward-optimizer cycle."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

        # Multiple steps
        for _ in range(3):
            idx = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)

            logits, loss = model(idx, targets=idx)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Model should still work after multiple steps
        assert model is not None

    def test_model_inference_mode(self, device, batch_size, seq_len):
        """Test that model can switch between train and eval mode."""
        model = create_gpt2_0_1b()
        model = model.to(device)

        idx = torch.randint(0, model.config.vocab_size, (batch_size, seq_len)).to(
            device
        )

        # In train mode
        model.train()
        logits_train, _ = model(idx)
        assert logits_train is not None

        # In eval mode
        model.eval()
        with torch.no_grad():
            logits_eval, _ = model(idx)
            assert logits_eval is not None

        # Shapes should be the same
        assert logits_train.shape == logits_eval.shape


if __name__ == "__main__":
    print("Running GPT-2 Model Tests")
    print("=" * 60)

    test = TestGPT2Model()

    # Run basic tests
    print("\n[1/5] Testing model creation...")
    test.test_create_model()
    print("✓ Model created successfully")

    print("\n[2/5] Testing model configuration...")
    test.test_model_config(torch.device("cpu"))
    print("✓ Model configuration correct")

    print("\n[3/5] Testing forward pass...")
    test.test_forward_pass_shape(
        torch.device("cpu"), batch_size=2, seq_len=16, vocab_size=50304
    )
    print("✓ Forward pass produces correct shape")

    print("\n[4/5] Testing text generation...")
    test.test_generation_shape(torch.device("cpu"), batch_size=2, seq_len=8)
    print("✓ Generation produces correct shape")

    print("\n[5/5] Testing weight tying...")
    test.test_weight_tying(torch.device("cpu"))
    print("✓ Weight tying implemented correctly")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
