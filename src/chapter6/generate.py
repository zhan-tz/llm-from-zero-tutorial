"""
Text Generation Utilities
=========================

Various sampling strategies for text generation.
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from chapter3.model import GPT
from chapter4.data_processor import SimpleTokenizer


@torch.no_grad()
def generate_text(
    model: GPT,
    tokenizer: SimpleTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    device: str = "auto",
) -> Tuple[str, float]:
    """
    Generate text from a prompt.

    Args:
        model: GPT model
        tokenizer: Tokenizer
        prompt: Input prompt
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature
        top_k: If set, only sample from top-k tokens
        top_p: If set, use nucleus sampling
        device: Device to use

    Returns:
        Tuple of (generated_text, generation_time)
    """
    import time

    # Setup device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    # Tokenize prompt
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    # Generate
    start_time = time.time()

    for _ in range(max_new_tokens):
        # Crop to block size
        idx_cond = (
            idx
            if idx.size(1) <= model.config.block_size
            else idx[:, -model.config.block_size :]
        )

        # Get predictions
        logits, _ = model(idx_cond)

        # Focus on last time step
        logits = logits[:, -1, :] / temperature

        # Apply top-k filtering
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")

        # Apply top-p (nucleus) filtering
        if top_p is not None:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                ..., :-1
            ].clone()
            sorted_indices_to_remove[..., 0] = 0

            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits[indices_to_remove] = -float("Inf")

        # Sample
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)

        # Append
        idx = torch.cat((idx, idx_next), dim=1)

    gen_time = time.time() - start_time

    # Decode
    generated_tokens = idx[0].tolist()
    generated_text = tokenizer.decode(generated_tokens)

    return generated_text, gen_time


def sample_tokens(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> torch.Tensor:
    """
    Sample tokens from logits with various strategies.

    Args:
        logits: Logits of shape (batch, vocab_size)
        temperature: Sampling temperature
        top_k: Top-k filtering
        top_p: Top-p (nucleus) filtering

    Returns:
        Sampled tokens of shape (batch, 1)
    """
    # Temperature scaling
    logits = logits / temperature

    # Top-k filtering
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("Inf")

    # Top-p filtering
    if top_p is not None:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = -float("Inf")

    # Sample
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


if __name__ == "__main__":
    # Test generation
    print("Testing text generation...")

    from chapter3.model import create_gpt2_small
    import os

    # Create model and tokenizer
    model = create_gpt2_small()
    tokenizer = SimpleTokenizer("gpt2")

    # Check if we have a trained model
    checkpoint_path = "checkpoints/best_model.pt"
    if os.path.exists(checkpoint_path):
        print(f"Loading model from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print("No trained model found, using random weights...")

    # Generate text
    prompt = "Once upon a time"

    print(f"\nPrompt: {prompt}")
    print(f"\nGenerating...")

    generated, gen_time = generate_text(
        model,
        tokenizer,
        prompt,
        max_new_tokens=50,
        temperature=0.8,
        top_k=40,
        device="auto",
    )

    print(f"\nGenerated text:")
    print(generated)
    print(f"\nGeneration time: {gen_time:.2f}s")
