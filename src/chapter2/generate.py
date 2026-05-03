"""
Generate Text from Trained Model
=============================

Load trained model and generate Shakespeare-style text.
"""

import torch
from model import GPT, create_model
from tokenizer import SimpleTokenizer


def generate_text(model_path, prompt, max_tokens=200, temperature=0.8):
    """Generate text from prompt."""
    print("=" * 60)
    print("Text Generation")
    print("=" * 60)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    print(f"\nLoading model from {model_path}...")
    model = create_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    tokenizer = SimpleTokenizer("gpt2")
    prompt_tokens = tokenizer.encode(prompt)
    idx = torch.tensor([prompt_tokens], dtype=torch.long).to(device)

    print(f"\nPrompt: {prompt}")
    print(f"Prompt tokens: {len(prompt_tokens)}")

    print(f"\nGenerating {max_tokens} tokens...")
    with torch.no_grad():
        generated = model.generate(
            idx, max_new_tokens=max_tokens, temperature=temperature
        )

    generated_tokens = generated[0].tolist()
    generated_text = tokenizer.decode(generated_tokens)

    print("\nGenerated Text:")
    print(generated_text)

    print(f"\nSample (first 500 chars):")
    print(generated_text[:500])


if __name__ == "__main__":
    generate_text(
        model_path="checkpoints/baseline_best.pt",
        prompt="ROMEO:\n",
        max_tokens=200,
        temperature=0.8,
    )
