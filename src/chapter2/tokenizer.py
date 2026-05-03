"""
Tokenizer Module for Text Processing
================================

Handles tokenization and detokenization using GPT-2 BPE tokenizer.
"""

import tiktoken


class SimpleTokenizer:
    """
    Simple wrapper around GPT-2 tokenizer.

    Args:
        encoding_name: Name of the tokenizer encoding (default: 'gpt2')
    """

    def __init__(self, encoding_name="gpt2"):
        self.encoding = tiktoken.get_encoding(encoding_name)

    def encode(self, text):
        """
        Encode text to token IDs.

        Args:
            text: Input string

        Returns:
            List of token IDs
        """
        return self.encoding.encode(text)

    def decode(self, token_ids):
        """
        Decode token IDs to text.

        Args:
            token_ids: List of token IDs

        Returns:
            Decoded text string
        """
        return self.encoding.decode(token_ids)

    @property
    def vocab_size(self):
        """Return vocabulary size."""
        return self.encoding.n_vocab


def test_tokenizer():
    """Test tokenizer with sample text."""
    print("Testing Tokenizer...")

    tokenizer = SimpleTokenizer("gpt2")

    text = "Hello, world!"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)

    print(f"Original: {text}")
    print(f"Tokens: {tokens}")
    print(f"Decoded: {decoded}")
    print(f"Vocab size: {tokenizer.vocab_size}")

    assert decoded == text, "Decoding mismatch!"
    print("Token test passed!")


if __name__ == "__main__":
    test_tokenizer()
