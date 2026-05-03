"""Test script for Chapter 1 components."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from attention import CausalSelfAttention
from mlp import MLP
from block import Block
from gpt import GPT


def test_all():
    """Run all tests."""
    print("=" * 60)
    print("Testing All Components")
    print("=" * 60)

    print("\n[1/4] Testing CausalSelfAttention...")
    from attention import test_attention

    test_attention()

    print("\n[2/4] Testing MLP...")
    from mlp import test_mlp

    test_mlp()

    print("\n[3/4] Testing Transformer Block...")
    from block import test_block

    test_block()

    print("\n[4/4] Testing GPT Model...")
    from gpt import test_gpt

    test_gpt()

    print("\n" + "=" * 60)
    print("All Tests Passed!")
    print("=" * 60)


if __name__ == "__main__":
    test_all()
