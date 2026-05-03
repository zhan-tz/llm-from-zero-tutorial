"""
Shared pytest fixtures for LLM tutorial tests.
"""

import pytest
import torch
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent

# Device configuration - use CPU for tests by default
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else "cpu"
)


@pytest.fixture(scope="session")
def device():
    """
    Pytest fixture that provides the test device (CPU/MPS/CUDA).

    Priority: MPS > CPU > CUDA (fast on Apple Silicon)
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


@pytest.fixture(scope="session")
def batch_size():
    """
    Pytest fixture that provides batch size for testing.
    Smaller batch size for CPU/MPS, larger for CUDA.
    """
    if torch.cuda.is_available():
        return 4  # GPU can handle larger batches
    elif torch.backends.mps.is_available():
        return 2  # MPS limited memory
    else:
        return 1


@pytest.fixture(scope="session")
def seq_len():
    """
    Pytest fixture that provides sequence length for testing.
    """
    return 16


@pytest.fixture(scope="session")
def vocab_size():
    """
    Pytest fixture that provides vocabulary size.

    For tests: use smaller vocab_size for faster tests.
    """
    return 50304  # GPT-2 size


@pytest.fixture(scope="session")
def n_embd():
    """
    Pytest fixture that provides embedding dimension.
    """
    return 384  # GPT2-0_1B_CONFIG


@pytest.fixture(scope="session")
def n_head():
    """
    Pytest fixture that provides number of attention heads.
    """
    return 6


@pytest.fixture(scope="session")
def n_layer():
    """
    Pytest fixture that provides number of transformer layers.
    """
    return 6


@pytest.fixture(scope="session")
def dropout():
    """
    Pytest fixture that provides dropout probability.
    """
    return 0.1
