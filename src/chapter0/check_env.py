"""
Environment Check Script
========================

Verify that all dependencies are installed and working correctly.
"""

import sys


def check_python_version():
    """Check Python version."""
    print("=" * 60)
    print("Python Version Check")
    print("=" * 60)

    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required")
        return False

    print("✅ Python version OK")
    return True


def check_pytorch():
    """Check PyTorch installation."""
    print("\n" + "=" * 60)
    print("PyTorch Check")
    print("=" * 60)

    try:
        import torch

        print(f"✅ PyTorch version: {torch.__version__}")

        # Check CUDA
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
        else:
            print("⚠️  CUDA not available (will use CPU)")

        # Check MPS (Apple Silicon)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("✅ MPS (Apple Silicon GPU) available")
        else:
            print("⚠️  MPS not available")

        # Test basic operations
        x = torch.randn(3, 4)
        y = torch.randn(4, 5)
        z = x @ y
        print(f"✅ Matrix multiplication works: {z.shape}")

        return True
    except ImportError as e:
        print(f"❌ PyTorch not installed: {e}")
        return False


def check_tiktoken():
    """Check tiktoken installation."""
    print("\n" + "=" * 60)
    print("Tiktoken Check")
    print("=" * 60)

    try:
        import tiktoken

        print(f"✅ tiktoken version: {tiktoken.__version__}")

        # Test tokenizer
        enc = tiktoken.get_encoding("gpt2")
        text = "Hello, world!"
        tokens = enc.encode(text)
        decoded = enc.decode(tokens)

        print(f"✅ Tokenizer works: '{text}' -> {tokens} -> '{decoded}'")
        print(f"   Vocab size: {enc.n_vocab}")

        return True
    except ImportError as e:
        print(f"❌ tiktoken not installed: {e}")
        print("   Install with: pip install tiktoken")
        return False


def check_other_deps():
    """Check other dependencies."""
    print("\n" + "=" * 60)
    print("Other Dependencies Check")
    print("=" * 60)

    deps = {
        "numpy": "NumPy",
        "tqdm": "TQDM",
        "requests": "Requests",
    }

    all_ok = True
    for module, name in deps.items():
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "unknown")
            print(f"✅ {name} installed: {version}")
        except ImportError:
            print(f"❌ {name} not installed")
            all_ok = False

    return all_ok


def test_gpu_operations():
    """Test GPU operations if available."""
    print("\n" + "=" * 60)
    print("GPU Operations Test")
    print("=" * 60)

    import torch

    device = None
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Testing on MPS (Apple Silicon GPU)...")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Testing on CUDA GPU...")
    else:
        device = torch.device("cpu")
        print("Testing on CPU...")

    # Create tensors on device
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)

    # Time matrix multiplication
    import time

    start = time.time()
    for _ in range(10):
        z = x @ y
    elapsed = time.time() - start

    print(f"✅ Matrix multiply (1000x1000) x10: {elapsed:.3f}s")
    print(f"   Device: {device}")

    return True


def main():
    """Run all checks."""
    print("\n" + "🔍" * 30)
    print("LLM Tutorial Environment Check")
    print("🔍" * 30 + "\n")

    results = []

    results.append(("Python Version", check_python_version()))
    results.append(("PyTorch", check_pytorch()))
    results.append(("Tiktoken", check_tiktoken()))
    results.append(("Other Dependencies", check_other_deps()))
    results.append(("GPU Operations", test_gpu_operations()))

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "✅" if passed else "❌"
        print(f"{status} {name}")
        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("✅ All checks passed! Environment ready.")
    else:
        print("❌ Some checks failed. Please install missing dependencies.")
        print("\nInstall missing packages with:")
        print("  pip install torch torchvision torchaudio")
        print("  pip install tiktoken numpy tqdm requests")
    print("=" * 60)


if __name__ == "__main__":
    main()
