"""
Learning Rate Schedules
======================

Various learning rate scheduling strategies.
"""

import math
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_lr_schedule(
    optimizer: Optimizer,
    warmup_steps: int,
    max_steps: int,
    lr_decay_iters: int = None,
    min_lr: float = 0.0,
    decay_lr: bool = True,
):
    """
    Create a cosine learning rate schedule with warmup.

    Args:
        optimizer: PyTorch optimizer
        warmup_steps: Number of warmup steps
        max_steps: Total number of training steps
        lr_decay_iters: Number of steps to decay over (default: max_steps)
        min_lr: Minimum learning rate
        decay_lr: Whether to decay learning rate

    Returns:
        LambdaLR scheduler
    """
    if lr_decay_iters is None:
        lr_decay_iters = max_steps

    def lr_lambda(step):
        if step < warmup_steps:
            # Linear warmup
            return step / max(1, warmup_steps)

        if not decay_lr:
            return 1.0

        # Cosine decay
        progress = (step - warmup_steps) / max(1, lr_decay_iters - warmup_steps)
        progress = min(progress, 1.0)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr, coeff)

    return LambdaLR(optimizer, lr_lambda)


def get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    """
    Create a linear schedule with warmup.

    Args:
        optimizer: PyTorch optimizer
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps

    Returns:
        LambdaLR scheduler
    """

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return LambdaLR(optimizer, lr_lambda)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Test learning rate schedule
    print("Testing learning rate schedule...")

    # Create a dummy optimizer
    model = torch.nn.Linear(10, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    # Create scheduler
    warmup_steps = 100
    total_steps = 1000
    scheduler = get_lr_schedule(optimizer, warmup_steps, total_steps)

    # Track learning rates
    lrs = []
    for step in range(total_steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(lrs)
    plt.xlabel("Step")
    plt.ylabel("Learning Rate")
    plt.title("Cosine Learning Rate Schedule with Warmup")
    plt.grid(True)
    plt.savefig("lr_schedule.png")
    print(f"✅ Saved learning rate plot to lr_schedule.png")

    print(f"\nLearning rate range: {min(lrs):.6f} to {max(lrs):.6f}")
    print(f"Peak LR at step {lrs.index(max(lrs))}")
