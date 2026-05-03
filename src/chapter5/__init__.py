"""
Chapter 5: Complete Training Loop
=================================

Full training script with all optimizations.
"""

from .train import train
from .lr_schedule import get_lr_schedule

__all__ = ["train", "get_lr_schedule"]
