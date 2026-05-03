"""
Chapter 4: Data Processing for TinyStories
==========================================

Downloads and processes TinyStories dataset for training.
"""

from .dataset import TinyStoriesDataset
from .data_processor import download_tinystories, process_data

__all__ = ["TinyStoriesDataset", "download_tinystories", "process_data"]
