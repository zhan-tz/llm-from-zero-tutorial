"""Chapter 2 Data Module."""

from .download_shakespeare import download_shakespeare
from .dataset import ShakespeareDataset

__all__ = ["download_shakespeare", "ShakespeareDataset"]
