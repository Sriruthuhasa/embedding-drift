"""Detect drift between two sets of embeddings (MMD permutation test, centroid shift, novel items)."""

from .core import DriftReport, Item, compare, cosine, format_report, mmd_test, normalize

__all__ = ["DriftReport", "Item", "compare", "cosine", "format_report", "mmd_test", "normalize"]
__version__ = "0.1.0"
