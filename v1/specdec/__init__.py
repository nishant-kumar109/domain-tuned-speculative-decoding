"""Speculative decoding with correct rejection sampling and KV caching."""

from .decoder import CachedModel, autoregressive_generate, speculative_generate
from .sampling import overlap, residual, to_probs, verify
from .stats import DecodeStats
from .vocab import check_shared_vocab

__all__ = [
    "CachedModel",
    "DecodeStats",
    "autoregressive_generate",
    "check_shared_vocab",
    "overlap",
    "residual",
    "speculative_generate",
    "to_probs",
    "verify",
]
