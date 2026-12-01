"""Deterministic seeding helpers."""

from __future__ import annotations

import hashlib
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed ``random``, ``numpy`` and (if installed) ``torch``."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derive_seed(*parts: object, bits: int = 32) -> int:
    """Stable seed from arbitrary parts (independent of PYTHONHASHSEED).

    Example: ``derive_seed(cfg.seed, "stage2", "eval", attack_id, defense_id)``.
    ``bits`` (a multiple of 8, up to 256) widens the seed; use 128 where millions of
    distinct streams must not collide (32 bits collide after ~65k draws).
    """
    if bits % 8 or not 8 <= bits <= 256:
        raise ValueError(f"bits must be a multiple of 8 in [8, 256], got {bits}")
    key = "\x1f".join(repr(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[: bits // 8], "big")
