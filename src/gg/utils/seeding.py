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


def derive_seed(*parts: object) -> int:
    """Stable 32-bit seed from arbitrary parts (independent of PYTHONHASHSEED).

    Example: ``derive_seed(cfg.seed, "stage2", "eval", attack_id, defense_id)``.
    """
    key = "\x1f".join(repr(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
