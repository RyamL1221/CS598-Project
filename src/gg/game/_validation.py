"""Input validation shared by the game-theory modules."""

from __future__ import annotations

import numpy as np


class NoAdmissibleDefenseError(ValueError):
    """The admissibility mask removes every defender column."""


def _check_inputs(
    U: np.ndarray, admissible_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize ``(U, mask)``. Returns a float copy of U and a bool mask."""
    U = np.asarray(U)
    if U.ndim != 2:
        raise ValueError(f"U must be a 2-D array, got shape {U.shape}")
    if U.shape[0] < 1 or U.shape[1] < 1:
        raise ValueError(f"U needs at least one row and one column, got shape {U.shape}")
    if not (np.issubdtype(U.dtype, np.number) or U.dtype == bool):
        raise ValueError(f"U must be numeric, got dtype {U.dtype}")
    U = U.astype(float)
    if not np.all(np.isfinite(U)):
        raise ValueError("U contains NaN or infinite entries")

    n_cols = U.shape[1]
    if admissible_mask is None:
        mask = np.ones(n_cols, dtype=bool)
    else:
        mask = np.asarray(admissible_mask)
        if mask.dtype != bool:
            raise ValueError(f"admissible_mask must be a bool array, got dtype {mask.dtype}")
        if mask.shape != (n_cols,):
            raise ValueError(f"admissible_mask must have shape ({n_cols},), got {mask.shape}")
    if not mask.any():
        raise NoAdmissibleDefenseError("no admissible defender column")
    return U, mask


def _check_mixture(
    p: np.ndarray, n: int | None, name: str, tol: float = 1e-8, renormalize: bool = True
) -> np.ndarray:
    """Validate a probability vector (of length ``n`` unless None) and return a cleaned copy.

    Entries may dip to ``-tol`` (LP noise); they are clipped to 0 and the vector is
    renormalized (unless ``renormalize`` is False). Raises ValueError naming ``name``
    on any other problem.
    """
    arr = np.asarray(p)
    if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == bool):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    arr = arr.astype(float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"{name} must have length {n}, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite entries")
    if arr.min() < -tol:
        raise ValueError(f"{name} has a negative entry {arr.min():.3e}")
    total = arr.sum()
    if abs(total - 1.0) > tol:
        raise ValueError(f"{name} must sum to 1 (got {total:.10g})")
    arr = np.clip(arr, 0.0, None)
    return arr / arr.sum() if renormalize else arr


def _clean_mixture(p: np.ndarray) -> np.ndarray:
    """Clip tiny negative LP noise to zero and renormalize to sum to one."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, None)
    total = p.sum()
    if total <= 0:
        raise RuntimeError("LP returned an all-zero mixture")
    return p / total
