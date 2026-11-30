"""Equilibrium quality and convergence metrics (master prompt section 4.2).

Same convention as :mod:`gg.game.lp`: rows are attackers (maximize ``U``), columns are
defenders (minimize), and the defender may only use columns where ``admissible_mask`` is
True. Defender best responses are always admissible and indexed into the full matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gg.game._validation import _check_inputs, _check_mixture

_REGRET_CLIP = 1e-12


def _admissible_col_values(U: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(xᵀU)_d for admissible d and +inf for masked columns, so argmin never picks one."""
    vals = x @ U
    return np.where(mask, vals, np.inf)


# -- best responses ---------------------------------------------------------------------


def best_response_attacker(U: np.ndarray, y: np.ndarray) -> tuple[int, float]:
    """``argmax_a (U y)_a`` (lowest index on ties) and its payoff."""
    U, _ = _check_inputs(U)
    y = _check_mixture(y, U.shape[1], "y")
    vals = U @ y
    a = int(np.argmax(vals))
    return a, float(vals[a])


def best_response_defender(
    U: np.ndarray, x: np.ndarray, admissible_mask: np.ndarray | None = None
) -> tuple[int, float]:
    """``argmin_{d admissible} (xᵀU)_d`` (lowest index on ties), indexed into the full matrix."""
    U, mask = _check_inputs(U, admissible_mask)
    x = _check_mixture(x, U.shape[0], "x")
    vals = _admissible_col_values(U, x, mask)
    d = int(np.argmin(vals))
    return d, float(vals[d])


# -- exploitability ---------------------------------------------------------------------


def exploitability_defender(U: np.ndarray, y: np.ndarray) -> float:
    """``max_a (U y)_a``: the best leak rate any attacker achieves against defense mix ``y``."""
    return best_response_attacker(U, y)[1]


def exploitability_attacker(
    U: np.ndarray, x: np.ndarray, admissible_mask: np.ndarray | None = None
) -> float:
    """``min_{d admissible} (xᵀU)_d``: the leak rate attack mix ``x`` guarantees."""
    return best_response_defender(U, x, admissible_mask)[1]


# -- best-response gap (NashConv) -------------------------------------------------------


@dataclass(frozen=True)
class BRGap:
    """Best-response gap of a strategy profile ``(x, y)``.

    ``total = attacker_regret + defender_regret`` is 0 exactly at an equilibrium.
    """

    total: float
    attacker_regret: float  # max_a (U y)_a - xᵀUy
    defender_regret: float  # xᵀUy - min_{d admissible} (xᵀU)_d
    payoff: float  # xᵀUy


def _nonneg(value: float, name: str) -> float:
    if value >= 0.0:
        return value
    if value >= -_REGRET_CLIP:
        return 0.0
    raise RuntimeError(f"{name} is negative ({value:.3e}); this indicates a bug")


def br_gap(
    U: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    admissible_mask: np.ndarray | None = None,
) -> BRGap:
    """Best-response gap (NashConv) of ``(x, y)``, restricted to admissible defenses.

    Each regret is non-negative in exact arithmetic (a mixture's payoff cannot beat the best
    pure reply), so values in ``[-1e-12, 0)`` are clipped to 0 and anything lower raises.
    """
    U, mask = _check_inputs(U, admissible_mask)
    x = _check_mixture(x, U.shape[0], "x")
    y = _check_mixture(y, U.shape[1], "y")
    masked_mass = float(y[~mask].sum())
    if masked_mass > 1e-12:
        raise ValueError(f"y puts mass {masked_mass:.3e} on inadmissible columns")

    Uy = U @ y
    payoff = float(x @ Uy)
    attacker_regret = _nonneg(float(Uy.max()) - payoff, "attacker_regret")
    defender_regret = _nonneg(
        payoff - float(_admissible_col_values(U, x, mask).min()), "defender_regret"
    )
    return BRGap(
        total=attacker_regret + defender_regret,
        attacker_regret=attacker_regret,
        defender_regret=defender_regret,
        payoff=payoff,
    )


# -- mixtures over growing strategy sets ------------------------------------------------


def embed(p_restricted: np.ndarray, indices: np.ndarray, n_full: int) -> np.ndarray:
    """Place a mixture over a subset of strategies into the full index space (zeros elsewhere)."""
    idx = np.asarray(indices)
    if idx.ndim != 1 or not (np.issubdtype(idx.dtype, np.integer) or idx.size == 0):
        raise ValueError(f"indices must be a 1-D integer array, got {idx!r}")
    idx = idx.astype(int)
    if len(np.unique(idx)) != len(idx):
        raise ValueError(f"indices must be unique, got {idx.tolist()}")
    if idx.size and (idx.min() < 0 or idx.max() >= n_full):
        raise ValueError(f"indices must lie in [0, {n_full}), got {idx.tolist()}")
    p = _check_mixture(p_restricted, len(idx), "p_restricted")
    out = np.zeros(n_full)
    out[idx] = p
    return out


def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total-variation distance ``0.5 · Σ|p − q|``, in [0, 1].

    Mixtures of different lengths are zero-padded at the end, matching how double oracle
    appends new strategies to a growing set.
    """
    p = _check_mixture(p, None, "p")
    q = _check_mixture(q, None, "q")
    n = max(len(p), len(q))
    p = np.pad(p, (0, n - len(p)))
    q = np.pad(q, (0, n - len(q)))
    return float(np.clip(0.5 * np.abs(p - q).sum(), 0.0, 1.0))


def support(p: np.ndarray, thresh: float = 1e-3) -> np.ndarray:
    """Indices with ``p > thresh`` (strictly)."""
    p = _check_mixture(p, None, "p", renormalize=False)
    return np.flatnonzero(p > thresh)


def support_size(p: np.ndarray, thresh: float = 1e-3) -> int:
    """Number of strategies with ``p > thresh``."""
    return int(support(p, thresh).size)
