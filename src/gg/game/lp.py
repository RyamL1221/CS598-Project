"""Zero-sum equilibrium by linear programming (master prompt section 4.1).

Convention: rows are attacker strategies (maximizer), columns are defender strategies
(minimizer), and ``U[a, d]`` is the attacker's payoff (the leak rate). Columns whose
``admissible_mask`` entry is False are removed before solving; the defender's mixture is
padded back to full length with exact zeros on those columns.

Everything here is index-based (numpy in, numpy out). Mapping to strategy IDs happens in
the estimation layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

# Tight HiGHS tolerances: the defaults (1e-7) are too loose for 1e-8 agreement with
# analytic values and for the strong-duality check.
_HIGHS_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


class NoAdmissibleDefenseError(ValueError):
    """The admissibility mask removes every defender column."""


class DualityGapError(RuntimeError):
    """The attacker and defender LP values disagree by more than the tolerance."""


@dataclass(frozen=True)
class ZeroSumSolution:
    """Equilibrium of a zero-sum game.

    Attributes:
        x: attacker mixture over all rows.
        y: defender mixture over all columns, exactly 0 on inadmissible columns.
        value: the game value v*, the midpoint of the two values below.
        attacker_value: min over admissible d of (xᵀU)_d, the payoff x guarantees.
        defender_value: max over a of (U y)_a, the most any attacker gets against y.
    """

    x: np.ndarray
    y: np.ndarray
    value: float
    attacker_value: float
    defender_value: float

    @property
    def duality_gap(self) -> float:
        return self.defender_value - self.attacker_value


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


def _clean_mixture(p: np.ndarray) -> np.ndarray:
    """Clip tiny negative LP noise to zero and renormalize to sum to one."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, None)
    total = p.sum()
    if total <= 0:
        raise RuntimeError("LP returned an all-zero mixture")
    return p / total


def _solve_row_player(M: np.ndarray) -> np.ndarray:
    """Maximin mixture for the row player of payoff matrix ``M`` (row maximizes).

    Variables ``[p_1..p_m, v]``; minimize ``-v`` s.t. ``v - Σ_i p_i M[i, j] ≤ 0`` for all j,
    ``Σ p = 1``, ``p ≥ 0``, ``v`` free.
    """
    m, n = M.shape
    c = np.zeros(m + 1)
    c[-1] = -1.0
    A_ub = np.hstack([-M.T, np.ones((n, 1))])
    b_ub = np.zeros(n)
    A_eq = np.hstack([np.ones((1, m)), np.zeros((1, 1))])
    b_eq = np.ones(1)
    bounds = [(0.0, None)] * m + [(None, None)]
    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs", options=_HIGHS_OPTIONS,
    )  # fmt: skip
    if not res.success:
        raise RuntimeError(f"LP failed (status {res.status}): {res.message}")
    return res.x[:m]


def solve_zero_sum(
    U: np.ndarray, admissible_mask: np.ndarray | None = None, tol: float = 1e-7
) -> ZeroSumSolution:
    """Solve the zero-sum game restricted to admissible defender columns.

    Attacker LP: maximize v s.t. Σ_a x_a U[a,d] ≥ v for every admissible d.
    Defender LP: minimize w s.t. Σ_d U[a,d] y_d ≤ w for every a. The defender LP is solved
    as the row-player LP of ``-U_admᵀ`` (identical constraints, negated objective).

    Raises:
        NoAdmissibleDefenseError: if the mask excludes every column.
        DualityGapError: if the two guaranteed values differ by more than ``tol``.
        RuntimeError: if either LP fails.
    """
    U, mask = _check_inputs(U, admissible_mask)
    U_adm = U[:, mask]

    x = _clean_mixture(_solve_row_player(U_adm))
    y_adm = _clean_mixture(_solve_row_player(-U_adm.T))

    v = float((x @ U_adm).min())  # what x guarantees the attacker
    w = float((U_adm @ y_adm).max())  # the most any attacker gets against y
    if abs(v - w) > tol:
        raise DualityGapError(f"duality gap {abs(v - w):.3e} exceeds tol {tol:.1e} (v={v}, w={w})")

    y = np.zeros(U.shape[1])
    y[mask] = y_adm
    return ZeroSumSolution(x=x, y=y, value=(v + w) / 2, attacker_value=v, defender_value=w)


def best_pure_defense(
    U: np.ndarray, admissible_mask: np.ndarray | None = None
) -> tuple[int, float]:
    """``argmin_d max_a U[a, d]`` over admissible d (lowest index on ties).

    Returns the column index into the full matrix and that column's worst-case value.
    """
    U, mask = _check_inputs(U, admissible_mask)
    worst = U.max(axis=0)
    worst[~mask] = np.inf
    d = int(np.argmin(worst))  # argmin returns the first minimizer
    return d, float(worst[d])


def best_pure_attack(U: np.ndarray, admissible_mask: np.ndarray | None = None) -> tuple[int, float]:
    """``argmax_a min_{d admissible} U[a, d]`` (lowest index on ties)."""
    U, mask = _check_inputs(U, admissible_mask)
    guaranteed = U[:, mask].min(axis=1)
    a = int(np.argmax(guaranteed))
    return a, float(guaranteed[a])


def randomization_gain(
    U: np.ndarray,
    admissible_mask: np.ndarray | None = None,
    solution: ZeroSumSolution | None = None,
) -> float:
    """``best_pure_defense value − v*``: how much leak rate the defender saves by mixing.

    Pass ``solution`` to reuse an existing solve. A negative gain is impossible, so a value
    below -1e-9 raises; smaller negative noise is clipped to 0.
    """
    if solution is None:
        solution = solve_zero_sum(U, admissible_mask)
    _, pure_value = best_pure_defense(U, admissible_mask)
    gain = pure_value - solution.value
    if gain < -1e-9:
        raise RuntimeError(f"negative randomization gain {gain:.3e}: solver or input bug")
    return max(gain, 0.0)
