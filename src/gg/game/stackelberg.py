"""Stackelberg commitment: the defender leads, attackers follow (master prompt section 4.4).

Convention as elsewhere: rows are attacker strategies (the follower), columns are defender
strategies (the leader), and the leader may only mix over admissible columns.

In the zero-sum game the leader's optimal commitment is the minimax mixture. With a
per-query attack cost the game becomes general-sum; we compute the strong Stackelberg
equilibrium (SSE) by the multiple-LP method of Conitzer & Sandholm (2006).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from gg.game._highs import HIGHS_OPTIONS
from gg.game._validation import _check_inputs, _clean_mixture
from gg.game.lp import solve_zero_sum
from gg.game.metrics import support_size

_OBJECTIVE_TIE_TOL = 1e-12


@dataclass(frozen=True)
class StackelbergSolution:
    """Leader commitment and the follower response it induces.

    Attributes:
        y: leader (defender) mixture over all columns, exactly 0 on inadmissible ones.
        follower_response: the attacker's induced pure best response a*.
        leader_value: y · U_def[a*, :].
        follower_value: y · U_att[a*, :].
        margin: min over a' != a* of (U_att[a*] - U_att[a']) · y; 0 means indifferent,
            +inf when there is only one attacker strategy.
        n_feasible: how many attacker responses some admissible commitment can induce.
    """

    y: np.ndarray
    follower_response: int
    leader_value: float
    follower_value: float
    margin: float
    n_feasible: int


def _induce_lp(U_att: np.ndarray, U_def: np.ndarray, a: int, margin: float):
    """LP for 'best commitment that makes row ``a`` a best response (by ``margin``)'.

    Variables are y over the (already restricted) columns. Returns the scipy result.
    """
    m, n = U_att.shape
    others = [b for b in range(m) if b != a]
    A_ub = b_ub = None
    if others:
        # Σ_d y_d (U_att[a,d] - U_att[b,d]) >= margin   <=>   -(diff) · y <= -margin
        A_ub = -(U_att[a] - U_att[others])
        b_ub = np.full(len(others), -margin)
    return linprog(
        -U_def[a],
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=np.ones((1, n)),
        b_eq=np.ones(1),
        bounds=[(0.0, None)] * n,
        method="highs",
        options=HIGHS_OPTIONS,
    )


def solve_stackelberg(
    U_att: np.ndarray,
    U_def: np.ndarray,
    admissible_mask: np.ndarray | None = None,
    margin: float = 0.0,
) -> StackelbergSolution:
    """Leader-optimal commitment over admissible columns (multiple-LP method).

    ``margin = 0`` gives the strong Stackelberg equilibrium (follower ties broken in the
    leader's favour). ``margin > 0`` requires the induced response to be strictly best by
    that much: a robustness check, since real attackers need not break ties for us.

    Raises:
        ValueError: on bad input, or if no attacker response can be induced.
    """
    U_att, mask = _check_inputs(U_att, admissible_mask)
    U_def, _ = _check_inputs(U_def, mask)
    if U_att.shape != U_def.shape:
        raise ValueError(f"U_att shape {U_att.shape} != U_def shape {U_def.shape}")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError(f"margin must be finite and >= 0, got {margin}")

    Ua, Ud = U_att[:, mask], U_def[:, mask]
    best: tuple[int, float, np.ndarray] | None = None
    n_feasible = 0
    for a in range(Ua.shape[0]):
        res = _induce_lp(Ua, Ud, a, margin)
        if res.status == 2:  # infeasible: no admissible commitment induces a
            continue
        if not res.success:
            raise RuntimeError(f"Stackelberg LP for row {a} failed ({res.status}): {res.message}")
        n_feasible += 1
        objective = -float(res.fun)
        if best is None or objective > best[1] + _OBJECTIVE_TIE_TOL:
            best = (a, objective, res.x)

    if best is None:
        raise ValueError(
            f"no attacker response can be induced with margin={margin}; lower the margin"
        )

    a_star, _, y_adm = best
    y = np.zeros(U_att.shape[1])
    y[mask] = _clean_mixture(y_adm)
    att_payoffs = U_att @ y
    others = np.delete(att_payoffs, a_star)
    return StackelbergSolution(
        y=y,
        follower_response=a_star,
        leader_value=float(U_def[a_star] @ y),
        follower_value=float(att_payoffs[a_star]),
        margin=float(att_payoffs[a_star] - others.max()) if others.size else math.inf,
        n_feasible=n_feasible,
    )


# -- query-cost model -------------------------------------------------------------------


def cost_adjusted_payoffs(
    U_leak: np.ndarray, Q: np.ndarray, c: float
) -> tuple[np.ndarray, np.ndarray]:
    """General-sum payoffs with a per-query attack cost.

    ``U_att = U_leak - c·Q`` and ``U_def = -U_leak``, where ``Q[a, d]`` is the expected number
    of queries attacker a spends against defender d.
    """
    U_leak, _ = _check_inputs(U_leak)
    Q = np.asarray(Q, dtype=float)
    if Q.shape != U_leak.shape:
        raise ValueError(f"Q shape {Q.shape} != U_leak shape {U_leak.shape}")
    if not np.all(np.isfinite(Q)):
        raise ValueError("Q contains NaN or infinite entries")
    if (Q < 0).any():
        raise ValueError("Q must be non-negative (expected query counts)")
    c = float(c)
    if not math.isfinite(c) or c < 0:
        raise ValueError(f"query cost c must be finite and >= 0, got {c}")
    return U_leak - c * Q, -U_leak


COMMITMENT_COLUMNS = [
    "c",
    "minimax_leak",
    "stackelberg_leak",
    "commitment_gain",
    "attacker_net_utility",
    "follower_response",
    "stackelberg_support",
    "margin",
    "n_feasible",
]


def commitment_analysis(
    U_leak: np.ndarray,
    Q: np.ndarray,
    c_values: Iterable[float],
    admissible_mask: np.ndarray | None = None,
    margin: float = 0.0,
) -> pd.DataFrame:
    """Compare the simultaneous-move (minimax) leak rate with the commitment leak rate.

    One row per query cost ``c``. ``minimax_leak`` ignores cost: it is the leak rate the
    defender can guarantee against any attacker. ``stackelberg_leak`` is the leak rate of the
    induced attacker response when the defender commits to the SSE mixture.
    """
    U_leak, mask = _check_inputs(U_leak, admissible_mask)
    minimax_leak = solve_zero_sum(U_leak, mask).value
    rows = []
    for c in c_values:
        U_att, U_def = cost_adjusted_payoffs(U_leak, Q, c)
        sse = solve_stackelberg(U_att, U_def, mask, margin=margin)
        leak = float(U_leak[sse.follower_response] @ sse.y)
        rows.append(
            {
                "c": float(c),
                "minimax_leak": minimax_leak,
                "stackelberg_leak": leak,
                "commitment_gain": minimax_leak - leak,
                "attacker_net_utility": sse.follower_value,
                "follower_response": sse.follower_response,
                "stackelberg_support": support_size(sse.y),
                "margin": sse.margin,
                "n_feasible": sse.n_feasible,
            }
        )
    return pd.DataFrame(rows, columns=COMMITMENT_COLUMNS)
