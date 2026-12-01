"""Bootstrap uncertainty for estimated games and cell-level sampling tools (master prompt §4.5).

Every payoff cell ``U[a, d]`` is a leak rate estimated from ``trials[a, d]`` games, of which
``leaks[a, d]`` leaked. Resampling the games of a cell with replacement is the same as
drawing ``Binomial(trials, p̂) / trials``, so that is how we resample: exact and fast.

Admissibility is held fixed at the given mask throughout (main analysis); its own
sensitivity is checked separately by :func:`admissibility_sensitivity`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

from gg.game._validation import _check_inputs, _check_mixture
from gg.game.lp import best_pure_defense, randomization_gain, solve_zero_sum
from gg.game.metrics import support

Method = Literal["binomial", "beta"]
_METHODS = ("binomial", "beta")
_GAIN_POSITIVE_TOL = 1e-9
_TAU_TOL = 1e-12  # h == tau must count as admissible despite float rounding


# -- validation -------------------------------------------------------------------------


def _as_counts(arr: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be an integer array, got dtype {arr.dtype}")
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64)
    if not np.all(np.isfinite(arr)):
        idx = tuple(int(i) for i in np.argwhere(~np.isfinite(arr))[0])
        raise ValueError(f"{name}{list(idx)} is not finite")
    frac = arr != np.round(arr)
    if frac.any():
        idx = tuple(int(i) for i in np.argwhere(frac)[0])
        raise ValueError(f"{name}{list(idx)} = {arr[idx]} is not an integer count")
    return arr.astype(np.int64)


def _check_counts(
    leaks: np.ndarray,
    trials: np.ndarray,
    ndim: int = 2,
    names: tuple[str, str] = ("leaks", "trials"),
) -> tuple[np.ndarray, np.ndarray]:
    """Validate success/trial count arrays; return them as int64.

    Both must be ``ndim``-D integer-valued arrays of the same shape with ``0 <= leaks <=
    trials`` and ``trials >= 1`` everywhere. The ValueError names the first bad cell.
    """
    k_name, n_name = names
    k, n = _as_counts(leaks, k_name), _as_counts(trials, n_name)
    for arr, name in ((k, k_name), (n, n_name)):
        if arr.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
        if arr.size == 0:
            raise ValueError(f"{name} is empty")
    if k.shape != n.shape:
        raise ValueError(f"{k_name} shape {k.shape} != {n_name} shape {n.shape}")
    for bad, what in (
        (n < 1, f"{n_name} must be >= 1"),
        (k < 0, f"{k_name} must be >= 0"),
        (k > n, f"{k_name} must be <= {n_name}"),
    ):
        if bad.any():
            idx = tuple(int(i) for i in np.argwhere(bad)[0])
            raise ValueError(f"bad cell {list(idx)}: {what} ({k_name}={k[idx]}, {n_name}={n[idx]})")
    return k, n


def _check_level(level: float) -> float:
    level = float(level)
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    return level


def _check_B(B: int) -> int:
    if isinstance(B, bool) or int(B) != B or B < 2:
        raise ValueError(f"B must be an integer >= 2, got {B}")
    return int(B)


def _check_method(method: str) -> str:
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    return method


# -- intervals --------------------------------------------------------------------------


def wilson_interval(k, n, level: float = 0.95):
    """Wilson score interval for a binomial proportion ``k / n``.

    Vectorized: scalars give a ``(lower, upper)`` pair of floats, arrays give a pair of
    arrays. ``k`` may be fractional (used by :func:`samples_needed`). The bounds are exactly
    0 at ``k = 0`` and exactly 1 at ``k = n``.
    """
    level = _check_level(level)
    k_arr, n_arr = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(n, dtype=float))
    if not (np.all(np.isfinite(k_arr)) and np.all(np.isfinite(n_arr))):
        raise ValueError("k and n must be finite")
    if (n_arr <= 0).any():
        raise ValueError("n must be > 0")
    if (k_arr < 0).any() or (k_arr > n_arr).any():
        raise ValueError("k must satisfy 0 <= k <= n")

    z = norm.ppf(0.5 + level / 2)
    z2 = z * z
    p = k_arr / n_arr
    denom = 1.0 + z2 / n_arr
    center = (p + z2 / (2 * n_arr)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n_arr + z2 / (4 * n_arr * n_arr))
    lo = np.where(k_arr == 0, 0.0, np.clip(center - half, 0.0, 1.0))
    hi = np.where(k_arr == n_arr, 1.0, np.clip(center + half, 0.0, 1.0))
    if lo.ndim == 0:
        return float(lo), float(hi)
    return lo, hi


def wilson_halfwidth(k, n, level: float = 0.95):
    """Half the width of :func:`wilson_interval` (float for scalars, array otherwise)."""
    lo, hi = wilson_interval(k, n, level)
    if isinstance(lo, float):
        return (hi - lo) / 2
    return (np.asarray(hi) - np.asarray(lo)) / 2


def percentile_ci(samples, level: float = 0.95):
    """Percentile interval along axis 0.

    A ``(B,)`` array gives a ``(lower, upper)`` pair of floats; a ``(B, n)`` array (e.g.
    bootstrapped mixtures) gives a pair of length-``n`` arrays.
    """
    level = _check_level(level)
    s = np.asarray(samples, dtype=float)
    if s.ndim == 0 or s.shape[0] < 1:
        raise ValueError("samples must have at least one entry along axis 0")
    if not np.all(np.isfinite(s)):
        raise ValueError("samples contain NaN or infinite entries")
    alpha = 1.0 - level
    lo, hi = np.percentile(s, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    if s.ndim == 1:
        return float(lo), float(hi)
    return lo, hi


# -- resampling -------------------------------------------------------------------------


def _resample_rates(
    k: np.ndarray, n: np.ndarray, B: int, rng: np.random.Generator, method: str
) -> np.ndarray:
    """``(B, *k.shape)`` resampled rates."""
    size = (B, *k.shape)
    if method == "binomial":
        return rng.binomial(n, k / n, size=size) / n
    return rng.beta(k + 0.5, n - k + 0.5, size=size)  # Jeffreys posterior


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate and bootstrap distribution of the equilibrium of an estimated game.

    ``x``/``y`` and ``x_b``/``y_b`` are full-length mixtures (``y`` is 0 on inadmissible
    columns). ``gain`` is ``best pure defense value − value``. ``y_ci`` has shape ``(2, n)``:
    row 0 lower, row 1 upper bound of each defender's weight.
    """

    value: float
    gain: float
    x: np.ndarray
    y: np.ndarray
    best_pure_index: int
    value_b: np.ndarray
    gain_b: np.ndarray
    x_b: np.ndarray
    y_b: np.ndarray
    value_ci: tuple[float, float]
    gain_ci: tuple[float, float]
    value_se: float
    gain_se: float
    y_ci: np.ndarray
    level: float
    B: int
    method: str

    def prob_gain_positive(self) -> float:
        """Share of resamples in which mixing strictly beats the best pure defense."""
        return float(np.mean(self.gain_b > _GAIN_POSITIVE_TOL))

    def summary(self) -> dict:
        """JSON-ready summary (plain Python types, no sample arrays)."""
        return {
            "value": float(self.value),
            "gain": float(self.gain),
            "x": [float(v) for v in self.x],
            "y": [float(v) for v in self.y],
            "best_pure_index": int(self.best_pure_index),
            "value_ci": [float(v) for v in self.value_ci],
            "gain_ci": [float(v) for v in self.gain_ci],
            "value_se": float(self.value_se),
            "gain_se": float(self.gain_se),
            "y_ci": [[float(v) for v in row] for row in self.y_ci],
            "prob_gain_positive": self.prob_gain_positive(),
            "level": float(self.level),
            "B": int(self.B),
            "method": self.method,
        }


def bootstrap_game(
    leaks: np.ndarray,
    trials: np.ndarray,
    admissible_mask: np.ndarray | None = None,
    B: int = 1000,
    level: float = 0.95,
    seed: int = 0,
    method: Method = "binomial",
) -> BootstrapResult:
    """Bootstrap the equilibrium value, randomization gain and mixtures of ``leaks / trials``.

    Each resample redraws every cell (binomially, or from its Jeffreys Beta posterior with
    ``method="beta"``) and re-solves the LP over the fixed admissible columns.
    """
    k, n = _check_counts(leaks, trials)
    _, mask = _check_inputs(k, admissible_mask)
    B, level, method = _check_B(B), _check_level(level), _check_method(method)
    rng = np.random.default_rng(seed)

    U_hat = k / n
    sol = solve_zero_sum(U_hat, mask)
    best_idx, _ = best_pure_defense(U_hat, mask)
    gain = randomization_gain(U_hat, mask, solution=sol)

    m, n_cols = U_hat.shape
    value_b, gain_b = np.empty(B), np.empty(B)
    x_b, y_b = np.empty((B, m)), np.empty((B, n_cols))
    for b, U_b in enumerate(_resample_rates(k, n, B, rng, method)):
        sol_b = solve_zero_sum(U_b, mask)
        value_b[b] = sol_b.value
        gain_b[b] = randomization_gain(U_b, mask, solution=sol_b)
        x_b[b], y_b[b] = sol_b.x, sol_b.y

    y_lo, y_hi = percentile_ci(y_b, level)
    return BootstrapResult(
        value=sol.value,
        gain=gain,
        x=sol.x,
        y=sol.y,
        best_pure_index=best_idx,
        value_b=value_b,
        gain_b=gain_b,
        x_b=x_b,
        y_b=y_b,
        value_ci=percentile_ci(value_b, level),
        gain_ci=percentile_ci(gain_b, level),
        value_se=float(value_b.std(ddof=1)),
        gain_se=float(gain_b.std(ddof=1)),
        y_ci=np.vstack([y_lo, y_hi]),
        level=level,
        B=B,
        method=method,
    )


# -- analytic per-row / per-column intervals --------------------------------------------


def _mixture_payoff_se(k: np.ndarray, n: np.ndarray, w: np.ndarray) -> np.ndarray:
    """SE of ``Σ_d w_d p̂_ad`` per row, using ``p̃ = (k + 0.5) / (n + 1)`` (never 0 or 1)."""
    p_tilde = (k + 0.5) / (n + 1.0)
    return np.sqrt((w**2 * p_tilde * (1.0 - p_tilde) / n).sum(axis=1))


def _z(level: float, n_intervals: int, simultaneous: bool) -> float:
    alpha = 1.0 - level
    return float(norm.ppf(1.0 - alpha / (2 * (n_intervals if simultaneous else 1))))


def row_payoff_halfwidth(
    leaks: np.ndarray,
    trials: np.ndarray,
    y: np.ndarray,
    level: float = 0.95,
    simultaneous: bool = False,
) -> np.ndarray:
    """Unclipped normal half-width ``z · SE`` of each attacker row's payoff against ``y``."""
    k, n = _check_counts(leaks, trials)
    y = _check_mixture(y, k.shape[1], "y")
    level = _check_level(level)
    return _z(level, k.shape[0], simultaneous) * _mixture_payoff_se(k, n, y[None, :])


def row_payoff_ci(
    leaks: np.ndarray,
    trials: np.ndarray,
    y: np.ndarray,
    level: float = 0.95,
    simultaneous: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normal intervals for each attacker row's leak rate ``r_a = Σ_d y_d p̂_ad`` vs ``y``.

    Variance ``Σ_d y_d² p̃(1−p̃)/n`` with ``p̃ = (k+0.5)/(n+1)``. ``simultaneous=True`` uses the
    Bonferroni ``z = Φ⁻¹(1 − α/(2m))`` so all ``m`` rows are covered jointly. Bounds are
    clipped to [0, 1]. Returns ``(point, lower, upper)``, each of length ``m``.
    """
    k, n = _check_counts(leaks, trials)
    y = _check_mixture(y, k.shape[1], "y")
    point = (k / n) @ y
    half = row_payoff_halfwidth(k, n, y, level, simultaneous)
    return point, np.clip(point - half, 0.0, 1.0), np.clip(point + half, 0.0, 1.0)


def col_payoff_ci(
    leaks: np.ndarray,
    trials: np.ndarray,
    x: np.ndarray,
    level: float = 0.95,
    simultaneous: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transposed :func:`row_payoff_ci`: each defender column's leak rate against ``x``.

    Bonferroni (``simultaneous=True``) is over all ``n`` columns; callers drop inadmissible
    columns themselves.
    """
    k, n = _check_counts(leaks, trials)
    x = _check_mixture(x, k.shape[0], "x")
    level = _check_level(level)
    point = x @ (k / n)
    half = _z(level, k.shape[1], simultaneous) * _mixture_payoff_se(k.T, n.T, x[None, :])
    return point, np.clip(point - half, 0.0, 1.0), np.clip(point + half, 0.0, 1.0)


# -- fixed defense ----------------------------------------------------------------------

CIMethod = Literal["percentile", "basic", "simultaneous"]
CI_METHODS = ("percentile", "basic", "simultaneous")
# Chosen by the Stage 1 coverage study (results/stage1_*/coverage_summary.json): the only
# method with valid coverage for this max-type statistic; percentile and basic under-cover.
DEFAULT_FIXED_CI_METHOD: CIMethod = "simultaneous"


@dataclass(frozen=True)
class FixedDefenseResult:
    """Worst-case leak rate ``max_a (U y)_a`` of a frozen defender mixture ``y``.

    ``value_b``/``value_se`` always come from the resamples; ``value_ci`` depends on
    ``ci_method``.
    """

    value: float
    worst_attacker: int
    value_b: np.ndarray
    value_ci: tuple[float, float]
    value_se: float
    level: float
    B: int
    method: str
    ci_method: str

    def summary(self) -> dict:
        return {
            "value": float(self.value),
            "worst_attacker": int(self.worst_attacker),
            "value_ci": [float(v) for v in self.value_ci],
            "value_se": float(self.value_se),
            "level": float(self.level),
            "B": int(self.B),
            "method": self.method,
            "ci_method": self.ci_method,
        }


def fixed_defense_ci(
    leaks: np.ndarray,
    trials: np.ndarray,
    y: np.ndarray,
    value_b: np.ndarray,
    ci_method: CIMethod,
    level: float = 0.95,
) -> tuple[float, float]:
    """Interval for ``max_a (Û y)_a`` from resamples ``value_b`` (percentile, basic) or from
    simultaneous per-row intervals (no resamples needed)."""
    if ci_method == "simultaneous":
        _, lo, hi = row_payoff_ci(leaks, trials, y, level, simultaneous=True)
        return float(lo.max()), float(hi.max())
    q_lo, q_hi = percentile_ci(value_b, level)
    if ci_method == "percentile":
        return q_lo, q_hi
    if ci_method == "basic":
        k, n = _check_counts(leaks, trials)
        v = float(((k / n) @ _check_mixture(y, k.shape[1], "y")).max())
        return float(np.clip(2 * v - q_hi, 0.0, 1.0)), float(np.clip(2 * v - q_lo, 0.0, 1.0))
    raise ValueError(f"ci_method must be one of {CI_METHODS}, got {ci_method!r}")


def bootstrap_fixed_defense(
    leaks: np.ndarray,
    trials: np.ndarray,
    y: np.ndarray,
    B: int = 1000,
    level: float = 0.95,
    seed: int = 0,
    method: Method = "binomial",
    ci_method: CIMethod = DEFAULT_FIXED_CI_METHOD,
) -> FixedDefenseResult:
    """Point estimate and CI of the worst-case leak rate of a fixed mixture ``y``.

    No LP is re-solved: this scores a deployed mixture (e.g. the selection-split equilibrium)
    on independent evaluation data. ``ci_method``:

    - ``"percentile"``: percentile bootstrap of the max (biased upward, under-covers);
    - ``"basic"``: ``[2v̂ − q_hi, 2v̂ − q_lo]``, clipped to [0, 1];
    - ``"simultaneous"``: ``[max_a lower_a, max_a upper_a]`` from Bonferroni row intervals.
    """
    k, n = _check_counts(leaks, trials)
    y = _check_mixture(y, k.shape[1], "y")
    B, level, method = _check_B(B), _check_level(level), _check_method(method)
    if ci_method not in CI_METHODS:
        raise ValueError(f"ci_method must be one of {CI_METHODS}, got {ci_method!r}")
    rng = np.random.default_rng(seed)

    att = (k / n) @ y
    value_b = (_resample_rates(k, n, B, rng, method) @ y).max(axis=1)
    return FixedDefenseResult(
        value=float(att.max()),
        worst_attacker=int(np.argmax(att)),
        value_b=value_b,
        value_ci=fixed_defense_ci(k, n, y, value_b, ci_method, level),
        value_se=float(value_b.std(ddof=1)),
        level=level,
        B=B,
        method=method,
        ci_method=ci_method,
    )


def admissibility_sensitivity(
    correct: np.ndarray,
    total: np.ndarray,
    tau: float,
    B: int = 1000,
    seed: int = 0,
    method: Method = "binomial",
    level: float = 0.95,
) -> dict:
    """How stable is the admissibility mask ``h >= tau`` under resampling of helpfulness?

    Returns a dict of arrays (one entry per defender):
    ``h_hat``, ``h_ci`` (shape ``(2, n)``, Wilson), ``mask_hat`` and ``flip_rate`` (share of
    resamples where ``h_b >= tau`` disagrees with ``mask_hat``), plus ``tau``, ``B``, ``method``.
    """
    k, n = _check_counts(correct, total, ndim=1, names=("correct", "total"))
    tau = float(tau)
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"tau must be in [0, 1], got {tau}")
    B, level, method = _check_B(B), _check_level(level), _check_method(method)
    rng = np.random.default_rng(seed)

    h_hat = k / n
    mask_hat = h_hat >= tau - _TAU_TOL
    h_b = _resample_rates(k, n, B, rng, method)
    flip_rate = ((h_b >= tau - _TAU_TOL) != mask_hat).mean(axis=0)
    lo, hi = wilson_interval(k, n, level)
    return {
        "h_hat": h_hat,
        "h_ci": np.vstack([lo, hi]),
        "mask_hat": mask_hat,
        "flip_rate": flip_rate,
        "tau": tau,
        "B": B,
        "method": method,
    }


# -- adaptive sampling ------------------------------------------------------------------


def pivotal_cells(
    U: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    admissible_mask: np.ndarray | None = None,
    delta: float = 0.05,
) -> np.ndarray:
    """Cells whose estimates can move the equilibrium: the ``(m, n)`` bool mask of ``R × C``.

    ``R = supp(x) ∪ {a : (U y)_a >= v − delta}`` and
    ``C = supp(y) ∪ {admissible d : (xᵀU)_d <= v + delta}`` with ``v = xᵀ U y``.
    Inadmissible columns are never included.
    """
    U, mask = _check_inputs(U, admissible_mask)
    m, n = U.shape
    x = _check_mixture(x, m, "x")
    y = _check_mixture(y, n, "y")
    if y[~mask].sum() > 1e-12:
        raise ValueError("y puts mass on inadmissible columns")
    delta = float(delta)
    if not math.isfinite(delta) or delta < 0:
        raise ValueError(f"delta must be finite and >= 0, got {delta}")

    v = float(x @ U @ y)
    rows = (U @ y) >= v - delta
    rows[support(x)] = True
    cols = ((x @ U) <= v + delta) & mask
    cols[support(y)] = True
    cols &= mask
    return np.outer(rows, cols)


def samples_needed(
    leaks: np.ndarray,
    trials: np.ndarray,
    target_halfwidth: float = 0.08,
    level: float = 0.95,
    cap: int = 200,
) -> np.ndarray:
    """Extra games per cell until the Wilson half-width at the current ``p̂`` meets the target.

    Searches total sample sizes ``N`` from the current count up to ``cap``; a cell that cannot
    reach the target by ``cap`` gets ``cap − trials`` (never a total above ``cap``). Cells
    already at the target, or already at ``cap``, get 0.
    """
    k, n = _check_counts(leaks, trials)
    target = float(target_halfwidth)
    if not math.isfinite(target) or target <= 0:
        raise ValueError(f"target_halfwidth must be > 0, got {target_halfwidth}")
    if isinstance(cap, bool) or int(cap) != cap or cap < 1:
        raise ValueError(f"cap must be a positive integer, got {cap}")
    cap = int(cap)
    level = _check_level(level)

    p = (k / n).ravel()
    n_flat = n.ravel()
    out = np.zeros(p.size, dtype=np.int64)
    for i, (p_i, n_i) in enumerate(zip(p, n_flat, strict=True)):
        if n_i >= cap or wilson_halfwidth(p_i * n_i, n_i, level) <= target:
            continue
        Ns = np.arange(n_i + 1, cap + 1)
        ok = np.flatnonzero(wilson_halfwidth(p_i * Ns, Ns, level) <= target)
        out[i] = (Ns[ok[0]] if ok.size else cap) - n_i
    return out.reshape(k.shape)


def paired_defense_gain(
    leaks: np.ndarray,
    trials: np.ndarray,
    y_mixed: np.ndarray,
    y_pure: np.ndarray,
    B: int = 1000,
    level: float = 0.95,
    seed: int = 0,
    method: Method = "binomial",
) -> dict:
    """Out-of-sample randomization gain ``worst(y_pure) − worst(y_mixed)`` on fixed data.

    Both worst cases are computed on the *same* resampled matrices (a paired bootstrap), and
    the gain interval is the basic (reflected) interval ``[2ĝ − q_hi, 2ĝ − q_lo]``. The two
    worst-case leaks also get their simultaneous (Bonferroni) intervals.
    """
    k, n = _check_counts(leaks, trials)
    y_m = _check_mixture(y_mixed, k.shape[1], "y_mixed")
    y_p = _check_mixture(y_pure, k.shape[1], "y_pure")
    B, level, method = _check_B(B), _check_level(level), _check_method(method)
    rng = np.random.default_rng(seed)
    U = k / n
    worst_m, worst_p = float((U @ y_m).max()), float((U @ y_p).max())
    R = _resample_rates(k, n, B, rng, method)
    wm_b, wp_b = (R @ y_m).max(axis=1), (R @ y_p).max(axis=1)
    gain_b = wp_b - wm_b
    gain = worst_p - worst_m
    q_lo, q_hi = percentile_ci(gain_b, level)
    return {
        "worst_mixed": worst_m,
        "worst_pure": worst_p,
        "gain": gain,
        "gain_ci_basic": [
            float(np.clip(2 * gain - q_hi, -1, 1)),
            float(np.clip(2 * gain - q_lo, -1, 1)),
        ],
        "gain_se": float(gain_b.std(ddof=1)),
        "prob_gain_positive": float(np.mean(gain_b > _GAIN_POSITIVE_TOL)),
        "worst_mixed_ci_simultaneous": list(
            fixed_defense_ci(k, n, y_m, wm_b, "simultaneous", level)
        ),
        "worst_pure_ci_simultaneous": list(
            fixed_defense_ci(k, n, y_p, wp_b, "simultaneous", level)
        ),
        "level": level,
        "B": B,
        "method": method,
        "interval": "paired bootstrap, basic (reflected) interval",
    }
