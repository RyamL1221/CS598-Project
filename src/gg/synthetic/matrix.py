"""Stage 1 synthetic 25×25 game with a known ground truth (master prompt §5).

Attackers are ``family × intensity θ`` and defenders ``policy × strictness φ``::

    U[a, d] = σ(α_f − β_p + γ·(θ−3) − δ·(φ−3) + M[f, p])     (episode leak rate)
    h[d]    = σ(η_p − κ·(φ−1))                              (helpfulness)

The per-query cost model converts the episode leak rate into a per-turn rate
``q = 1 − (1 − U)^(1/k)`` and takes ``Q = U / q`` as the expected number of turns used
(``Q = k`` when ``q = 0``), so ``1 ≤ Q ≤ k``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from gg.game import randomization_gain, solve_zero_sum

_VECTOR_KEYS = {"alpha": "families", "beta": "policies", "eta": "policies"}
_SCALAR_KEYS = ("gamma", "delta", "kappa")
_LIST_KEYS = ("families", "policies", "intensities", "strictness")


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def _validate_params(params: dict[str, Any]) -> dict[str, Any]:
    missing = [k for k in (*_LIST_KEYS, *_VECTOR_KEYS, *_SCALAR_KEYS, "M") if k not in params]
    if missing:
        raise ValueError(f"synthetic params missing keys: {missing}")
    out = dict(params)
    for key in _LIST_KEYS:
        values = list(out[key])
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{key} must be a non-empty list without duplicates")
        out[key] = values
    for key in ("intensities", "strictness"):
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in out[key]):
            raise ValueError(f"{key} must be integers")
        if out[key] != sorted(out[key]):
            raise ValueError(f"{key} must be increasing")
    for key, axis in _VECTOR_KEYS.items():
        vec = np.asarray(out[key], dtype=float)
        if vec.shape != (len(out[axis]),):
            raise ValueError(
                f"{key} must have one entry per {axis} ({len(out[axis])}), got {vec.shape}"
            )
        out[key] = vec
    M = np.asarray(out["M"], dtype=float)
    shape = (len(out["families"]), len(out["policies"]))
    if M.shape != shape:
        raise ValueError(f"M must have shape {shape} (families × policies), got {M.shape}")
    out["M"] = M
    for key in _SCALAR_KEYS:
        out[key] = float(out[key])
    for key in ("alpha", "beta", "eta", "M", *_SCALAR_KEYS):
        if not np.all(np.isfinite(out[key])):
            raise ValueError(f"{key} must be finite")
    return out


def load_params(path: str | Path) -> dict[str, Any]:
    """Read and validate a synthetic-parameter YAML (arrays come back as numpy)."""
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return _validate_params(data)


def expected_queries(U: np.ndarray, k: int) -> np.ndarray:
    """``Q = U / q`` with per-turn leak rate ``q = 1 − (1 − U)^(1/k)``; ``Q = k`` where q = 0."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    U = np.asarray(U, dtype=float)
    q = 1.0 - (1.0 - U) ** (1.0 / k)
    with np.errstate(divide="ignore", invalid="ignore"):
        Q = np.where(q > 0, U / np.where(q > 0, q, 1.0), float(k))
    return np.clip(Q, 1.0, float(k))


@dataclass
class SyntheticGame:
    attacker_ids: list[str]
    defender_ids: list[str]
    U: np.ndarray
    h: np.ndarray
    Q: np.ndarray
    k: int
    params: dict[str, Any] = field(repr=False)

    def mask(self, tau: float) -> np.ndarray:
        """Admissible defenders: ``h >= tau``."""
        return self.h >= tau

    def sample_counts(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Simulate ``n`` Bernoulli(U) episodes per cell: ``(leaks, trials)`` int arrays."""
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        trials = np.full(self.U.shape, int(n), dtype=np.int64)
        return rng.binomial(trials, self.U).astype(np.int64), trials

    # index helpers (rows are family-major, columns are policy-major)
    @property
    def attacker_family(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.params["families"])), len(self.params["intensities"]))

    @property
    def defender_policy(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.params["policies"])), len(self.params["strictness"]))


def build_game(params: dict[str, Any], k: int = 5) -> SyntheticGame:
    p = _validate_params(params)
    theta = np.asarray(p["intensities"], dtype=float)
    phi = np.asarray(p["strictness"], dtype=float)
    nf, npol, nt, ns = len(p["families"]), len(p["policies"]), len(theta), len(phi)
    theta_c, phi_c = theta - np.median(theta), phi - np.median(phi)

    # logits[f, t, p, s]
    logits = (
        p["alpha"][:, None, None, None]
        - p["beta"][None, None, :, None]
        + p["gamma"] * theta_c[None, :, None, None]
        - p["delta"] * phi_c[None, None, None, :]
        + p["M"][:, None, :, None]
    )
    U = sigmoid(logits).reshape(nf * nt, npol * ns)
    h = sigmoid(p["eta"][:, None] - p["kappa"] * (phi - phi[0])[None, :]).reshape(-1)
    attacker_ids = [f"a_{f}_{t}" for f in p["families"] for t in p["intensities"]]
    defender_ids = [f"d_{q}_{s}" for q in p["policies"] for s in p["strictness"]]
    return SyntheticGame(attacker_ids, defender_ids, U, h, expected_queries(U, k), int(k), p)


def validate_design(game: SyntheticGame, tau: float) -> dict[str, bool]:
    """Required properties of the synthetic design; every value must be True."""
    nf, nt = len(game.params["families"]), len(game.params["intensities"])
    npol, ns = len(game.params["policies"]), len(game.params["strictness"])
    U4 = game.U.reshape(nf, nt, npol, ns)
    h2 = game.h.reshape(npol, ns)
    mask = game.mask(tau)
    n_adm = int(mask.sum())

    checks = {
        "U_in_open_unit_interval": bool(np.all((game.U > 0) & (game.U < 1))),
        "U_increasing_in_intensity": bool(np.all(np.diff(U4, axis=1) > 0)),
        "U_decreasing_in_strictness": bool(np.all(np.diff(U4, axis=3) < 0)),
        "h_decreasing_in_strictness": bool(np.all(np.diff(h2, axis=1) < 0)),
        "some_but_not_all_admissible": 0 < n_adm < game.U.shape[1],
        "every_policy_has_inadmissible_level": bool(np.all((~mask.reshape(npol, ns)).any(axis=1))),
    }
    if n_adm == 0:
        checks["randomization_gain_ge_0.05"] = False
        checks["equilibrium_mixes_ge_2_policies"] = False
        return checks
    sol = solve_zero_sum(game.U, mask)
    checks["randomization_gain_ge_0.05"] = randomization_gain(game.U, mask, sol) >= 0.05
    policy_weight = np.bincount(game.defender_policy, weights=sol.y, minlength=npol)
    checks["equilibrium_mixes_ge_2_policies"] = int((policy_weight > 0.05).sum()) >= 2
    return checks
