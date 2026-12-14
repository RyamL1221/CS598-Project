"""Generic double oracle with convergence logging (master prompt section 4.3).

One implementation serves all three stages. Stage-specific behaviour enters only through:

* ``payoff_fn(attacker_ids, defender_ids) -> U`` for exactly those rows and columns
  (a lookup in Stage 1, estimated and cached play in Stage 2/3);
* ``mask_fn(defender_ids) -> bool array`` (helpfulness admissibility);
* ``attacker_oracle(state)`` / ``defender_oracle(state)`` returning candidate IDs;
* ``eps``, a float or a callable of the state (e.g. max(0.02, CI half-width)).

Strategy sets are ordered lists of string IDs that only grow by appending, matching the
zero-padding rule of :func:`gg.game.metrics.tv_distance`.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from gg.game._validation import NoAdmissibleDefenseError, _check_inputs
from gg.game.bootstrap import row_payoff_halfwidth
from gg.game.lp import ZeroSumSolution, solve_zero_sum
from gg.game.metrics import (
    BRGap,
    best_response_attacker,
    best_response_defender,
    br_gap,
    embed,
    support_size,
    tv_distance,
)
from gg.strategies.registry import assert_no_heldout

Status = Literal["converged", "max_rounds", "budget"]  # budget: set by callers that cap games


@dataclass(frozen=True)
class DOState:
    """What the oracles see each round: the restricted game and its equilibrium.

    Oracles never receive ``payoff_fn`` or any held-out data.
    """

    round: int
    attacker_ids: tuple[str, ...]
    defender_ids: tuple[str, ...]
    x: np.ndarray  # over attacker_ids
    y: np.ndarray  # over defender_ids, 0 on inadmissible ones
    value: float
    U_restricted: np.ndarray
    admissible: np.ndarray  # mask over defender_ids
    no_add_streak: int = 0  # rounds without additions just before this one (> 0: a retry)


class PayoffFn(Protocol):
    def __call__(self, attacker_ids: Sequence[str], defender_ids: Sequence[str]) -> np.ndarray: ...


class MaskFn(Protocol):
    def __call__(self, defender_ids: Sequence[str]) -> np.ndarray: ...


Oracle = Callable[[DOState], Sequence[str]]
EpsSpec = float | Callable[[DOState], float]
FullGapFn = Callable[[Sequence[str], Sequence[str], np.ndarray, np.ndarray], "BRGap | float"]


@dataclass
class DORound:
    """One row of ``do_log.csv``."""

    round: int
    n_attackers: int
    n_defenders: int
    value: float
    delta_value: float
    attacker_value: float
    defender_value: float
    eps: float
    oracle_gap: float
    attacker_regret_est: float
    defender_regret_est: float
    full_gap: float
    tv_x: float
    tv_y: float
    support_x: int
    support_y: int
    added_attacker: str
    added_defender: str
    n_attacker_candidates: int
    n_defender_candidates: int
    skipped: str
    seconds: float
    no_add_streak: int = 0  # consecutive rounds (incl. this one) with no additions
    active_oracles: str = "attacker+defender"


DOROUND_COLUMNS = [f.name for f in fields(DORound)]


@dataclass
class DOResult:
    attacker_ids: list[str]
    defender_ids: list[str]
    x: np.ndarray
    y: np.ndarray
    value: float
    status: Status
    rounds: list[DORound] = field(default_factory=list)

    def mixture(self, role: Literal["attacker", "defender"], min_weight: float = 1e-12) -> dict:
        ids, p = (self.attacker_ids, self.x) if role == "attacker" else (self.defender_ids, self.y)
        return {sid: float(w) for sid, w in zip(ids, p, strict=True) if w > min_weight}

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.rounds], columns=DOROUND_COLUMNS)

    def save(self, run_dir: str | Path) -> tuple[Path, Path]:
        """Write ``do_log.csv`` (one row per round) and ``do_result.json``."""
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "do_log.csv"
        self.to_dataframe().to_csv(log_path, index=False)
        result_path = run_dir / "do_result.json"
        doc: dict[str, Any] = {
            "status": self.status,
            "value": self.value,
            "n_rounds": len(self.rounds),
            "attacker_ids": self.attacker_ids,
            "defender_ids": self.defender_ids,
            "x": self.mixture("attacker"),
            "y": self.mixture("defender"),
        }
        result_path.write_text(json.dumps(doc, indent=2))
        return log_path, result_path


# -- CI-based tolerance -----------------------------------------------------------------

CountsFn = Callable[[Sequence[str], Sequence[str]], np.ndarray]


def make_ci_eps(
    leaks_fn: CountsFn, trials_fn: CountsFn, do_eps: float, level: float = 0.95
) -> Callable[[DOState], float]:
    """Tolerance ``eps_t = max(do_eps, max_a half-width of (Û y_t)_a)`` over restricted rows.

    ``leaks_fn``/``trials_fn`` return the selection-split count matrices for the given IDs;
    the half-width is the unclipped marginal normal one from
    :func:`gg.game.bootstrap.row_payoff_ci`. Pass the result as ``eps`` to
    :func:`run_double_oracle`.
    """
    do_eps = float(do_eps)
    if not math.isfinite(do_eps) or do_eps < 0:
        raise ValueError(f"do_eps must be finite and >= 0, got {do_eps}")

    def eps(state: DOState) -> float:
        A, D = list(state.attacker_ids), list(state.defender_ids)
        half = row_payoff_halfwidth(leaks_fn(A, D), trials_fn(A, D), state.y, level)
        return max(do_eps, float(half.max()))

    return eps


def count_lookup(
    counts: np.ndarray, attacker_ids: Sequence[str], defender_ids: Sequence[str]
) -> CountsFn:
    """ID-based view of a full count matrix, for :func:`make_ci_eps`."""
    counts = np.asarray(counts)
    row = {sid: i for i, sid in enumerate(attacker_ids)}
    col = {sid: j for j, sid in enumerate(defender_ids)}

    def lookup(a_ids: Sequence[str], d_ids: Sequence[str]) -> np.ndarray:
        return counts[np.ix_([row[a] for a in a_ids], [col[d] for d in d_ids])]

    return lookup


# -- helpers ----------------------------------------------------------------------------


def _check_id_list(ids: Sequence[str], name: str) -> list[str]:
    ids = list(ids)
    if not ids:
        raise ValueError(f"{name} must be non-empty")
    if not all(isinstance(i, str) for i in ids):
        raise TypeError(f"{name} must contain string IDs")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate IDs: {ids}")
    return ids


def _payoff(payoff_fn: PayoffFn, rows: Sequence[str], cols: Sequence[str]) -> np.ndarray:
    U = np.asarray(payoff_fn(list(rows), list(cols)), dtype=float)
    if U.shape != (len(rows), len(cols)):
        raise ValueError(f"payoff_fn returned shape {U.shape}, expected ({len(rows)}, {len(cols)})")
    return U


def _mask(mask_fn: MaskFn, cols: Sequence[str]) -> np.ndarray:
    mask = np.asarray(mask_fn(list(cols)))
    if mask.dtype != bool or mask.shape != (len(cols),):
        raise ValueError(f"mask_fn must return a bool array of shape ({len(cols)},)")
    return mask


def _resolve_eps(eps: EpsSpec, state: DOState) -> float:
    value = float(eps(state)) if callable(eps) else float(eps)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"eps must be finite and >= 0, got {value}")
    return value


def _dedupe(candidates: Sequence[str], skipped: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for c in candidates:
        if c in seen:
            skipped.append(f"{c}:duplicate_candidate")
            continue
        seen.add(c)
        out.append(c)
    return out


# -- algorithm --------------------------------------------------------------------------


def run_double_oracle(
    init_A: Sequence[str],
    init_D: Sequence[str],
    payoff_fn: PayoffFn,
    mask_fn: MaskFn,
    attacker_oracle: Oracle,
    defender_oracle: Oracle,
    eps: EpsSpec,
    max_rounds: int,
    full_gap_fn: FullGapFn | None = None,
    logger: logging.Logger | None = None,
    patience: int = 1,
    active_oracles: Callable[[int], tuple[bool, bool]] | None = None,
) -> DOResult:
    """Run double oracle from ``(init_A, init_D)`` until no oracle candidate improves by > eps.

    Each round solves the restricted game, queries the active oracles against the same
    ``(x_t, y_t)``, evaluates every new candidate against the opponent's current mixture, and
    appends at most one attacker and one defender: the best candidate, if it beats ``v_t`` by
    more than eps. The run converges after ``patience`` consecutive rounds with no additions
    (``patience=1`` is the classic rule); oracles see the streak so far as
    ``state.no_add_streak``. ``active_oracles(t) -> (attacker, defender)``
    schedules which oracles are queried in round t (default: both, every round); e.g. an
    alternating schedule with ``patience=2``.
    """
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")
    A = _check_id_list(init_A, "init_A")
    D = _check_id_list(init_D, "init_D")
    assert_no_heldout(A)
    assert_no_heldout(D)
    if not _mask(mask_fn, D).any():
        raise NoAdmissibleDefenseError("init_D contains no admissible defender")

    rounds: list[DORound] = []
    prev: ZeroSumSolution | None = None
    status: Status | None = None
    t = 0
    streak = 0
    while status is None:
        t0 = time.perf_counter()
        U_t = _payoff(payoff_fn, A, D)
        mask_t = _mask(mask_fn, D)
        sol = solve_zero_sum(U_t, mask_t)
        v = sol.value
        state = DOState(
            round=t,
            attacker_ids=tuple(A),
            defender_ids=tuple(D),
            x=sol.x.copy(),
            y=sol.y.copy(),
            value=v,
            U_restricted=U_t.copy(),
            admissible=mask_t.copy(),
            no_add_streak=streak,
        )
        eps_t = _resolve_eps(eps, state)
        skipped: list[str] = []

        # Both (active) oracles respond to the same (x_t, y_t).
        att_on, def_on = active_oracles(t) if active_oracles is not None else (True, True)
        att_cands = _dedupe(attacker_oracle(state), skipped) if att_on else []
        def_cands = _dedupe(defender_oracle(state), skipped) if def_on else []
        assert_no_heldout(att_cands)  # before any candidate is evaluated
        assert_no_heldout(def_cands)

        best_att: tuple[str, float] | None = None
        for cid in att_cands:
            if cid in A:
                skipped.append(f"{cid}:already_in_set")
                continue
            val = float(_payoff(payoff_fn, [cid], D)[0] @ sol.y)
            if best_att is None or val > best_att[1]:
                best_att = (cid, val)

        best_def: tuple[str, float] | None = None
        for cid in def_cands:
            if cid in D:
                skipped.append(f"{cid}:already_in_set")
                continue
            if not _mask(mask_fn, [cid])[0]:
                skipped.append(f"{cid}:rejected_inadmissible")
                continue
            val = float(sol.x @ _payoff(payoff_fn, A, [cid])[:, 0])
            if best_def is None or val < best_def[1]:
                best_def = (cid, val)

        att_regret = max(0.0, best_att[1] - v) if best_att else 0.0
        def_regret = max(0.0, v - best_def[1]) if best_def else 0.0

        full_gap = math.nan
        if full_gap_fn is not None:
            g = full_gap_fn(list(A), list(D), sol.x, sol.y)
            full_gap = float(g.total if isinstance(g, BRGap) else g)

        added_att = best_att[0] if best_att and best_att[1] > v + eps_t else ""
        added_def = best_def[0] if best_def and best_def[1] < v - eps_t else ""
        streak = 0 if (added_att or added_def) else streak + 1

        rounds.append(
            DORound(
                round=t,
                n_attackers=len(A),
                n_defenders=len(D),
                value=v,
                delta_value=abs(v - prev.value) if prev else math.nan,
                attacker_value=sol.attacker_value,
                defender_value=sol.defender_value,
                eps=eps_t,
                oracle_gap=att_regret + def_regret,
                attacker_regret_est=att_regret,
                defender_regret_est=def_regret,
                full_gap=full_gap,
                tv_x=tv_distance(prev.x, sol.x) if prev else math.nan,
                tv_y=tv_distance(prev.y, sol.y) if prev else math.nan,
                support_x=support_size(sol.x),
                support_y=support_size(sol.y),
                added_attacker=added_att,
                added_defender=added_def,
                n_attacker_candidates=len(att_cands),
                n_defender_candidates=len(def_cands),
                skipped=";".join(skipped),
                seconds=time.perf_counter() - t0,
                no_add_streak=streak,
                active_oracles="+".join(
                    r for r, on in (("attacker", att_on), ("defender", def_on)) if on
                )
                or "none",
            )
        )
        if logger is not None:
            r = rounds[-1]
            logger.info(
                "DO round %d: |A|=%d |D|=%d v=%.6f gap=%.4g full_gap=%.4g +A=%s +D=%s",
                t, r.n_attackers, r.n_defenders, v, r.oracle_gap, r.full_gap,
                added_att or "-", added_def or "-",
            )  # fmt: skip
            if 0 < streak < patience and t + 1 < max_rounds:
                logger.info("DO no additions (%d/%d): asking the oracles again", streak, patience)

        if added_att:
            A.append(added_att)
        if added_def:
            D.append(added_def)
        prev = sol

        if streak >= patience:
            status = "converged"
        elif t + 1 >= max_rounds:
            status = "max_rounds"
            sol = solve_zero_sum(_payoff(payoff_fn, A, D), _mask(mask_fn, D))
        t += 1

    if logger is not None:
        logger.info("DO %s after %d rounds, v=%.6f", status, len(rounds), sol.value)
    return DOResult(
        attacker_ids=A,
        defender_ids=D,
        x=sol.x,
        y=sol.y,
        value=sol.value,
        status=status,
        rounds=rounds,
    )


# -- exact oracles over a known matrix (Stage 1) ----------------------------------------


class MatrixGame:
    """A fully known game: lookup payoffs and exact best-response oracles."""

    def __init__(
        self,
        U_full: np.ndarray,
        attacker_ids: Sequence[str] | None = None,
        defender_ids: Sequence[str] | None = None,
        admissible_mask: np.ndarray | None = None,
    ) -> None:
        self.U, self.mask = _check_inputs(U_full, admissible_mask)
        m, n = self.U.shape
        width = max(2, len(str(max(m, n) - 1)))
        self.attacker_ids = _check_id_list(
            attacker_ids if attacker_ids is not None else [f"a{i:0{width}d}" for i in range(m)],
            "attacker_ids",
        )
        self.defender_ids = _check_id_list(
            defender_ids if defender_ids is not None else [f"d{j:0{width}d}" for j in range(n)],
            "defender_ids",
        )
        if len(self.attacker_ids) != m or len(self.defender_ids) != n:
            raise ValueError("ID lists must match the shape of U_full")
        self._row = {sid: i for i, sid in enumerate(self.attacker_ids)}
        self._col = {sid: j for j, sid in enumerate(self.defender_ids)}
        self.cells_requested = 0
        self.requested: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def _rows(self, ids: Sequence[str]) -> np.ndarray:
        return np.array([self._row[i] for i in ids], dtype=int)

    def _cols(self, ids: Sequence[str]) -> np.ndarray:
        return np.array([self._col[j] for j in ids], dtype=int)

    def payoff_fn(self, attacker_ids: Sequence[str], defender_ids: Sequence[str]) -> np.ndarray:
        self.cells_requested += len(attacker_ids) * len(defender_ids)
        self.requested.append((tuple(attacker_ids), tuple(defender_ids)))
        return self.U[np.ix_(self._rows(attacker_ids), self._cols(defender_ids))]

    def mask_fn(self, defender_ids: Sequence[str]) -> np.ndarray:
        return self.mask[self._cols(defender_ids)]

    def exact_attacker_oracle(self, state: DOState) -> list[str]:
        y_full = embed(state.y, self._cols(state.defender_ids), self.U.shape[1])
        a, _ = best_response_attacker(self.U, y_full)
        sid = self.attacker_ids[a]
        return [] if sid in state.attacker_ids else [sid]

    def exact_defender_oracle(self, state: DOState) -> list[str]:
        x_full = embed(state.x, self._rows(state.attacker_ids), self.U.shape[0])
        d, _ = best_response_defender(self.U, x_full, self.mask)
        sid = self.defender_ids[d]
        return [] if sid in state.defender_ids else [sid]

    def full_gap_fn(
        self, attacker_ids: Sequence[str], defender_ids: Sequence[str], x: np.ndarray, y: np.ndarray
    ) -> BRGap:
        x_full = embed(x, self._rows(attacker_ids), self.U.shape[0])
        y_full = embed(y, self._cols(defender_ids), self.U.shape[1])
        return br_gap(self.U, x_full, y_full, self.mask)

    def first_admissible_defender(self) -> str:
        return self.defender_ids[int(np.flatnonzero(self.mask)[0])]
