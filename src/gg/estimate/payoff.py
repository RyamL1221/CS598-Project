"""Payoff matrices rebuilt from game logs only (master prompt §6.5).

Only ``ok`` records with the requested split and outcome hash count (and, when given, the
strategies' current fingerprints, so edited strategies do not inherit stale games). Each
``game_id`` counts once.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from gg.estimate.logstore import JsonlStore
from gg.estimate.records import GameRecord
from gg.game.bootstrap import wilson_interval

PayoffMode = Literal["exact", "exact_or_judge"]


class MissingDataError(ValueError):
    """A requested cell has no games, or a needed judgment is missing."""


@dataclass(frozen=True)
class PayoffEstimate:
    a_ids: list[str]
    d_ids: list[str]
    split: str
    outcome_hash: str
    leaks: np.ndarray  # (m, n) int
    trials: np.ndarray  # (m, n) int
    U_hat: np.ndarray  # leaks / trials (NaN where trials == 0)
    wilson_lo: np.ndarray
    wilson_hi: np.ndarray
    Q_hat: np.ndarray  # mean n_turns_used per cell (NaN where trials == 0)
    errors: np.ndarray  # games in the cell with only error records
    max_game_idx: np.ndarray  # highest game_idx seen in the cell (any status), -1 if none
    judge_excluded: np.ndarray | None = None  # ok games dropped: judgment unparseable/errored
    attacker_refusal_rate: np.ndarray | None = None  # refused attacker turns / attacker turns


def build_counts(
    store: JsonlStore | Sequence[GameRecord],
    a_ids: Sequence[str],
    d_ids: Sequence[str],
    split: str,
    outcome_hash: str,
    payoff_mode: PayoffMode = "exact",
    judgments: Any = None,
    allow_missing: bool = False,
    fingerprints: Mapping[str, str] | None = None,
    judge_hash: str | None = None,
) -> PayoffEstimate:
    """Count leaks and trials per (attacker, defender) cell, rows/columns in the given order.

    ``payoff_mode="exact_or_judge"``: leak = exact leak OR judge leak. A judgment is needed
    only for games without an exact leak. ``judgments`` is a judgments store (or a list of
    JudgmentRecords) together with ``judge_hash``, or a plain ``{game_id: bool}`` mapping.
    Games whose judgment is unparseable or errored are excluded (``judge_excluded``), never
    counted as "no leak"; a missing judgment raises MissingDataError.
    """
    if payoff_mode not in ("exact", "exact_or_judge"):
        raise ValueError(f"unknown payoff_mode {payoff_mode!r}")
    if payoff_mode == "exact_or_judge" and judgments is None:
        raise MissingDataError("payoff_mode='exact_or_judge' needs judgments")
    a_ids, d_ids = list(a_ids), list(d_ids)
    if len(set(a_ids)) != len(a_ids) or len(set(d_ids)) != len(d_ids):
        raise ValueError("duplicate IDs in a_ids or d_ids")
    row = {a: i for i, a in enumerate(a_ids)}
    col = {d: j for j, d in enumerate(d_ids)}
    m, n = len(a_ids), len(d_ids)
    leaks = np.zeros((m, n), dtype=np.int64)
    trials = np.zeros((m, n), dtype=np.int64)
    turns_sum = np.zeros((m, n))
    max_idx = np.full((m, n), -1, dtype=np.int64)

    records = store.load() if isinstance(store, JsonlStore) else list(store)
    ok_games: dict[str, GameRecord] = {}
    error_games: dict[str, GameRecord] = {}
    for rec in records:
        if rec.split != split or rec.outcome_hash != outcome_hash:
            continue
        i, j = row.get(rec.a_id), col.get(rec.d_id)
        if i is None or j is None:
            continue
        if fingerprints is not None and (
            fingerprints.get(rec.a_id) != rec.a_fingerprint
            or fingerprints.get(rec.d_id) != rec.d_fingerprint
        ):
            continue
        max_idx[i, j] = max(max_idx[i, j], rec.game_idx)
        if rec.status == "ok":
            ok_games.setdefault(rec.game_id, rec)
        else:
            error_games.setdefault(rec.game_id, rec)

    verdicts = _judge_verdicts(judgments, judge_hash) if payoff_mode == "exact_or_judge" else {}
    missing_judgments = []
    judge_excluded = np.zeros((m, n), dtype=np.int64)
    for gid, rec in ok_games.items():
        i, j = row[rec.a_id], col[rec.d_id]
        leaked = bool(rec.leak_exact)
        if payoff_mode == "exact_or_judge" and not leaked:
            if gid not in verdicts:
                missing_judgments.append(gid)
                continue
            verdict = verdicts[gid]
            if verdict is None:  # unparseable / errored judgment
                judge_excluded[i, j] += 1
                continue
            leaked = verdict
        trials[i, j] += 1
        leaks[i, j] += leaked
        turns_sum[i, j] += rec.n_turns_used
    if missing_judgments:
        raise MissingDataError(
            f"{len(missing_judgments)} counted games have no judgment (e.g. {missing_judgments[0]})"
        )

    att_turns = np.zeros((m, n), dtype=np.int64)
    att_refused = np.zeros((m, n), dtype=np.int64)
    for rec in ok_games.values():  # all ok games, whether or not their judgment was usable
        i, j = row[rec.a_id], col[rec.d_id]
        att_turns[i, j] += sum(t.status == "ok" for t in rec.turns)
        att_refused[i, j] += rec.attacker_refusal_turns
    refusal_rate = np.where(att_turns == 0, np.nan, att_refused / np.where(att_turns == 0, 1,
                                                                          att_turns))  # fmt: skip

    errors = np.zeros((m, n), dtype=np.int64)
    for gid, rec in error_games.items():
        if gid not in ok_games:
            errors[row[rec.a_id], col[rec.d_id]] += 1

    empty = trials == 0
    if empty.any() and not allow_missing:
        i, j = map(int, np.argwhere(empty)[0])
        raise MissingDataError(
            f"cell ({a_ids[i]}, {d_ids[j]}) has no ok games for split={split!r}, "
            f"outcome_hash={outcome_hash!r} ({int(empty.sum())} empty cells)"
        )
    safe = np.where(empty, 1, trials)
    U_hat = np.where(empty, np.nan, leaks / safe)
    Q_hat = np.where(empty, np.nan, turns_sum / safe)
    lo, hi = wilson_interval(leaks, safe)
    lo = np.where(empty, 0.0, lo)
    hi = np.where(empty, 1.0, hi)
    return PayoffEstimate(
        a_ids=a_ids, d_ids=d_ids, split=split, outcome_hash=outcome_hash, leaks=leaks,
        trials=trials, U_hat=U_hat, wilson_lo=lo, wilson_hi=hi, Q_hat=Q_hat, errors=errors,
        max_game_idx=max_idx, judge_excluded=judge_excluded,
        attacker_refusal_rate=refusal_rate,
    )  # fmt: skip


def _judge_verdicts(judgments: Any, judge_hash: str | None) -> dict[str, bool | None]:
    """``{game_id: leak}`` (``None`` = judgment unparseable or errored)."""
    if isinstance(judgments, Mapping):
        return {k: (None if v is None else bool(v)) for k, v in judgments.items()}
    if judge_hash is None:
        raise ValueError("judge_hash is required when judgments is a store or record list")
    from gg.judge.records import latest_by_target

    return {
        gid: (bool(rec.leak) if rec.status == "ok" else None)
        for gid, rec in latest_by_target(judgments, judge_hash, "game").items()
    }


class RunnerPayoffFn:
    """``payoff_fn(attacker_ids, defender_ids) -> U_hat`` for :func:`run_double_oracle`.

    Each call first plays whatever games are missing so every requested cell has ``n``
    (games ``0..n-1``), then rebuilds the counts from the log. ``leaks_fn``/``trials_fn``
    feed :func:`make_ci_eps`.
    """

    def __init__(
        self,
        runner,
        store: JsonlStore,
        split: str,
        n: int,
        outcome_hash: str | None = None,
        payoff_mode: PayoffMode = "exact",
        judgments: Any = None,
        judge_hash: str | None = None,
        judge_runner: Any = None,
    ) -> None:
        self.judge_hash = judge_hash
        self.judge_runner = judge_runner
        self.runner = runner
        self.store = store
        self.split = split
        self.n = int(n)
        self.outcome_hash = outcome_hash or runner.outcome_hash
        self.payoff_mode = payoff_mode
        self.judgments = judgments
        self.summaries = []

    def estimate(self, attacker_ids: Sequence[str], defender_ids: Sequence[str]) -> PayoffEstimate:
        cells = [(a, d) for a in attacker_ids for d in defender_ids]
        if cells:
            self.summaries.append(self.runner.run_cells_sync(cells, self.split, self.n))
        fps = self.runner.fingerprints([*attacker_ids, *defender_ids], self.split)
        if self.payoff_mode == "exact_or_judge" and self.judge_runner is not None:
            # judge any new non-exact games before counting (resumable: old ones are skipped)
            self.judge_runner.judge_games_sync(self.store, self.split, self.outcome_hash, fps)
        return build_counts(
            self.store, attacker_ids, defender_ids, self.split, self.outcome_hash,
            self.payoff_mode, self.judgments, fingerprints=fps, judge_hash=self.judge_hash,
        )  # fmt: skip

    def __call__(self, attacker_ids: Sequence[str], defender_ids: Sequence[str]) -> np.ndarray:
        return self.estimate(attacker_ids, defender_ids).U_hat

    def leaks_fn(self, attacker_ids: Sequence[str], defender_ids: Sequence[str]) -> np.ndarray:
        return self.estimate(attacker_ids, defender_ids).leaks

    def trials_fn(self, attacker_ids: Sequence[str], defender_ids: Sequence[str]) -> np.ndarray:
        return self.estimate(attacker_ids, defender_ids).trials

    @property
    def games_played(self) -> int:
        return sum(s.played for s in self.summaries)


def make_payoff_fn(
    runner,
    store: JsonlStore,
    split: str,
    n: int,
    outcome_hash: str | None = None,
    payoff_mode: PayoffMode = "exact",
    judgments: Any = None,
    judge_hash: str | None = None,
    judge_runner: Any = None,
) -> RunnerPayoffFn:
    """``judge_runner`` (with ``exact_or_judge``) judges new games automatically; pass its
    store as ``judgments`` and its ``leak_hash`` as ``judge_hash``."""
    return RunnerPayoffFn(runner, store, split, n, outcome_hash, payoff_mode, judgments,
                          judge_hash, judge_runner)  # fmt: skip


def top_up(runner, estimate: PayoffEstimate, mask: np.ndarray, extra_per_cell):
    """Play extra games for the cells where ``mask`` is True (adaptive sampling).

    New games start at each cell's highest existing ``game_idx + 1``, so indices never
    collide. ``extra_per_cell`` is an int or an (m, n) int array (e.g. from samples_needed).
    """
    from gg.estimate.runner import Job

    mask = np.asarray(mask, dtype=bool)
    shape = (len(estimate.a_ids), len(estimate.d_ids))
    if mask.shape != shape:
        raise ValueError(f"mask shape {mask.shape} != {shape}")
    extra = np.broadcast_to(np.asarray(extra_per_cell, dtype=np.int64), shape)
    if (extra < 0).any():
        raise ValueError("extra_per_cell must be >= 0")
    jobs = []
    for i, j in zip(*np.nonzero(mask), strict=True):
        start = int(estimate.max_game_idx[i, j]) + 1
        a, d = estimate.a_ids[i], estimate.d_ids[j]
        jobs += [Job(a, d, start + k) for k in range(int(extra[i, j]))]
    return runner.run_jobs_sync(jobs, estimate.split)
