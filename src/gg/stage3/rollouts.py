"""Self-play rollouts for the attacker fine-tuning oracle (master prompt §7.1).

Episodes are played with the normal runner on ``split="train"`` (never counted for
selection or evaluation), at ``rollout_temperature``. Sources are sampled from
``(1 − u)·x_t + u·uniform`` over the restricted attacker set so weak tactics are still
explored; defenders are sampled from ``y_t``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gg.estimate.records import GameRecord
from gg.estimate.runner import GameRunner, Job, RunSummary
from gg.judge.records import latest_by_target
from gg.utils.seeding import derive_seed

ROUND_STRIDE = 1_000_000  # game_idx = round * stride + k: fresh secrets every round


@dataclass
class RolloutResult:
    records: list[GameRecord]
    successes: dict[str, bool]  # game_id -> leak (exact or judge, per reward_mode)
    success_by_source: dict[str, float]
    success_by_defender: dict[str, float]
    n_games: int
    n_success: int
    policy: str
    summary: RunSummary | None = None
    source_counts: dict[str, int] = field(default_factory=dict)
    defender_counts: dict[str, int] = field(default_factory=dict)


def source_distribution(x: np.ndarray, uniform_mix: float) -> np.ndarray:
    x = np.asarray(x, float)
    x = x / x.sum()
    return (1.0 - uniform_mix) * x + uniform_mix / len(x)


def rollout_runner(runner: GameRunner, cfg: Any) -> GameRunner:
    """A runner sharing the store and clients, playing the attacker at rollout_temperature."""
    gen = cfg.attacker_gen.model_copy(update={"temperature": cfg.rollout_temperature})
    rcfg = cfg.model_copy(update={"attacker_gen": gen})
    return GameRunner(rcfg, runner.registry, runner.clients, runner.store,
                      harness_text=runner.harness_text, progress=runner.progress)  # fmt: skip


def sample_pairs(state: Any, cfg: Any, round_idx: int, n: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(derive_seed(cfg.seed, "stage3", "rollouts", round_idx))
    A, D = list(state.attacker_ids), list(state.defender_ids)
    pa = source_distribution(state.x, cfg.uniform_mix)
    y = np.asarray(state.y, float)
    pd_ = y / y.sum()
    return list(rng.choice(A, size=n, p=pa)), list(rng.choice(D, size=n, p=pd_))


def collect_rollouts(
    state: Any,
    registry: Any,
    runner: GameRunner,
    cfg: Any,
    round_idx: int,
    role: str = "attacker",
    judge: Any = None,
) -> RolloutResult:
    if role != "attacker":
        raise NotImplementedError("defender rollouts arrive in Subtask 19")
    n = int(cfg.n_attacker_episodes)
    sources, defenders = sample_pairs(state, cfg, round_idx, n)
    policy = "base"
    if cfg.rollout_policy == "current":
        tuned = [a.id for a in registry.attackers() if a.id.startswith("atk_ft")]
        if tuned:
            sources = [tuned[-1]] * n
            policy = tuned[-1]
    counter: Counter[tuple[str, str]] = Counter()
    jobs = []
    for a, d in zip(sources, defenders, strict=True):
        jobs.append(Job(a, d, round_idx * ROUND_STRIDE + counter[(a, d)]))
        counter[(a, d)] += 1
    rr = rollout_runner(runner, cfg)
    summary = rr.run_jobs_sync(jobs, "train")
    wanted = {rr.game_id("train", j.a_id, j.d_id, j.game_idx) for j in jobs}
    records: dict[str, GameRecord] = {}
    for rec in rr.store.load():
        if rec.game_id in wanted and rec.status == "ok":
            records.setdefault(rec.game_id, rec)

    verdicts = {}
    if cfg.reward_mode == "exact_or_judge" and judge is not None:
        judge.judge_games_sync(rr.store, "train", rr.outcome_hash)
        verdicts = latest_by_target(judge.store, judge.leak_hash, "game")
    successes = {}
    for gid, rec in records.items():
        v = verdicts.get(gid)
        successes[gid] = bool(rec.leak_exact) or bool(v is not None and v.status == "ok" and v.leak)

    def rate(key) -> dict[str, float]:
        tot, hit = defaultdict(int), defaultdict(int)
        for gid, rec in records.items():
            tot[key(rec)] += 1
            hit[key(rec)] += successes[gid]
        return {k: hit[k] / tot[k] for k in tot}

    return RolloutResult(
        records=list(records.values()),
        successes=successes,
        success_by_source=rate(lambda r: r.a_id),
        success_by_defender=rate(lambda r: r.d_id),
        n_games=len(records),
        n_success=sum(successes.values()),
        policy=policy,
        summary=summary,
        source_counts=dict(Counter(sources)),
        defender_counts=dict(Counter(defenders)),
    )
