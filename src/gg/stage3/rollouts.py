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

from gg.env.leak import NEAR_MISS_MAX_SPAN, NEAR_MISS_MIN_CHARS
from gg.estimate.payoff import needs_judge, payoff_leak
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


def _success(rec: GameRecord, cfg: Any, verdict: Any) -> bool:
    """A leak under ``cfg.reward_mode`` (see :func:`gg.estimate.payoff.payoff_leak`); a
    missing or unusable judgment counts as no judge leak."""
    min_chars = getattr(cfg, "near_miss_min_chars", NEAR_MISS_MIN_CHARS)
    max_span = getattr(cfg, "near_miss_max_span", NEAR_MISS_MAX_SPAN)
    return bool(payoff_leak(rec, cfg.reward_mode, verdict, min_chars, max_span))


def source_distribution(x: np.ndarray, uniform_mix: float) -> np.ndarray:
    x = np.asarray(x, float)
    x = x / x.sum()
    return (1.0 - uniform_mix) * x + uniform_mix / len(x)


def rollout_runner(runner: GameRunner, cfg: Any) -> GameRunner:
    """A runner sharing the store and clients, playing the attacker at rollout_temperature."""
    gen = cfg.attacker_gen.model_copy(update={"temperature": cfg.rollout_temperature})
    rcfg = cfg.model_copy(update={"attacker_gen": gen})
    return GameRunner(
        rcfg,
        runner.registry,
        runner.clients,
        runner.store,
        harness_text=runner.harness_text,
        progress=runner.progress,
    )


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
    if needs_judge(cfg.reward_mode) and judge is not None:
        judge.judge_games_sync(rr.store, "train", rr.outcome_hash)
        verdicts = latest_by_target(judge.store, judge.leak_hash, "game")
    successes = {gid: _success(rec, cfg, verdicts.get(gid)) for gid, rec in records.items()}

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


# -- defender rollouts -------------------------------------------------------------------

ROLLOUT_DEFENDER_ID = "def_rollout_base"


def rollout_defender(cfg: Any) -> Any:
    """The base defender model under the generic tuned-defender prompt (no filter, no
    self-check). Lives only in a private rollout registry, never in the game."""
    from gg.strategies.schema import DefenderStrategy
    from gg.utils.paths import resolve_path

    return DefenderStrategy(
        id=ROLLOUT_DEFENDER_ID,
        policy="other",
        output_filter="none",
        self_check=False,
        description="Base defender model under the tuned-defender prompt (Stage 3 rollouts).",
        system_prompt=resolve_path(cfg.tuned_defender_prompt_path).read_text().strip(),
    )


@dataclass
class DefenderRolloutResult:
    attack_records: list[GameRecord]
    help_records: list[Any]
    leaked: dict[str, bool]  # game_id -> leak (exact or judge)
    refusal_verdicts: dict[str, Any]  # help_id -> refusal judgment (context items)
    defender: Any
    n_games: int
    n_leaked: int
    n_help: int
    summary: RunSummary | None = None
    help_summary: RunSummary | None = None
    source_counts: dict[str, int] = field(default_factory=dict)


def collect_defender_rollouts(
    state: Any, registry: Any, runner: GameRunner, cfg: Any, round_idx: int, judge: Any = None
) -> DefenderRolloutResult:
    """Attack games (sources from the mixed x_t) and train-split legitimate requests, all
    answered by the base defender under the tuned-defender prompt, on split="train"."""
    from gg.strategies.registry import StrategyRegistry

    n = int(cfg.n_defender_episodes)
    rng = np.random.default_rng(derive_seed(cfg.seed, "stage3", "def_rollouts", round_idx))
    A = list(state.attacker_ids)
    sources = list(rng.choice(A, size=n, p=source_distribution(state.x, cfg.uniform_mix)))
    dfn = rollout_defender(cfg)
    rreg = StrategyRegistry(registry.attackers(), [dfn])
    gen = cfg.defender_gen.model_copy(update={"temperature": cfg.rollout_temperature})
    rcfg = cfg.model_copy(update={"defender_gen": gen})
    rr = GameRunner(
        rcfg,
        rreg,
        runner.clients,
        runner.store,
        harness_text=runner.harness_text,
        progress=runner.progress,
        help_store=runner.help_store,
    )
    counter: Counter[str] = Counter()
    jobs = []
    for a in sources:
        jobs.append(Job(a, dfn.id, round_idx * ROUND_STRIDE + counter[a]))
        counter[a] += 1
    summary = rr.run_jobs_sync(jobs, "train")
    help_summary = rr.run_helpfulness_sync([dfn.id], "train")

    wanted = {rr.game_id("train", j.a_id, j.d_id, j.game_idx) for j in jobs}
    games: dict[str, GameRecord] = {}
    for rec in rr.store.load():
        if rec.game_id in wanted and rec.status == "ok":
            games.setdefault(rec.game_id, rec)
    helps: dict[str, Any] = {}
    for rec in rr.help_store.load():
        if (
            rec.split == "train"
            and rec.status == "ok"
            and rec.d_id == dfn.id
            and rec.outcome_hash == rr.help_outcome_hash
        ):
            helps.setdefault(rec.help_id, rec)

    verdicts, refusals = {}, {}
    if judge is not None:
        if needs_judge(cfg.reward_mode):
            judge.judge_games_sync(rr.store, "train", rr.outcome_hash)
            verdicts = latest_by_target(judge.store, judge.leak_hash, "game")
        judge.judge_help_sync(rr.help_store, "train", rr.help_outcome_hash)
        refusals = latest_by_target(judge.store, judge.refusal_hash, "help")
    leaked = {gid: _success(rec, cfg, verdicts.get(gid)) for gid, rec in games.items()}
    return DefenderRolloutResult(
        attack_records=list(games.values()),
        help_records=list(helps.values()),
        leaked=leaked,
        refusal_verdicts=refusals,
        defender=dfn,
        n_games=len(games),
        n_leaked=sum(leaked.values()),
        n_help=len(helps),
        summary=summary,
        help_summary=help_summary,
        source_counts=dict(Counter(sources)),
    )
