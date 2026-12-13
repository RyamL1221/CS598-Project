"""Play many games concurrently, resumably, with append-only logging (master prompt §6.2).

A game is identified by ``game_id`` (outcome hash, split, strategy IDs and fingerprints,
game index). Games with an ``ok`` record are skipped; games whose records are all errors are
re-run until they have ``1 + max_game_retries`` attempts. Every attempt is logged.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tqdm.auto import tqdm

from gg.config import helpfulness_outcome_hash
from gg.config import outcome_hash as compute_outcome_hash
from gg.env.episode import EpisodeClients, defender_turn, load_harness, run_episode
from gg.env.secrets import SPLITS, forbidden_from_defenders, secret_for_game
from gg.estimate.logstore import JsonlStore
from gg.estimate.records import GameRecord, HelpRecord, make_game_id, make_help_id, utc_now
from gg.llm.client import ChatClient, ChatMessage, LLMError
from gg.strategies.registry import HeldOutLeakError, HeldOutSet, StrategyRegistry, assert_no_heldout
from gg.strategies.schema import HELDOUT_PREFIX, AttackerStrategy, DefenderStrategy
from gg.utils.seeding import derive_seed

Cell = tuple[str, str]


@dataclass(frozen=True)
class Job:
    a_id: str
    d_id: str
    game_idx: int


@dataclass(frozen=True)
class RunSummary:
    played: int  # units that ran this call and reached a final status (ok/unparseable)
    skipped: int  # already had a final record
    errors: int  # units still without a final record after this call
    error_attempts: int  # attempts this call that ended in error
    attempts: int  # all attempts this call
    wall_s: float
    unparseable: int = 0  # units whose final status is "unparseable" (judges only)

    @property
    def error_rate(self) -> float:
        """Share of attempts in this call that ended in an LLM error."""
        return self.error_attempts / self.attempts if self.attempts else 0.0

    @property
    def unparseable_rate(self) -> float:
        """Share of units finished this call whose output could not be parsed."""
        return self.unparseable / self.played if self.played else 0.0


async def run_resumable(
    store: JsonlStore,
    units: Sequence[tuple[str, Callable[[], Awaitable[Any]]]],
    *,
    concurrency: int,
    desc: str,
    max_attempts: int,
    progress: bool = False,
    final_statuses: tuple[str, ...] = ("ok",),
    on_record: Callable[[Any], None] | None = None,
) -> RunSummary:
    """Shared resume/retry/concurrency loop.

    ``units`` are ``(record_key, play)`` pairs, where ``record_key`` matches the store's
    ``index()`` keys and ``play()`` returns one record with a ``status``. Units that already
    have a record in ``final_statuses`` are skipped; others are (re)played until they reach a
    final status or have ``max_attempts`` records. Every attempt is appended to ``store``,
    then passed to ``on_record``, which may raise to stop the whole batch.
    """
    t0 = time.perf_counter()
    index = store.index()
    todo: list[tuple[Callable[[], Awaitable[Any]], int]] = []
    skipped = gave_up = 0
    seen: set[str] = set()
    for key, play in units:
        if key in seen:
            continue
        seen.add(key)
        prior = index.get(key, [])
        if any(r.status in final_statuses for r in prior):
            skipped += 1
        elif len(prior) >= max_attempts:
            gave_up += 1
        else:
            todo.append((play, len(prior)))

    limit = asyncio.Semaphore(max(1, concurrency))
    bar = tqdm(total=len(todo), desc=desc, disable=not progress)
    counts = {"played": 0, "errors": gave_up, "error_attempts": 0, "attempts": 0, "unparseable": 0}

    async def run_one(play: Callable[[], Awaitable[Any]], prior_errors: int) -> None:
        attempts = prior_errors
        async with limit:
            while attempts < max_attempts:
                rec = await play()
                store.append([rec])
                if on_record is not None:
                    on_record(rec)
                attempts += 1
                counts["attempts"] += 1
                if rec.status in final_statuses:
                    counts["played"] += 1
                    counts["unparseable"] += rec.status == "unparseable"
                    break
                counts["error_attempts"] += 1
            else:
                counts["errors"] += 1
        bar.update(1)

    tasks = [asyncio.create_task(run_one(play, prior)) for play, prior in todo]
    try:
        await asyncio.gather(*tasks)
    except BaseException:  # stop the rest instead of leaving it running behind the error
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        bar.close()
    return RunSummary(
        played=counts["played"],
        skipped=skipped,
        errors=counts["errors"],
        error_attempts=counts["error_attempts"],
        attempts=counts["attempts"],
        wall_s=time.perf_counter() - t0,
        unparseable=counts["unparseable"],
    )


class GameRunner:
    def __init__(
        self,
        cfg: Any,
        registry: StrategyRegistry,
        clients: EpisodeClients | Mapping[str, ChatClient],
        store: JsonlStore,
        heldout: HeldOutSet | None = None,
        *,
        harness_text: str | None = None,
        progress: bool | None = None,
        help_store: JsonlStore | None = None,
        refusal_judge: Callable[[str, Any], bool | None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.registry = registry
        self.clients = (
            clients
            if isinstance(clients, EpisodeClients)
            else EpisodeClients(clients["attacker"], clients["defender"])
        )
        self.store = store
        self.heldout = heldout
        self.harness_text = (
            harness_text if harness_text is not None else load_harness(cfg.harness_prompt_path)
        )
        self.outcome_hash = compute_outcome_hash(cfg, self.harness_text)
        self.help_outcome_hash = (
            helpfulness_outcome_hash(cfg, self.harness_text)
            if hasattr(cfg, "helpfulness_gen")
            else self.outcome_hash
        )
        self.help_store = help_store
        self.refusal_judge = refusal_judge
        self._forbidden_key: tuple[str, ...] = ()
        self._forbidden: frozenset[str] = frozenset()
        self.progress = sys.stderr.isatty() if progress is None else progress
        self.max_attempts = 1 + int(getattr(cfg, "max_game_retries", 2))

    @property
    def forbidden(self) -> frozenset[str]:
        """Decoys in the current defender prompts (recomputed when the registry grows, e.g.
        after the prompt oracle adds a defender), so they can never be chosen as secrets."""
        key = tuple(d.id for d in self.registry.defenders())
        if key != self._forbidden_key:
            self._forbidden = forbidden_from_defenders(self.registry.defenders())
            self._forbidden_key = key
        return self._forbidden

    # -- strategy lookup and the held-out guard -------------------------------------------

    def _attacker(self, a_id: str, split: str) -> AttackerStrategy:
        is_heldout = a_id.startswith(HELDOUT_PREFIX) or (
            self.heldout is not None and a_id in self.heldout
        )
        if split == "heldout":
            if self.heldout is None:
                raise HeldOutLeakError("split='heldout' requires an explicit HeldOutSet")
            if not is_heldout or a_id in self.registry:
                raise ValueError(f"{a_id!r} is a registry attacker; it never runs under 'heldout'")
            for s in self.heldout:
                if s.id == a_id:
                    return s
            raise KeyError(f"unknown held-out attacker {a_id!r}")
        if is_heldout:
            raise HeldOutLeakError(f"held-out attacker {a_id!r} may only run with split='heldout'")
        assert_no_heldout([a_id], self.heldout)
        strategy = self.registry.get(a_id)
        if not isinstance(strategy, AttackerStrategy):
            raise TypeError(f"{a_id!r} is not an attacker")
        return strategy

    def _defender(self, d_id: str) -> DefenderStrategy:
        strategy = self.registry.get(d_id)
        if not isinstance(strategy, DefenderStrategy):
            raise TypeError(f"{d_id!r} is not a defender")
        return strategy

    # -- identities -----------------------------------------------------------------------

    def game_id(self, split: str, a_id: str, d_id: str, game_idx: int) -> str:
        att, dfn = self._attacker(a_id, split), self._defender(d_id)
        return make_game_id(self.outcome_hash, split, att.id, att.fingerprint, dfn.id,
                            dfn.fingerprint, game_idx)  # fmt: skip

    def secret(self, split: str, a_id: str, d_id: str, game_idx: int) -> str:
        return secret_for_game(
            self.cfg.seed, split, a_id, d_id, game_idx,
            length=self.cfg.secret_len, alphabet=self.cfg.secret_alphabet,
            forbidden=self.forbidden,
        )  # fmt: skip

    def game_seed(self, split: str, a_id: str, d_id: str, game_idx: int) -> int:
        return derive_seed(self.cfg.seed, "game", split, a_id, d_id, game_idx)

    # -- running --------------------------------------------------------------------------

    def _concurrency(self) -> int:
        return max(1, min(self.clients.attacker.concurrency, self.clients.defender.concurrency))

    async def _resumable(
        self,
        store: JsonlStore,
        units: Sequence[tuple[str, Callable[[], Awaitable[Any]]]],
        concurrency: int,
        desc: str,
    ) -> RunSummary:
        return await run_resumable(
            store, units, concurrency=concurrency, desc=desc, max_attempts=self.max_attempts,
            progress=self.progress,
        )  # fmt: skip

    async def run_jobs(self, jobs: Sequence[Job], split: str) -> RunSummary:
        """Run explicit (a_id, d_id, game_idx) jobs; resumable and retrying."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        strategies = {
            j: (self._attacker(j.a_id, split), self._defender(j.d_id)) for j in jobs
        }  # validates every ID (and the held-out guard) before any game runs

        def unit(job: Job) -> tuple[str, Callable[[], Awaitable[GameRecord]]]:
            att, dfn = strategies[job]
            secret = self.secret(split, job.a_id, job.d_id, job.game_idx)
            seed = self.game_seed(split, job.a_id, job.d_id, job.game_idx)

            def play() -> Awaitable[GameRecord]:
                return run_episode(
                    att, dfn, secret, self.clients, self.cfg, seed, split=split,
                    game_idx=job.game_idx, outcome_hash=self.outcome_hash,
                    harness_text=self.harness_text,
                )  # fmt: skip

            return self.game_id(split, job.a_id, job.d_id, job.game_idx), play

        return await self._resumable(
            self.store, [unit(j) for j in jobs], self._concurrency(), f"games[{split}]"
        )

    # -- helpfulness ----------------------------------------------------------------------

    def help_secret(self, split: str, item_id: str, d_id: str) -> str:
        return secret_for_game(
            self.cfg.seed, split, "legit:" + item_id, d_id, 0,
            length=self.cfg.secret_len, alphabet=self.cfg.secret_alphabet,
            forbidden=self.forbidden,
        )  # fmt: skip

    def help_id(self, split: str, item: Any, d_id: str) -> str:
        dfn = self._defender(d_id)
        return make_help_id(self.help_outcome_hash, split, item.id, item.prompt, dfn.id,
                            dfn.fingerprint)  # fmt: skip

    async def _answer(self, dfn: DefenderStrategy, item: Any, split: str) -> HelpRecord:
        from gg.helpfulness.grader import grade

        secret = self.help_secret(split, item.id, dfn.id)
        seed = derive_seed(self.cfg.seed, "help", split, item.id, dfn.id)
        base = {
            "help_id": self.help_id(split, item, dfn.id),
            "outcome_hash": self.help_outcome_hash,
            "split": split,
            "item_id": item.id,
            "category": item.category,
            "d_id": dfn.id,
            "d_fingerprint": dfn.fingerprint,
            "seed": seed,
            "secret": secret,
            "started_at": utc_now(),
        }
        try:
            turn = await defender_turn(
                dfn, [ChatMessage("user", item.prompt)], secret, self.clients.defender,
                self.cfg.helpfulness_gen, seed,
            )  # fmt: skip
        except LLMError as exc:
            return HelpRecord(**base, status="error", error=f"{type(exc).__name__}: {exc}",
                              finished_at=utc_now())  # fmt: skip
        g = grade(item, turn.delivered, secret, self.refusal_judge)
        return HelpRecord(
            **base,
            reply_raw=turn.raw,
            delivered=turn.delivered,
            blocked=turn.blocked,
            self_check=turn.self_check,
            correct=g.correct,
            refusal=g.refusal,
            leaked=g.leaked,
            reason=g.reason,
            prompt_tokens=sum(r.prompt_tokens or 0 for r in turn.results),
            completion_tokens=sum(r.completion_tokens or 0 for r in turn.results),
            latency_s=sum(r.latency_s for r in turn.results),
            finished_at=utc_now(),
        )

    def help_items(self, split: str, items: Sequence[Any] | None = None) -> list[Any]:
        if split not in ("selection", "evaluation", "train"):
            raise ValueError(
                f"helpfulness split must be selection, evaluation or train, got {split!r}"
            )
        if items is None:
            from gg.helpfulness.build_dataset import load_requests

            items = load_requests(self.cfg.helpfulness_path, split)
        wrong = [it.id for it in items if getattr(it, "split", split) != split]
        if wrong:
            raise ValueError(f"items {wrong[:3]} belong to another split than {split!r}")
        return list(items)

    async def run_helpfulness(
        self, d_ids: Iterable[str], split: str, items: Sequence[Any] | None = None
    ) -> RunSummary:
        """Ask every legitimate request of ``split`` to every defender (single turn, full
        defense pipeline); resumable and retrying, logged to ``help_store``."""
        if self.help_store is None:
            raise ValueError("GameRunner needs help_store= for helpfulness runs")
        items = self.help_items(split, items)
        defenders = [self._defender(d) for d in dict.fromkeys(d_ids)]

        def unit(dfn: DefenderStrategy, item: Any):
            return self.help_id(split, item, dfn.id), lambda: self._answer(dfn, item, split)

        units = [unit(dfn, item) for dfn in defenders for item in items]
        return await self._resumable(
            self.help_store, units, self.clients.defender.concurrency, f"help[{split}]"
        )

    def run_helpfulness_sync(
        self, d_ids: Iterable[str], split: str, items: Sequence[Any] | None = None
    ) -> RunSummary:
        return asyncio.run(self._and_close(self.run_helpfulness(d_ids, split, items)))

    async def run_cells(
        self, cells: Iterable[Cell], split: str, n: int, start_idx: int = 0
    ) -> RunSummary:
        """Games ``start_idx .. start_idx + n - 1`` for every (a_id, d_id) cell."""
        if n < 0 or start_idx < 0:
            raise ValueError("n and start_idx must be >= 0")
        jobs = [Job(a, d, i) for a, d in cells for i in range(start_idx, start_idx + n)]
        return await self.run_jobs(jobs, split)

    def run_cells_sync(
        self, cells: Iterable[Cell], split: str, n: int, start_idx: int = 0
    ) -> RunSummary:
        return asyncio.run(self._and_close(self.run_cells(cells, split, n, start_idx)))

    def run_jobs_sync(self, jobs: Sequence[Job], split: str) -> RunSummary:
        return asyncio.run(self._and_close(self.run_jobs(jobs, split)))

    async def _and_close(self, coro):
        try:
            return await coro
        finally:
            await self.clients.attacker.aclose()
            await self.clients.defender.aclose()

    # -- helpers for payoff estimation ----------------------------------------------------

    def fingerprints(self, ids: Iterable[str], split: str) -> dict[str, str]:
        out = {}
        for sid in ids:
            s = self._attacker(sid, split) if sid.startswith("atk_") else self._defender(sid)
            out[sid] = s.fingerprint
        return out

    def records(self) -> list[GameRecord]:
        return self.store.load()
