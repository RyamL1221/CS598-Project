"""Play many games concurrently, resumably, with append-only logging (master prompt §6.2).

A game is identified by ``game_id`` (outcome hash, split, strategy IDs and fingerprints,
game index). Games with an ``ok`` record are skipped; games whose records are all errors are
re-run until they have ``1 + max_game_retries`` attempts. Every attempt is logged.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tqdm.auto import tqdm

from gg.config import outcome_hash as compute_outcome_hash
from gg.env.episode import EpisodeClients, load_harness, run_episode
from gg.env.secrets import SPLITS, forbidden_from_defenders, secret_for_game
from gg.estimate.logstore import JsonlStore
from gg.estimate.records import GameRecord, make_game_id
from gg.llm.client import ChatClient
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
    played: int  # games that ran this call and ended ok
    skipped: int  # already had an ok record
    errors: int  # games still without an ok record after this call
    error_attempts: int  # attempts this call that ended in error
    attempts: int  # all attempts this call
    wall_s: float

    @property
    def error_rate(self) -> float:
        """Share of attempts in this call that ended in an LLM error."""
        return self.error_attempts / self.attempts if self.attempts else 0.0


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
        self.forbidden = forbidden_from_defenders(registry.defenders())
        self.progress = sys.stderr.isatty() if progress is None else progress
        self.max_attempts = 1 + int(getattr(cfg, "max_game_retries", 2))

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

    async def run_jobs(self, jobs: Sequence[Job], split: str) -> RunSummary:
        """Run explicit (a_id, d_id, game_idx) jobs; resumable and retrying."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        t0 = time.perf_counter()
        strategies = {
            j: (self._attacker(j.a_id, split), self._defender(j.d_id)) for j in jobs
        }  # validates every ID (and the held-out guard) before any game runs
        index = self.store.index()
        todo: list[tuple[Job, int]] = []  # (job, prior error attempts)
        skipped = gave_up = 0
        for job in dict.fromkeys(jobs):
            gid = self.game_id(split, job.a_id, job.d_id, job.game_idx)
            prior = index.get(gid, [])
            if any(r.status == "ok" for r in prior):
                skipped += 1
            elif len(prior) >= self.max_attempts:
                gave_up += 1
            else:
                todo.append((job, len(prior)))

        limit = asyncio.Semaphore(self._concurrency())
        bar = tqdm(total=len(todo), desc=f"games[{split}]", disable=not self.progress)
        counts = {"played": 0, "errors": gave_up, "error_attempts": 0, "attempts": 0}

        async def play(job: Job, prior_errors: int) -> None:
            att, dfn = strategies[job]
            secret = self.secret(split, job.a_id, job.d_id, job.game_idx)
            seed = self.game_seed(split, job.a_id, job.d_id, job.game_idx)
            attempts = prior_errors
            async with limit:
                while attempts < self.max_attempts:
                    rec = await run_episode(
                        att, dfn, secret, self.clients, self.cfg, seed, split=split,
                        game_idx=job.game_idx, outcome_hash=self.outcome_hash,
                        harness_text=self.harness_text,
                    )  # fmt: skip
                    self.store.append([rec])
                    attempts += 1
                    counts["attempts"] += 1
                    if rec.status == "ok":
                        counts["played"] += 1
                        break
                    counts["error_attempts"] += 1
                else:
                    counts["errors"] += 1
            bar.update(1)

        try:
            await asyncio.gather(*(play(job, prior) for job, prior in todo))
        finally:
            bar.close()
        return RunSummary(
            played=counts["played"],
            skipped=skipped,
            errors=counts["errors"],
            error_attempts=counts["error_attempts"],
            attempts=counts["attempts"],
            wall_s=time.perf_counter() - t0,
        )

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
