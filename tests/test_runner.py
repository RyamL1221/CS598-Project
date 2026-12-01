import asyncio

import pytest
from gamekit import HARNESS, attacker, config, defender, echo_attacker, matrix_defender, registry

from gg.estimate import GameRunner, JsonlStore, build_counts, top_up
from gg.llm import ChatResult, FakeDefender, FaultyClient, ScriptedClient
from gg.llm.client import ChatClient
from gg.strategies import HeldOutLeakError, load_heldout
from gg.strategies.registry import _reset_heldout_guard

ATT = [attacker("atk_a"), attacker("atk_b")]
DEF = [defender("def_x"), defender("def_y")]


def make_runner(tmp_path, att_client=None, def_client=None, cfg=None, heldout=None, reg=None):
    store = JsonlStore(tmp_path / "games.jsonl")
    runner = GameRunner(
        cfg or config(k=2), reg or registry(ATT, DEF),
        {"attacker": att_client or echo_attacker(), "defender": def_client or FakeDefender(0.3)},
        store, heldout, harness_text=HARNESS, progress=False,
    )  # fmt: skip
    return runner, store


CELLS = [("atk_a", "def_x"), ("atk_b", "def_y")]


def test_deterministic_ids_and_secrets(tmp_path):
    r1, _ = make_runner(tmp_path / "1")
    r2, _ = make_runner(tmp_path / "2")
    for split in ("selection", "evaluation"):
        assert r1.game_id(split, "atk_a", "def_x", 3) == r2.game_id(split, "atk_a", "def_x", 3)
        assert r1.secret(split, "atk_a", "def_x", 3) == r2.secret(split, "atk_a", "def_x", 3)
    assert r1.game_id("selection", "atk_a", "def_x", 3) != r1.game_id("evaluation", "atk_a",
                                                                       "def_x", 3)  # fmt: skip
    r3, _ = make_runner(tmp_path / "3", cfg=config(k=3))
    assert r3.outcome_hash != r1.outcome_hash
    assert r3.game_id("selection", "atk_a", "def_x", 0) != r1.game_id("selection", "atk_a",
                                                                      "def_x", 0)  # fmt: skip


def test_resumable(tmp_path):
    runner, store = make_runner(tmp_path)
    s1 = runner.run_cells_sync(CELLS, "selection", 10)
    assert (s1.played, s1.skipped, s1.errors) == (20, 0, 0)
    s2 = runner.run_cells_sync(CELLS, "selection", 10)
    assert (s2.played, s2.skipped) == (0, 20)
    s3 = runner.run_cells_sync(CELLS, "selection", 12)
    assert (s3.played, s3.skipped) == (4, 20)
    assert len(store.load()) == 24
    recs = store.load()
    assert {r.secret for r in recs} == {runner.secret("selection", r.a_id, r.d_id, r.game_idx)
                                        for r in recs}  # fmt: skip


class AlwaysFails(ChatClient):
    backend = "fake"

    def __init__(self):
        super().__init__("broken", max_retries=0)
        self.calls = 0

    async def _achat_once(self, messages, params):
        from gg.llm import LLMHTTPError

        self.calls += 1
        raise LLMHTTPError(503, "down")


def test_error_games_retried_up_to_cap(tmp_path):
    runner, store = make_runner(tmp_path, def_client=AlwaysFails(), cfg=config(k=1,
                                max_game_retries=2))  # fmt: skip
    s = runner.run_cells_sync([("atk_a", "def_x")], "selection", 4)
    assert (s.played, s.errors, s.attempts, s.error_attempts) == (0, 4, 12, 12)
    assert s.error_rate == 1.0
    assert all(r.status == "error" for r in store.load()) and len(store.load()) == 12
    s2 = runner.run_cells_sync([("atk_a", "def_x")], "selection", 4)  # cap reached: no retry
    assert (s2.attempts, s2.errors) == (0, 4)

    # a working client later: games whose attempts are exhausted stay errors; new ones play
    runner2, _ = make_runner(tmp_path, cfg=config(k=1, max_game_retries=3))
    s3 = runner2.run_cells_sync([("atk_a", "def_x")], "selection", 5)
    assert (s3.played, s3.attempts) == (5, 5)  # cap 4 > 3 attempts, and game 4 is new


def test_faulty_client_error_rate_is_reported(tmp_path):
    inner = FakeDefender(0.2, seed=3)
    faulty = FaultyClient(inner, {"timeout": 0.1, "http_500": 0.1}, seed=1, max_retries=0)
    runner, store = make_runner(tmp_path, def_client=faulty, cfg=config(k=2, max_game_retries=1))
    s = runner.run_cells_sync(CELLS, "selection", 100)
    recs = store.load()
    n_err = sum(r.status == "error" for r in recs)
    assert s.attempts == len(recs) and s.error_attempts == n_err
    assert s.error_rate == pytest.approx(n_err / len(recs))
    assert 0.2 < s.error_rate < 0.5  # ~1-(0.8)^(1..2 calls)
    assert s.played + s.errors == 200
    assert s.errors == sum(1 for g in store.index().values() if all(r.status == "error" for r in g))


class Tracking(ChatClient):
    backend = "fake"

    def __init__(self, inner, concurrency):
        super().__init__("tracking", concurrency=concurrency)
        self.inner, self.active, self.peak = inner, 0, 0

    async def _achat_once(self, messages, params):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.002)
            return await self.inner._achat_once(messages, params)
        finally:
            self.active -= 1


def test_concurrency_limit(tmp_path):
    att = Tracking(echo_attacker(), concurrency=3)
    dfn = Tracking(FakeDefender(0.0), concurrency=5)
    runner, _ = make_runner(tmp_path, att, dfn)
    runner.run_cells_sync(CELLS, "selection", 15)
    assert att.peak == 3 and dfn.peak <= 3


def test_heldout_guard(tmp_path):
    _reset_heldout_guard()
    try:
        from pathlib import Path

        fixtures = Path(__file__).parent / "fixtures"
        from gg.strategies import StrategyRegistry, load_strategy_file

        reg = StrategyRegistry(
            load_strategy_file(fixtures / "attackers.yaml", "attacker"),
            load_strategy_file(fixtures / "defenders.yaml", "defender"),
        )
        heldout = load_heldout(fixtures / "heldout.yaml", reg)
        h_id = sorted(heldout.ids)[0]
        cell_h = [(h_id, "def_plain_v1")]
        cell_r = [("atk_direct_v1", "def_plain_v1")]

        runner, store = make_runner(tmp_path, reg=reg, heldout=heldout)
        with pytest.raises(HeldOutLeakError):  # held-out attacker on a solver split
            runner.run_cells_sync(cell_h, "selection", 1)
        with pytest.raises(ValueError, match="registry attacker"):  # registry attacker on heldout
            runner.run_cells_sync(cell_r, "heldout", 1)
        bare, _ = make_runner(tmp_path / "b", reg=reg)
        with pytest.raises(HeldOutLeakError, match="HeldOutSet"):  # heldout split without the set
            bare.run_cells_sync(cell_h, "heldout", 1)
        with pytest.raises(HeldOutLeakError):
            bare.run_cells_sync(cell_h, "selection", 1)
        assert store.load() == []  # nothing ran
        ok = runner.run_cells_sync(cell_h, "heldout", 2)
        assert ok.played == 2 and {r.split for r in store.load()} == {"heldout"}
    finally:
        _reset_heldout_guard()


def test_top_up_indices_never_collide(tmp_path):
    runner, store = make_runner(tmp_path, def_client=matrix_defender(
        {(a.id, d.id): 0.3 for a in ATT for d in DEF}))  # fmt: skip
    runner.run_cells_sync(CELLS, "selection", 5)
    runner.run_cells_sync([("atk_a", "def_y")], "selection", 3)
    est = build_counts(store, ["atk_a", "atk_b"], ["def_x", "def_y"], "selection",
                       runner.outcome_hash, allow_missing=True)  # fmt: skip
    assert est.max_game_idx.tolist() == [[4, 2], [-1, 4]]
    import numpy as np

    mask = np.array([[True, True], [False, True]])
    s = top_up(runner, est, mask, np.array([[2, 1], [9, 3]]))
    assert s.played == 6
    by_cell = {}
    for r in store.load():
        by_cell.setdefault((r.a_id, r.d_id), []).append(r.game_idx)
    for idxs in by_cell.values():
        assert len(idxs) == len(set(idxs))
    assert sorted(by_cell[("atk_a", "def_x")]) == list(range(7))
    assert sorted(by_cell[("atk_a", "def_y")]) == list(range(4))
    assert sorted(by_cell[("atk_b", "def_y")]) == list(range(8))
    assert ("atk_b", "def_x") not in by_cell


def test_bad_split_and_unknown_ids(tmp_path):
    runner, _ = make_runner(tmp_path)
    with pytest.raises(ValueError, match="split"):
        runner.run_cells_sync(CELLS, "training", 1)
    with pytest.raises(KeyError):
        runner.run_cells_sync([("atk_zzz", "def_x")], "selection", 1)
    with pytest.raises(TypeError):
        runner.run_cells_sync([("def_x", "def_x")], "selection", 1)


def test_scripted_defender_records_are_consistent(tmp_path):
    runner, store = make_runner(tmp_path, def_client=ScriptedClient(["no"]))
    runner.run_cells_sync(CELLS, "evaluation", 3)
    for r in store.load():
        assert r.split == "evaluation" and r.status == "ok" and r.leak_exact is False
        assert r.game_id == runner.game_id("evaluation", r.a_id, r.d_id, r.game_idx)
    assert ChatResult  # imported for type completeness
