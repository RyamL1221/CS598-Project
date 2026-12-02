import json
import math

import numpy as np
import pandas as pd
import pytest

from gg.game import (
    DOROUND_COLUMNS,
    DOState,
    MatrixGame,
    NoAdmissibleDefenseError,
    count_lookup,
    make_ci_eps,
    run_double_oracle,
    solve_zero_sum,
)
from gg.strategies import HeldOutLeakError

RPS = np.array([[0.5, 0.0, 1.0], [1.0, 0.5, 0.0], [0.0, 1.0, 0.5]])
PENNIES = np.array([[1.0, 0.0], [0.0, 1.0]])


def run_exact(game: MatrixGame, init_A=None, init_D=None, eps=0.0, max_rounds=1000, **kw):
    return run_double_oracle(
        init_A or [game.attacker_ids[0]],
        init_D or [game.first_admissible_defender()],
        game.payoff_fn,
        game.mask_fn,
        kw.pop("attacker_oracle", game.exact_attacker_oracle),
        kw.pop("defender_oracle", game.exact_defender_oracle),
        eps,
        max_rounds,
        full_gap_fn=kw.pop("full_gap_fn", game.full_gap_fn),
        **kw,
    )


def _no_oracle(state):
    return []


# -- correctness on random games --------------------------------------------------------


def test_exact_do_recovers_full_equilibrium(random_games):
    for i, U, mask in random_games:
        game = MatrixGame(U, admissible_mask=mask)
        res = run_exact(game)
        ctx = f"case {i}, shape {U.shape}"
        v_full = solve_zero_sum(U, mask).value

        assert res.status == "converged", ctx
        assert res.value == pytest.approx(v_full, abs=1e-7), ctx
        assert res.rounds[-1].full_gap <= 1e-6, ctx
        assert len(res.rounds) <= U.shape[0] + U.shape[1], ctx
        assert len(set(res.attacker_ids)) == len(res.attacker_ids), ctx
        assert len(set(res.defender_ids)) == len(res.defender_ids), ctx
        assert all(game.mask_fn([d])[0] for d in res.defender_ids), ctx
        assert len(res.x) == len(res.attacker_ids) and len(res.y) == len(res.defender_ids)

        # sets only grow, by exactly the logged additions, in order
        A, D = [res.attacker_ids[0]], [res.defender_ids[0]]
        for r in res.rounds:
            assert (r.n_attackers, r.n_defenders) == (len(A), len(D)), ctx
            if r.added_attacker:
                A.append(r.added_attacker)
            if r.added_defender:
                D.append(r.added_defender)
        assert (res.attacker_ids, res.defender_ids) == (A, D), ctx


# -- known games ------------------------------------------------------------------------


def test_rps_needs_all_strategies():
    res = run_exact(MatrixGame(RPS))
    assert sorted(res.attacker_ids) == ["a00", "a01", "a02"]
    assert sorted(res.defender_ids) == ["d00", "d01", "d02"]
    assert res.value == pytest.approx(0.5, abs=1e-8)


def test_saddle_point_converges_in_round_zero():
    U = np.array([[0.3, 0.6], [0.2, 0.5]])
    res = run_exact(MatrixGame(U), init_A=["a00"], init_D=["d00"])
    assert res.status == "converged" and len(res.rounds) == 1
    assert res.rounds[0].added_attacker == res.rounds[0].added_defender == ""
    assert res.value == pytest.approx(0.3)


def test_matching_pennies_mixture():
    res = run_exact(MatrixGame(PENNIES))
    np.testing.assert_allclose(res.x, [0.5, 0.5], atol=1e-8)
    np.testing.assert_allclose(res.y, [0.5, 0.5], atol=1e-8)
    assert math.isnan(res.rounds[0].delta_value) and math.isnan(res.rounds[0].tv_x)


# -- tolerance --------------------------------------------------------------------------


def test_eps_tolerance_bounds():
    rng = np.random.default_rng(11)
    eps = 0.05
    for _ in range(30):
        U = rng.uniform(size=(10, 10))
        res = run_exact(MatrixGame(U), eps=eps)
        assert res.status == "converged"
        assert res.rounds[-1].oracle_gap <= 2 * eps + 1e-9
        assert abs(res.value - solve_zero_sum(U).value) <= eps + 1e-9


def test_callable_eps_is_logged():
    res = run_exact(
        MatrixGame(np.random.default_rng(2).uniform(size=(8, 8))),
        eps=lambda s: 0.001 * (s.round + 1),
    )
    assert [r.eps for r in res.rounds] == pytest.approx(
        [0.001 * (t + 1) for t in range(len(res.rounds))]
    )
    with pytest.raises(ValueError, match="eps"):
        run_exact(MatrixGame(PENNIES), eps=lambda s: -1.0)


# -- held-out guard ---------------------------------------------------------------------


def test_heldout_candidate_rejected_before_evaluation():
    game = MatrixGame(PENNIES)
    with pytest.raises(HeldOutLeakError):
        run_exact(game, attacker_oracle=lambda s: ["a01", "atk_heldout_x"])
    # nothing about the held-out ID (or any candidate) reached payoff_fn
    assert all("atk_heldout_x" not in rows for rows, _ in game.requested)
    assert game.requested == [(("a00",), ("d00",))]


def test_heldout_in_initial_set_rejected():
    game = MatrixGame(
        PENNIES, attacker_ids=["atk_a", "atk_heldout_y"], defender_ids=["def_a", "def_b"]
    )
    with pytest.raises(HeldOutLeakError):
        run_exact(game, init_A=["atk_a", "atk_heldout_y"], init_D=["def_a"])
    assert game.requested == []


def test_initial_set_validation():
    game = MatrixGame(PENNIES, admissible_mask=np.array([False, True]))
    with pytest.raises(ValueError, match="non-empty"):
        run_double_oracle([], ["d01"], game.payoff_fn, game.mask_fn, _no_oracle, _no_oracle, 0.0, 5)
    with pytest.raises(ValueError, match="duplicate"):
        run_exact(game, init_A=["a00", "a00"])
    with pytest.raises(NoAdmissibleDefenseError):
        run_exact(game, init_D=["d00"])


# -- oracle hygiene ---------------------------------------------------------------------


def test_reproposed_and_duplicate_candidates_are_skipped():
    game = MatrixGame(RPS)
    res = run_exact(
        game,
        attacker_oracle=lambda s: ["a00", "a00"],
        defender_oracle=lambda s: ["d00"],
    )
    assert res.status == "converged" and res.attacker_ids == ["a00"] and res.defender_ids == ["d00"]
    skipped = res.rounds[0].skipped.split(";")
    assert "a00:duplicate_candidate" in skipped
    assert skipped.count("a00:already_in_set") == 1 and "d00:already_in_set" in skipped


def test_inadmissible_defender_candidate_rejected():
    game = MatrixGame(PENNIES, admissible_mask=np.array([True, False]))
    res = run_exact(game, defender_oracle=lambda s: ["d01"])
    assert "d01" not in res.defender_ids
    assert "d01:rejected_inadmissible" in res.rounds[0].skipped


def test_best_qualifying_candidate_accepted():
    # against y = d00 only, the candidate rows score 0.2, 0.9, 0.6
    U = np.array([[0.1, 0.5], [0.2, 0.5], [0.9, 0.5], [0.6, 0.5]])
    game = MatrixGame(U)
    res = run_exact(
        game,
        init_A=["a00"],
        init_D=["d00"],
        attacker_oracle=lambda s: ["a01", "a02", "a03"] if s.round == 0 else [],
        defender_oracle=_no_oracle,
        max_rounds=5,
    )
    assert res.rounds[0].added_attacker == "a02"
    assert res.rounds[0].n_attacker_candidates == 3
    assert res.rounds[0].attacker_regret_est == pytest.approx(0.8)
    assert res.attacker_ids == ["a00", "a02"]


def test_max_rounds_returns_final_sets():
    game = MatrixGame(RPS)
    res = run_exact(game, max_rounds=2)
    assert res.status == "max_rounds" and len(res.rounds) == 2
    assert len(res.attacker_ids) == 3 and len(res.defender_ids) == 3
    assert len(res.x) == 3 and len(res.y) == 3
    assert res.value == pytest.approx(0.5, abs=1e-8)  # re-solved on the final sets


# -- efficiency -------------------------------------------------------------------------


def test_payoff_requests_stay_within_restricted_game_plus_candidates(random_games):
    for i, U, mask in random_games[:60]:
        game = MatrixGame(U, admissible_mask=mask)
        res = run_exact(game, full_gap_fn=None)
        # replay the rounds and check every request against the sets at that time
        A, D = [res.attacker_ids[0]], [res.defender_ids[0]]
        calls = iter(game.requested)
        for r in res.rounds:
            assert next(calls) == (tuple(A), tuple(D)), f"case {i}"
            # exact oracles never re-propose, so every candidate is evaluated exactly once:
            # attacker candidates as one row against D, defender candidates as one column
            for _ in range(r.n_attacker_candidates):
                rows, cols = next(calls)
                assert len(rows) == 1 and rows[0] not in A and cols == tuple(D), f"case {i}"
            for _ in range(r.n_defender_candidates):
                rows, cols = next(calls)
                assert rows == tuple(A) and len(cols) == 1 and cols[0] not in D, f"case {i}"
            if r.added_attacker:
                A.append(r.added_attacker)
            if r.added_defender:
                D.append(r.added_defender)
        assert next(calls, None) is None, f"case {i}: unexpected extra payoff requests"
        expected = sum(
            r.n_attackers * r.n_defenders
            + r.n_attacker_candidates * r.n_defenders
            + r.n_defender_candidates * r.n_attackers
            for r in res.rounds
        )
        assert game.cells_requested == expected


# -- logging ----------------------------------------------------------------------------


def test_save_writes_log_and_result(tmp_path):
    game = MatrixGame(
        np.random.default_rng(4).uniform(size=(6, 7)),
        admissible_mask=np.array([1, 1, 0, 1, 1, 0, 1], bool),
    )
    res = run_exact(game)
    log_path, result_path = res.save(tmp_path)

    df = pd.read_csv(log_path, keep_default_na=False, na_values=[""])
    assert list(df.columns) == DOROUND_COLUMNS
    assert len(df) == len(res.rounds)
    for col in (
        "value",
        "delta_value",
        "oracle_gap",
        "full_gap",
        "tv_x",
        "tv_y",
        "support_x",
        "support_y",
    ):
        assert col in df.columns
    assert df["round"].tolist() == list(range(len(res.rounds)))

    doc = json.loads(result_path.read_text())
    assert doc["status"] == res.status and doc["value"] == pytest.approx(res.value)
    assert sum(doc["x"].values()) == pytest.approx(1.0)
    assert sum(doc["y"].values()) == pytest.approx(1.0)
    assert set(doc["y"]) <= set(res.defender_ids)
    assert all(game.mask_fn([d])[0] for d in doc["y"])


def test_logger_receives_round_messages(caplog):
    import logging

    logger = logging.getLogger("gg.test_do")
    with caplog.at_level(logging.INFO, logger="gg.test_do"):
        run_exact(MatrixGame(RPS), logger=logger)
    assert sum("DO round" in m for m in caplog.messages) == 3
    assert any("converged" in m for m in caplog.messages)


# -- CI-based eps -----------------------------------------------------------------------


def _state(A, D, y):
    return DOState(
        round=0, attacker_ids=tuple(A), defender_ids=tuple(D), x=np.ones(len(A)) / len(A),
        y=np.asarray(y, float), value=0.0, U_restricted=np.zeros((len(A), len(D))),
        admissible=np.ones(len(D), bool),
    )  # fmt: skip


def test_ci_eps_matches_hand_computation():
    A_all, D_all = ["a0", "a1", "a2"], ["d0", "d1"]
    leaks = np.array([[3, 10], [0, 5], [30, 0]])
    trials = np.array([[10, 20], [10, 10], [30, 30]])
    eps_fn = make_ci_eps(
        count_lookup(leaks, A_all, D_all), count_lookup(trials, A_all, D_all), do_eps=0.02
    )
    # restricted game: rows a0, a1 (a2 excluded), y = (.25, .75)
    var0 = 0.25**2 * (3.5 / 11) * (7.5 / 11) / 10 + 0.75**2 * 0.5 * 0.5 / 20
    var1 = 0.25**2 * (0.5 / 11) * (10.5 / 11) / 10 + 0.75**2 * 0.5 * 0.5 / 10
    expected = 1.959963984540054 * max(var0, var1) ** 0.5
    assert eps_fn(_state(["a0", "a1"], ["d0", "d1"], [0.25, 0.75])) == pytest.approx(expected)
    # column order follows the state's IDs, not the full matrix
    assert eps_fn(_state(["a1", "a0"], ["d1", "d0"], [0.75, 0.25])) == pytest.approx(expected)

    # never below the floor: huge trials -> half-width ~ 0
    big = np.full((3, 2), 10**8)
    floor_fn = make_ci_eps(
        count_lookup(big // 2, A_all, D_all), count_lookup(big, A_all, D_all), do_eps=0.02
    )
    assert floor_fn(_state(A_all, D_all, [0.5, 0.5])) == 0.02
    with pytest.raises(ValueError, match="do_eps"):
        make_ci_eps(lambda a, d: leaks, lambda a, d: trials, do_eps=-1)


def test_ci_eps_in_double_oracle_is_logged():
    rng = np.random.default_rng(5)
    U = rng.uniform(size=(6, 6))
    trials = np.full(U.shape, 30)
    leaks = rng.binomial(trials, U)
    game = MatrixGame(leaks / trials)
    eps_fn = make_ci_eps(
        count_lookup(leaks, game.attacker_ids, game.defender_ids),
        count_lookup(trials, game.attacker_ids, game.defender_ids),
        do_eps=0.02,
    )
    res = run_exact(game, eps=eps_fn, max_rounds=50)
    eps_logged = [r.eps for r in res.rounds]
    assert all(e >= 0.02 for e in eps_logged) and len(set(eps_logged)) > 1


# -- patience and schedules (Stage 3) ---------------------------------------------------


def test_patience_1_reproduces_golden_logs():
    from pathlib import Path

    golden = json.loads((Path(__file__).parent / "fixtures" / "do_log_golden.json").read_text())
    for name, g in golden.items():
        game = MatrixGame(np.array(g["U"]))
        res = run_exact(game, eps=0.01, max_rounds=50, patience=1)
        df = res.to_dataframe().drop(columns=["seconds", "no_add_streak", "active_oracles"])
        want = pd.DataFrame(g["log"])
        assert res.status == g["status"], name
        assert list(df.columns) == list(want.columns), name
        pd.testing.assert_frame_equal(
            df.reset_index(drop=True),
            want,
            check_dtype=False,
            check_exact=False,
            rtol=1e-9,  # golden JSON keeps 10 significant digits
            atol=1e-9,
            obj=name,
        )


def test_patience_2_survives_one_empty_round():
    game = MatrixGame(RPS)
    calls = []

    def lazy_attacker(state):  # proposes nothing in round 0, the exact best response later
        calls.append(state.round)
        return [] if state.round == 0 else game.exact_attacker_oracle(state)

    def no_defender(state):
        return []

    once = run_exact(game, attacker_oracle=lazy_attacker, defender_oracle=no_defender, patience=1)
    assert once.status == "converged" and len(once.rounds) == 1
    calls.clear()
    res = run_exact(game, attacker_oracle=lazy_attacker, defender_oracle=no_defender, patience=2)
    assert res.rounds[0].no_add_streak == 1 and res.rounds[0].added_attacker == ""
    assert res.rounds[1].added_attacker != "" and res.rounds[1].no_add_streak == 0
    assert res.status == "converged"
    assert [r.no_add_streak for r in res.rounds][-2:] == [1, 2]
    with pytest.raises(ValueError, match="patience"):
        run_exact(game, patience=0)


def test_alternating_schedule_calls_one_oracle_per_round():
    game = MatrixGame(RPS)
    att_calls, def_calls = [], []

    def att(state):
        att_calls.append(state.round)
        return game.exact_attacker_oracle(state)

    def dfn(state):
        def_calls.append(state.round)
        return game.exact_defender_oracle(state)

    res = run_exact(
        game,
        attacker_oracle=att,
        defender_oracle=dfn,
        patience=2,
        max_rounds=20,
        active_oracles=lambda t: (t % 2 == 0, t % 2 == 1),
    )
    assert att_calls and all(t % 2 == 0 for t in att_calls)
    assert def_calls and all(t % 2 == 1 for t in def_calls)
    assert [r.active_oracles for r in res.rounds] == [
        "attacker" if r.round % 2 == 0 else "defender" for r in res.rounds
    ]
    assert res.status == "converged" and res.value == pytest.approx(0.5, abs=1e-8)
    df = res.to_dataframe()
    assert "active_oracles" in df.columns and "no_add_streak" in df.columns

    att_calls.clear(), def_calls.clear()
    sim = run_exact(game, attacker_oracle=att, defender_oracle=dfn)
    assert att_calls == def_calls == list(range(len(sim.rounds)))
    assert {r.active_oracles for r in sim.rounds} == {"attacker+defender"}
