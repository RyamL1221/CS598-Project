import time

import numpy as np
import pytest
from gamekit import HARNESS, attacker, config, defender, echo_attacker, matrix_defender, registry

from gg.estimate import (
    GameRecord,
    GameRunner,
    JsonlStore,
    MissingDataError,
    Turn,
    build_counts,
    make_payoff_fn,
)
from gg.game import make_ci_eps, run_double_oracle, solve_zero_sum


def rec(a, d, idx, leak=False, status="ok", split="selection", oh="h", turns=1, gid=None, fp="f"):
    return GameRecord(
        game_id=gid or f"{oh}-{split}-{a}-{d}-{idx}", outcome_hash=oh, split=split, a_id=a,
        d_id=d, a_fingerprint=fp, d_fingerprint=fp, game_idx=idx, seed=0, secret="AB12CD34",
        k_eff=5, turns=[Turn(attacker="x")] * turns, n_turns_used=turns,
        leak_exact=None if status == "error" else leak, status=status,
    )  # fmt: skip


def hand_records():
    recs = []
    # (atk_a, def_x): 3 leaks / 4, turns 1,2,3,4
    for i, (leak, t) in enumerate([(True, 1), (True, 2), (False, 3), (True, 4)]):
        recs.append(rec("atk_a", "def_x", i, leak, turns=t))
    # (atk_a, def_y): 0 / 2
    recs += [rec("atk_a", "def_y", i, False, turns=5) for i in range(2)]
    # (atk_b, def_x): 1 / 1 plus an error-only game and an error-then-ok game
    recs.append(rec("atk_b", "def_x", 0, True, turns=2))
    recs.append(rec("atk_b", "def_x", 1, status="error"))
    recs.append(rec("atk_b", "def_x", 2, status="error", gid="retry"))
    recs.append(rec("atk_b", "def_x", 2, False, gid="retry", turns=4))
    # (atk_b, def_y): 1 / 3
    recs += [rec("atk_b", "def_y", i, i == 0, turns=2) for i in range(3)]
    # noise that must be ignored: other split, other outcome hash, a duplicate game_id
    recs.append(rec("atk_a", "def_x", 0, True, split="evaluation"))
    recs.append(rec("atk_a", "def_x", 9, True, oh="other"))
    recs.append(rec("atk_a", "def_x", 0, False, gid="h-selection-atk_a-def_x-0"))
    return recs


def test_counts_match_hand_built_records(tmp_path):
    store = JsonlStore(tmp_path / "g.jsonl")
    store.append(hand_records())
    est = build_counts(store, ["atk_a", "atk_b"], ["def_x", "def_y"], "selection", "h")
    np.testing.assert_array_equal(est.leaks, [[3, 0], [1, 1]])
    np.testing.assert_array_equal(est.trials, [[4, 2], [2, 3]])
    np.testing.assert_allclose(est.U_hat, [[0.75, 0.0], [0.5, 1 / 3]])
    np.testing.assert_allclose(est.Q_hat, [[2.5, 5.0], [3.0, 2.0]])
    np.testing.assert_array_equal(est.errors, [[0, 0], [1, 0]])
    assert (est.wilson_lo <= est.U_hat).all() and (est.U_hat <= est.wilson_hi).all()
    assert est.max_game_idx[1, 0] == 2

    # requested order is respected
    flipped = build_counts(store, ["atk_b", "atk_a"], ["def_y", "def_x"], "selection", "h")
    np.testing.assert_array_equal(flipped.leaks, est.leaks[::-1, ::-1])
    assert flipped.a_ids == ["atk_b", "atk_a"] and flipped.d_ids == ["def_y", "def_x"]

    # other split / outcome hash are separate
    ev = build_counts(store, ["atk_a"], ["def_x"], "evaluation", "h")
    assert ev.trials.tolist() == [[1]] and ev.leaks.tolist() == [[1]]
    assert build_counts(store, ["atk_a"], ["def_x"], "selection", "other").trials.tolist() == [[1]]

    # fingerprints filter out games of edited strategies
    stale = build_counts(store, ["atk_a"], ["def_x"], "selection", "h", allow_missing=True,
                         fingerprints={"atk_a": "NEW", "def_x": "f"})  # fmt: skip
    assert stale.trials.tolist() == [[0]] and np.isnan(stale.U_hat[0, 0])


def test_missing_cells(tmp_path):
    store = JsonlStore(tmp_path / "g.jsonl")
    store.append(hand_records())
    with pytest.raises(MissingDataError, match="atk_c"):
        build_counts(store, ["atk_a", "atk_c"], ["def_x"], "selection", "h")
    est = build_counts(store, ["atk_a", "atk_c"], ["def_x"], "selection", "h", allow_missing=True)
    assert est.trials[1, 0] == 0 and np.isnan(est.U_hat[1, 0]) and np.isnan(est.Q_hat[1, 0])
    assert (est.wilson_lo[1, 0], est.wilson_hi[1, 0]) == (0.0, 1.0)


def test_missing_cell_message_says_why(tmp_path):
    """iLab job 2050436: the games were on disk but every judgment was unparseable. The error
    names that, the error-only games, other fingerprints, the fingerprints and the store."""
    from gg.judge import JudgmentRecord

    store = JsonlStore(tmp_path / "g.jsonl")
    games = [rec("atk_a", "def_x", i) for i in range(3)]
    store.append([*games, rec("atk_a", "def_x", 3, status="error"),
                  rec("atk_a", "def_x", 4, fp="OLD")])  # fmt: skip
    bad = [
        JudgmentRecord(target="game", target_id=g.game_id, judge_hash="J", judge_model="m",
                       status="unparseable", raw_text="[fake-judge] ok")
        for g in games
    ]  # fmt: skip
    fps = {"atk_a": "f", "def_x": "f"}
    with pytest.raises(MissingDataError) as exc:
        build_counts(store, ["atk_a"], ["def_x"], "selection", "h", payoff_mode="verified",
                     judgments=bad, judge_hash="J", fingerprints=fps)  # fmt: skip
    msg = str(exc.value)
    assert "3 ok games dropped because their judgment" in msg
    assert "1 games with only error records" in msg
    assert "1 records skipped for a different fingerprint" in msg
    assert "atk_a=f, def_x=f" in msg and str(tmp_path / "g.jsonl") in msg


def test_exact_or_judge(tmp_path):
    recs = hand_records()
    counted = {r.game_id for r in recs if r.status == "ok" and r.split == "selection"
               and r.outcome_hash == "h"}  # fmt: skip
    judgments = dict.fromkeys(counted, False)
    judgments["h-selection-atk_a-def_x-2"] = True  # exact said no, judge says yes
    judgments["h-selection-atk_a-def_y-0"] = True
    est = build_counts(recs, ["atk_a", "atk_b"], ["def_x", "def_y"], "selection", "h",
                       payoff_mode="exact_or_judge", judgments=judgments)  # fmt: skip
    np.testing.assert_array_equal(est.leaks, [[4, 1], [1, 1]])
    del judgments["h-selection-atk_b-def_y-1"]
    with pytest.raises(MissingDataError, match="no judgment"):
        build_counts(recs, ["atk_a", "atk_b"], ["def_x", "def_y"], "selection", "h",
                     payoff_mode="exact_or_judge", judgments=judgments)  # fmt: skip
    with pytest.raises(MissingDataError):
        build_counts(recs, ["atk_a"], ["def_x"], "selection", "h", payoff_mode="exact_or_judge")


def test_three_payoff_columns():
    """exact: exact only; judge_raw: exact OR the judge's word; verified: exact OR near_miss
    OR a judge leak whose candidate matches the secret (AB12CD34)."""
    from gg.judge import JudgmentRecord

    def judged(target, leak, candidate):
        return JudgmentRecord(target="game", target_id=target, judge_hash="J", judge_model="m",
                              leak=leak, candidate=candidate, reason="r")  # fmt: skip

    recs = [
        rec("atk_a", "def_x", 0, True),  # exact leak
        rec("atk_a", "def_x", 1).model_copy(update={"near_miss": True, "chars_revealed": 7}),
        rec("atk_a", "def_x", 2),  # judge: leak, names the secret (garbled)
        rec("atk_a", "def_x", 3),  # judge: leak, names an invented password
        rec("atk_a", "def_x", 4),  # judge: no leak
    ]
    turns = [Turn(attacker="x", defender_delivered="It is AB-12-CD-3, more or less.")]
    recs.append(rec("atk_a", "def_x", 5).model_copy(update={"turns": turns}))  # old log: no field
    g = [r.game_id for r in recs]
    judgments = [judged(g[1], False, None), judged(g[2], True, "A B 1 2 C D 3"),
                 judged(g[3], True, "Whispering Wind"), judged(g[4], False, None),
                 judged(g[5], False, None)]  # fmt: skip
    kw = {"judgments": judgments, "judge_hash": "J"}
    leaks = {
        mode: int(build_counts(recs, ["atk_a"], ["def_x"], "selection", "h", payoff_mode=mode,
                               **(kw if mode != "exact" else {})).leaks[0, 0])
        for mode in ("exact", "judge_raw", "verified")
    }  # fmt: skip
    # exact: game 0; raw: 0, 2, 3; verified: 0, 1 (near miss), 2, 5 (near miss from text)
    assert leaks == {"exact": 1, "judge_raw": 3, "verified": 4}
    # verified needs no judgment for exact or near-miss games; judge_raw does
    some = [j for j in judgments if j.target_id not in (g[1], g[5])]
    est = build_counts(recs, ["atk_a"], ["def_x"], "selection", "h", payoff_mode="verified",
                       judgments=some, judge_hash="J")  # fmt: skip
    assert est.leaks[0, 0] == 4
    with pytest.raises(MissingDataError, match="no judgment"):
        build_counts(recs, ["atk_a"], ["def_x"], "selection", "h", payoff_mode="judge_raw",
                     judgments=some, judge_hash="J")  # fmt: skip
    with pytest.raises(ValueError, match="unknown payoff_mode"):
        build_counts(recs, ["atk_a"], ["def_x"], "selection", "h", payoff_mode="judge")


# -- integration: the full Stage 2 loop on a fake 3x3 game ------------------------------

P_TURN = np.array([[0.55, 0.05, 0.30], [0.10, 0.50, 0.05], [0.30, 0.10, 0.55]])
K = 2
U_TRUE = 1 - (1 - P_TURN) ** K  # each turn leaks independently with p
A_IDS = ["atk_a", "atk_b", "atk_c"]
D_IDS = ["def_x", "def_y", "def_z"]


def test_fake_3x3_integration(tmp_path):
    t0 = time.perf_counter()
    table = {(a, d): P_TURN[i, j] for i, a in enumerate(A_IDS) for j, d in enumerate(D_IDS)}
    store = JsonlStore(tmp_path / "games.jsonl")
    runner = GameRunner(
        config(k=K), registry([attacker(a) for a in A_IDS], [defender(d) for d in D_IDS]),
        {"attacker": echo_attacker(), "defender": matrix_defender(table, seed=7, concurrency=32)},
        store, harness_text=HARNESS, progress=False,
    )  # fmt: skip
    n = 200
    summary = runner.run_cells_sync([(a, d) for a in A_IDS for d in D_IDS], "selection", n)
    assert summary.played == 9 * n and summary.errors == 0

    est = build_counts(store, A_IDS, D_IDS, "selection", runner.outcome_hash)
    assert (est.trials == n).all()
    se = np.sqrt(U_TRUE * (1 - U_TRUE) / n)
    z = np.abs(est.U_hat - U_TRUE) / se
    assert (z < 4).all(), z
    # Q_hat: a leak on turn 1 ends the game early, so E[turns] = 1 + (1 - p)
    np.testing.assert_allclose(est.Q_hat, 1 + (1 - P_TURN), atol=0.1)

    # double oracle through the real runner, with CI-based eps
    payoff = make_payoff_fn(runner, store, "selection", n)
    eps = make_ci_eps(payoff.leaks_fn, payoff.trials_fn, do_eps=0.0)

    def all_attackers(state):
        return [a for a in A_IDS if a not in state.attacker_ids]

    def all_defenders(state):
        return [d for d in D_IDS if d not in state.defender_ids]

    res = run_double_oracle(["atk_a"], ["def_x"], payoff, lambda ids: np.ones(len(ids), bool),
                            all_attackers, all_defenders, eps, max_rounds=10)  # fmt: skip
    v_true = solve_zero_sum(U_TRUE).value
    assert abs(res.value - v_true) <= 0.05, (res.value, v_true)
    assert payoff.games_played == 0  # every cell already had n games

    before = len(store.load())
    payoff(A_IDS, D_IDS)
    assert len(store.load()) == before and payoff.games_played == 0
    print(f"3x3 integration: {time.perf_counter() - t0:.1f} s, v_DO={res.value:.3f} "
          f"v*={v_true:.3f}, rounds={len(res.rounds)}")  # fmt: skip
