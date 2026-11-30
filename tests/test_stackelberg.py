import time

import numpy as np
import pytest

from gg.game import (
    COMMITMENT_COLUMNS,
    NoAdmissibleDefenseError,
    commitment_analysis,
    cost_adjusted_payoffs,
    solve_stackelberg,
    solve_zero_sum,
)

# Conitzer & Sandholm (2006) example, rows = attacker (follower), columns = defender (leader)
CS_U_DEF = np.array([[1.0, 0.0], [3.0, 2.0]])
CS_U_ATT = np.array([[1.0, 0.0], [0.0, 1.0]])


# -- zero-sum: commitment == minimax -----------------------------------------------------


def test_zero_sum_commitment_equals_minimax(random_games):
    for i, U, mask in random_games:
        sse = solve_stackelberg(U, -U, mask)
        zs = solve_zero_sum(U, mask)
        ctx = f"case {i}, shape {U.shape}"
        assert sse.leader_value == pytest.approx(-zs.value, abs=1e-7), ctx
        assert (U @ sse.y).max() <= zs.value + 1e-7, ctx  # achieves the minimax guarantee
        m = np.ones(U.shape[1], bool) if mask is None else mask
        assert np.all(sse.y[~m] == 0.0), ctx


# -- classic example --------------------------------------------------------------------


def test_classic_commitment_example():
    sse = solve_stackelberg(CS_U_ATT, CS_U_DEF)
    np.testing.assert_allclose(sse.y, [0.5, 0.5], atol=1e-9)
    assert sse.follower_response == 1
    assert sse.leader_value == pytest.approx(2.5, abs=1e-9)
    assert sse.follower_value == pytest.approx(0.5, abs=1e-9)
    assert sse.margin == pytest.approx(0.0, abs=1e-9)
    assert sse.n_feasible == 2


def test_classic_example_with_margin():
    sse = solve_stackelberg(CS_U_ATT, CS_U_DEF, margin=0.1)
    assert sse.follower_response == 1
    assert sse.leader_value < 2.5
    assert sse.leader_value == pytest.approx(2.45, abs=1e-9)  # p <= 0.45
    assert sse.margin == pytest.approx(0.1, abs=1e-9)


def test_infeasible_margin_raises():
    with pytest.raises(ValueError, match="no attacker response can be induced"):
        solve_stackelberg(CS_U_ATT, CS_U_DEF, margin=1.5)


def test_mask_restricts_leader():
    # Only column 1 admissible -> leader must play it; attacker best response is row 1.
    sse = solve_stackelberg(CS_U_ATT, CS_U_DEF, np.array([False, True]))
    np.testing.assert_array_equal(sse.y, [0.0, 1.0])
    assert sse.follower_response == 1 and sse.leader_value == pytest.approx(2.0)
    with pytest.raises(NoAdmissibleDefenseError):
        solve_stackelberg(CS_U_ATT, CS_U_DEF, np.array([False, False]))


def test_single_attacker_row():
    sse = solve_stackelberg(np.array([[0.2, 0.7]]), np.array([[0.0, 1.0]]))
    assert sse.follower_response == 0 and sse.margin == float("inf")
    np.testing.assert_allclose(sse.y, [0.0, 1.0], atol=1e-9)


# -- general-sum properties -------------------------------------------------------------


def _random_general_sum(rng, n_games=200):
    for i in range(n_games):
        m, n = rng.integers(1, 10), rng.integers(1, 10)
        U_att, U_def = rng.uniform(size=(m, n)), rng.uniform(size=(m, n))
        mask = None
        if n > 1 and i % 2:
            mask = rng.uniform(size=n) < 0.6
            mask[rng.integers(n)] = True
        yield i, U_att, U_def, mask


def test_follower_optimality_and_mask():
    for i, U_att, U_def, mask in _random_general_sum(np.random.default_rng(0)):
        sse = solve_stackelberg(U_att, U_def, mask)
        payoffs = U_att @ sse.y
        assert payoffs[sse.follower_response] >= payoffs.max() - 1e-9, f"case {i}"
        m = np.ones(U_att.shape[1], bool) if mask is None else mask
        assert np.all(sse.y[~m] == 0.0) and sse.y.sum() == pytest.approx(1.0)
        assert 1 <= sse.n_feasible <= U_att.shape[0]
        assert sse.leader_value == pytest.approx(float(U_def[sse.follower_response] @ sse.y))


def test_sse_beats_grid_search_on_two_column_games():
    """Independent check: no commitment on a fine grid does better for the leader."""
    rng = np.random.default_rng(1)
    grid = np.linspace(0.0, 1.0, 2001)
    for _ in range(40):
        m = rng.integers(2, 5)
        U_att, U_def = rng.uniform(size=(m, 2)), rng.uniform(size=(m, 2))
        sse = solve_stackelberg(U_att, U_def)
        best_grid = -np.inf
        for p in grid:
            y = np.array([p, 1 - p])
            att = U_att @ y
            br = np.flatnonzero(att >= att.max() - 1e-12)  # ties go to the leader
            best_grid = max(best_grid, float((U_def[br] @ y).max()))
        assert sse.leader_value >= best_grid - 1e-9
        assert sse.leader_value <= best_grid + 1e-3  # grid is within one step of optimum


# -- query-cost model -------------------------------------------------------------------


def test_cost_adjusted_payoffs():
    U = np.array([[0.5, 0.2], [0.9, 0.1]])
    Q = np.array([[2.0, 5.0], [1.0, 3.0]])
    U_att, U_def = cost_adjusted_payoffs(U, Q, 0.1)
    np.testing.assert_allclose(U_att, U - 0.1 * Q)
    np.testing.assert_array_equal(U_def, -U)


def test_commitment_analysis_properties():
    rng = np.random.default_rng(3)
    k = 5
    c_values = [0.0, 0.01, 0.05, 0.2, 1.0]
    for i in range(60):
        m, n = rng.integers(2, 9), rng.integers(2, 9)
        U = rng.uniform(size=(m, n))
        Q = rng.uniform(1, k, size=(m, n))
        mask = None
        if i % 2:
            mask = rng.uniform(size=n) < 0.7
            mask[rng.integers(n)] = True
        df = commitment_analysis(U, Q, c_values, mask)
        assert list(df.columns) == COMMITMENT_COLUMNS and len(df) == len(c_values)
        assert df["c"].tolist() == c_values
        zero = df.iloc[0]
        assert zero["stackelberg_leak"] == pytest.approx(zero["minimax_leak"], abs=1e-7), i
        assert (df["stackelberg_leak"] <= df["minimax_leak"] + 1e-7).all(), i
        assert (df["commitment_gain"] >= -1e-7).all(), i
        assert (df["stackelberg_support"] >= 1).all()


@pytest.mark.parametrize(
    ("Q", "c", "match"),
    [
        (np.ones((2, 3)), 0.1, "shape"),
        (np.array([[1.0, -1.0], [1.0, 1.0]]), 0.1, "non-negative"),
        (np.array([[1.0, np.nan], [1.0, 1.0]]), 0.1, "NaN"),
        (np.ones((2, 2)), -0.01, "c must be"),
        (np.ones((2, 2)), float("nan"), "c must be"),
    ],
)
def test_cost_model_validation(Q, c, match):
    with pytest.raises(ValueError, match=match):
        cost_adjusted_payoffs(np.eye(2), Q, c)


def test_solver_input_validation():
    with pytest.raises(ValueError, match="shape"):
        solve_stackelberg(np.eye(2), np.eye(3))
    with pytest.raises(ValueError, match="margin"):
        solve_stackelberg(np.eye(2), np.eye(2), margin=-0.1)
    with pytest.raises(ValueError):
        solve_stackelberg(np.array([[np.nan, 0.0]]), np.zeros((1, 2)))


# -- speed ------------------------------------------------------------------------------


def test_25x25_solve_is_fast():
    rng = np.random.default_rng(8)
    U_att, U_def = rng.uniform(size=(25, 25)), rng.uniform(size=(25, 25))
    solve_stackelberg(U_att, U_def)  # warm-up
    t0 = time.perf_counter()
    solve_stackelberg(U_att, U_def)
    elapsed = time.perf_counter() - t0
    print(f"25x25 Stackelberg (25 LPs): {elapsed * 1e3:.1f} ms")
    assert elapsed < 0.5
