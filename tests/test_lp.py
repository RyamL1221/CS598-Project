import time

import numpy as np
import pytest

from gg.game import (
    NoAdmissibleDefenseError,
    best_pure_attack,
    best_pure_defense,
    randomization_gain,
    solve_zero_sum,
)

EXACT = 1e-8


# -- known games ------------------------------------------------------------------------


def test_matching_pennies():
    U = np.array([[1.0, 0.0], [0.0, 1.0]])
    sol = solve_zero_sum(U)
    assert sol.value == pytest.approx(0.5, abs=EXACT)
    np.testing.assert_allclose(sol.x, [0.5, 0.5], atol=EXACT)
    np.testing.assert_allclose(sol.y, [0.5, 0.5], atol=EXACT)
    assert randomization_gain(U) == pytest.approx(0.5, abs=EXACT)
    assert best_pure_defense(U) == (0, 1.0)  # tie -> lowest index


def test_rock_paper_scissors():
    # row beats column -> 1, tie -> 0.5, loss -> 0
    U = np.array([[0.5, 0.0, 1.0], [1.0, 0.5, 0.0], [0.0, 1.0, 0.5]])
    sol = solve_zero_sum(U)
    assert sol.value == pytest.approx(0.5, abs=EXACT)
    np.testing.assert_allclose(sol.x, np.full(3, 1 / 3), atol=EXACT)
    np.testing.assert_allclose(sol.y, np.full(3, 1 / 3), atol=EXACT)
    assert randomization_gain(U) == pytest.approx(0.5, abs=EXACT)


def test_pure_saddle_point():
    U = np.array([[0.3, 0.6], [0.2, 0.5]])  # saddle at (0, 0)
    sol = solve_zero_sum(U)
    assert sol.value == pytest.approx(0.3, abs=EXACT)
    np.testing.assert_allclose(sol.x, [1.0, 0.0], atol=EXACT)
    np.testing.assert_allclose(sol.y, [1.0, 0.0], atol=EXACT)
    assert randomization_gain(U) == pytest.approx(0.0, abs=EXACT)
    assert best_pure_defense(U) == (0, 0.3)
    assert best_pure_attack(U) == (0, 0.3)


def test_dominated_attacker_row_gets_zero_weight():
    # row 2 is dominated by the 50/50 mix of rows 0 and 1 (0.5 > 0.4 against each column)
    U = np.array([[1.0, 0.0], [0.0, 1.0], [0.4, 0.4]])
    sol = solve_zero_sum(U)
    assert sol.value == pytest.approx(0.5, abs=EXACT)
    assert sol.x[2] == pytest.approx(0.0, abs=EXACT)


# -- admissibility ----------------------------------------------------------------------


def test_masking_best_column_raises_value():
    U = np.array([[0.1, 0.8, 0.2], [0.1, 0.2, 0.8]])
    full = solve_zero_sum(U)
    assert full.value == pytest.approx(0.1, abs=EXACT)
    mask = np.array([False, True, True])
    sol = solve_zero_sum(U, mask)
    assert sol.value == pytest.approx(0.5, abs=EXACT)
    assert sol.value - full.value == pytest.approx(0.4, abs=EXACT)
    assert sol.y[0] == 0.0  # exactly zero, not merely small
    np.testing.assert_allclose(sol.y, [0.0, 0.5, 0.5], atol=EXACT)
    assert best_pure_defense(U, mask) == (1, 0.8)  # index into the full matrix
    assert randomization_gain(U, mask) == pytest.approx(0.3, abs=EXACT)


def test_all_false_mask_raises():
    U = np.eye(3)
    mask = np.zeros(3, dtype=bool)
    for fn in (solve_zero_sum, best_pure_defense, best_pure_attack, randomization_gain):
        with pytest.raises(NoAdmissibleDefenseError):
            fn(U, mask)


def test_none_mask_equals_all_true():
    rng = np.random.default_rng(1)
    U = rng.uniform(size=(4, 5))
    a = solve_zero_sum(U)
    b = solve_zero_sum(U, np.ones(5, dtype=bool))
    assert a.value == b.value
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.y, b.y)


# -- property tests ---------------------------------------------------------------------


def _random_cases(n=200, seed=0):
    rng = np.random.default_rng(seed)
    fixed = [(1, 6), (6, 1), (1, 1), (3, 7), (25, 25)]
    for i in range(n):
        shape = fixed[i] if i < len(fixed) else tuple(rng.integers(1, 26, size=2))
        if i >= len(fixed) and i % 10 == 0:
            shape = fixed[i % len(fixed)]
        U = rng.uniform(size=shape)
        mask = None
        if i % 2 == 1 and shape[1] > 1:  # half the cases use a random non-empty mask
            mask = rng.uniform(size=shape[1]) < 0.7
            mask[rng.integers(shape[1])] = True
        yield i, U, mask


def test_random_matrices_properties():
    start = time.perf_counter()
    shapes = set()
    for i, U, mask in _random_cases():
        shapes.add(U.shape)
        sol = solve_zero_sum(U, mask)
        m = np.ones(U.shape[1], dtype=bool) if mask is None else mask
        v = sol.value
        ctx = f"case {i}, shape {U.shape}"

        assert abs(sol.defender_value - sol.attacker_value) <= 1e-7, ctx
        assert (sol.x @ U)[m].min() >= v - 1e-7, ctx
        assert (U @ sol.y).max() <= v + 1e-7, ctx
        assert np.all(sol.x >= 0) and np.all(sol.y >= 0), ctx
        assert sol.x.sum() == pytest.approx(1.0) and sol.y.sum() == pytest.approx(1.0), ctx
        assert np.all(sol.y[~m] == 0.0), ctx

        gain = randomization_gain(U, mask, solution=sol)
        assert gain >= 0.0, ctx
        _, pure_atk = best_pure_attack(U, mask)
        _, pure_def = best_pure_defense(U, mask)
        assert pure_atk <= v + 1e-7 and v <= pure_def + 1e-7, ctx
    elapsed = time.perf_counter() - start
    assert {(1, 6), (6, 1), (3, 7), (25, 25)} <= shapes
    assert elapsed < 10.0, f"200 property cases took {elapsed:.2f}s"


def test_25x25_solve_is_fast():
    U = np.random.default_rng(7).uniform(size=(25, 25))
    solve_zero_sum(U)  # warm-up (imports, HiGHS init)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        solve_zero_sum(U)
        times.append(time.perf_counter() - t0)
    best = min(times)
    print(f"25x25 solve: best of 5 = {best * 1e3:.2f} ms")
    assert best < 0.5


# -- independent cross-check ------------------------------------------------------------


def test_nashpy_cross_check():
    nash = pytest.importorskip("nashpy")
    rng = np.random.default_rng(42)
    for i in range(50):
        n = 3 if i % 2 == 0 else 4
        U = rng.uniform(size=(n, n))
        x, y = next(iter(nash.Game(U).vertex_enumeration()))
        v_nash = float(x @ U @ y)
        assert solve_zero_sum(U).value == pytest.approx(v_nash, abs=1e-6), f"case {i}"


# -- payoffs outside [0, 1] and bad input ------------------------------------------------


def test_cost_adjusted_payoffs_shift_value():
    rng = np.random.default_rng(3)
    for _ in range(20):
        U = rng.uniform(size=(5, 6))
        base = solve_zero_sum(U)
        shifted = solve_zero_sum(U - 0.3)
        assert shifted.value == pytest.approx(base.value - 0.3, abs=1e-9)
        assert randomization_gain(U - 0.3) == pytest.approx(randomization_gain(U), abs=1e-9)
    neg = solve_zero_sum(np.array([[-2.0, 3.0], [4.0, -1.0]]))
    assert neg.value == pytest.approx(1.0, abs=EXACT)  # (ad - bc) / (a + d - b - c) = 10/10


@pytest.mark.parametrize(
    "U",
    [
        np.array([0.1, 0.2, 0.3]),  # 1-D
        np.zeros((2, 2, 2)),  # 3-D
        np.zeros((0, 3)),  # no rows
        np.zeros((3, 0)),  # no columns
        np.array([[0.1, np.nan], [0.2, 0.3]]),
        np.array([[0.1, np.inf], [0.2, 0.3]]),
        np.array([["a", "b"]]),
    ],
)
def test_bad_matrix_rejected(U):
    with pytest.raises(ValueError):
        solve_zero_sum(U)


@pytest.mark.parametrize("mask", [[True, False], np.array([1, 0, 1]), np.ones((3, 1), bool)])
def test_bad_mask_rejected(mask):
    with pytest.raises(ValueError):
        solve_zero_sum(np.eye(3), mask)
