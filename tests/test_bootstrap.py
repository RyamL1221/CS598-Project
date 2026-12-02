import json
import os
import time

import numpy as np
import pytest

from gg.game import (
    CI_METHODS,
    admissibility_sensitivity,
    bootstrap_fixed_defense,
    bootstrap_game,
    col_payoff_ci,
    fixed_defense_ci,
    percentile_ci,
    pivotal_cells,
    row_payoff_ci,
    samples_needed,
    solve_zero_sum,
    wilson_halfwidth,
    wilson_interval,
)

PENNIES = np.array([[1.0, 0.0], [0.0, 1.0]])
SUMMARY_KEYS = {
    "value",
    "gain",
    "x",
    "y",
    "best_pure_index",
    "value_ci",
    "gain_ci",
    "value_se",
    "gain_se",
    "y_ci",
    "prob_gain_positive",
    "level",
    "B",
    "method",
}


def _counts(U, n, rng):
    trials = np.full(U.shape, n)
    return rng.binomial(trials, U), trials


# -- Wilson / percentile ----------------------------------------------------------------


def test_wilson_known_values():
    lo, hi = wilson_interval(15, 30)
    assert lo == pytest.approx(0.3315, abs=1e-4) and hi == pytest.approx(0.6685, abs=1e-4)
    lo, hi = wilson_interval(0, 30)
    assert lo == 0.0 and hi == pytest.approx(0.1135, abs=1e-4)
    assert wilson_interval(30, 30)[1] == 1.0
    assert wilson_halfwidth(15, 30) == pytest.approx((0.6685 - 0.3315) / 2, abs=1e-4)


def test_wilson_vectorized_matches_scalar():
    k = np.array([[0, 3, 15], [29, 30, 7]])
    n = np.array([[30, 30, 30], [30, 30, 10]])
    lo, hi = wilson_interval(k, n)
    hw = wilson_halfwidth(k, n)
    assert lo.shape == hi.shape == hw.shape == k.shape
    for idx in np.ndindex(k.shape):
        assert (lo[idx], hi[idx]) == pytest.approx(wilson_interval(int(k[idx]), int(n[idx])))
        assert hw[idx] == pytest.approx(wilson_halfwidth(int(k[idx]), int(n[idx])))
    with pytest.raises(ValueError):
        wilson_interval(5, 3)


def test_percentile_ci_axis0():
    s = np.arange(1001, dtype=float)
    assert percentile_ci(s, 0.9) == pytest.approx((50.0, 950.0))
    lo, hi = percentile_ci(np.column_stack([s, 2 * s]), 0.9)
    np.testing.assert_allclose(lo, [50, 100]) and np.testing.assert_allclose(hi, [950, 1900])


# -- bootstrap_game ---------------------------------------------------------------------


def test_determinism():
    rng = np.random.default_rng(0)
    k, n = _counts(rng.uniform(size=(4, 5)), 30, rng)
    a, b = bootstrap_game(k, n, B=50, seed=7), bootstrap_game(k, n, B=50, seed=7)
    c = bootstrap_game(k, n, B=50, seed=8)
    np.testing.assert_array_equal(a.value_b, b.value_b)
    np.testing.assert_array_equal(a.y_b, b.y_b)
    assert a.value_ci == b.value_ci and a.gain_ci == b.gain_ci
    assert not np.array_equal(a.value_b, c.value_b)


def test_consistency_with_huge_trials():
    rng = np.random.default_rng(1)
    U = rng.uniform(size=(5, 5))
    n = np.full(U.shape, 10**6)
    k = np.round(U * n).astype(int)
    res = bootstrap_game(k, n, B=200, seed=0)
    v_star = solve_zero_sum(U).value
    assert res.value_ci[0] <= v_star <= res.value_ci[1]
    assert res.value_ci[1] - res.value_ci[0] < 0.005


def test_invariants_on_random_small_games():
    rng = np.random.default_rng(2)
    for i in range(50):
        m, n_cols = rng.integers(1, 6), rng.integers(1, 6)
        k, n = _counts(rng.uniform(size=(m, n_cols)), 30, rng)
        mask = None
        if i % 2 and n_cols > 1:
            mask = rng.uniform(size=n_cols) < 0.6
            mask[rng.integers(n_cols)] = True
        res = bootstrap_game(k, n, mask, B=20, seed=i)
        ctx = f"case {i}"
        assert res.value_b.shape == res.gain_b.shape == (20,), ctx
        assert res.x_b.shape == (20, m) and res.y_b.shape == (20, n_cols), ctx
        assert (res.gain_b >= 0).all() and res.gain >= 0, ctx
        if mask is not None:
            assert np.all(res.y_b[:, ~mask] == 0.0) and np.all(res.y[~mask] == 0.0), ctx
        np.testing.assert_allclose(res.x_b.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(res.y_b.sum(axis=1), 1.0, atol=1e-12)
        assert res.value_ci[0] <= res.value_ci[1] and res.gain_ci[0] <= res.gain_ci[1], ctx
        assert res.y_ci.shape == (2, n_cols) and (res.y_ci[0] <= res.y_ci[1]).all(), ctx
        assert 0.0 <= res.prob_gain_positive() <= 1.0
        summary = res.summary()
        assert set(summary) == SUMMARY_KEYS, ctx
        json.dumps(summary)


def test_point_estimate_matches_direct_solve():
    rng = np.random.default_rng(3)
    k, n = _counts(rng.uniform(size=(5, 6)), 30, rng)
    res = bootstrap_game(k, n, B=20)
    sol = solve_zero_sum(k / n)
    assert res.value == pytest.approx(sol.value)
    np.testing.assert_allclose(res.y, sol.y)


def test_beta_method_spreads_degenerate_cells():
    k, n = np.zeros((1, 1), int), np.full((1, 1), 30)
    binom = bootstrap_game(k, n, B=200, method="binomial")
    beta = bootstrap_game(k, n, B=200, method="beta")
    assert binom.value_se == 0.0 and binom.value_ci == (0.0, 0.0)
    assert beta.value_se > 0 and beta.value_ci[1] > 0
    assert beta.summary()["method"] == "beta"
    with pytest.raises(ValueError, match="method"):
        bootstrap_game(k, n, B=10, method="normal")


@pytest.mark.slow
def test_25x25_bootstrap_is_fast():
    rng = np.random.default_rng(8)
    k, n = _counts(rng.uniform(size=(25, 25)), 30, rng)
    # CPU time of this process, not wall time: CI runs the slow tests in parallel on 2 cores
    t0 = time.process_time()
    bootstrap_game(k, n, B=1000)
    elapsed = time.process_time() - t0
    print(f"25x25 bootstrap, B=1000: {elapsed:.2f} s CPU")
    # ~2 s on a laptop; shared GitHub runners have measured 4-6 s of CPU for the same work
    assert elapsed < (10.0 if os.environ.get("CI") else 5.0)


# -- fixed defense / admissibility ------------------------------------------------------


def test_fixed_defense_collapses_with_huge_trials():
    rng = np.random.default_rng(4)
    U = rng.uniform(size=(6, 4))
    n = np.full(U.shape, 10**7)
    k = np.round(U * n).astype(int)
    y = np.array([0.1, 0.4, 0.0, 0.5])
    res = bootstrap_fixed_defense(k, n, y, B=200)
    target = (U @ y).max()
    assert res.value == pytest.approx(target, abs=1e-6)
    assert res.value_ci == pytest.approx((target, target), abs=1e-3)


def test_fixed_defense_point_on_noisy_data():
    rng = np.random.default_rng(5)
    k, n = _counts(rng.uniform(size=(5, 3)), 30, rng)
    y = np.array([0.2, 0.3, 0.5])
    res = bootstrap_fixed_defense(k, n, y, B=100, seed=1)
    att = (k / n) @ y
    assert res.value == pytest.approx(att.max()) and res.worst_attacker == int(np.argmax(att))
    assert res.value_ci[0] <= res.value_ci[1] and res.value_b.shape == (100,)
    json.dumps(res.summary())
    with pytest.raises(ValueError):
        bootstrap_fixed_defense(k, n, [0.5, 0.5])


# -- analytic row / column intervals ----------------------------------------------------


def test_row_payoff_ci_hand_computation():
    k = np.array([[3, 10], [0, 5]])
    n = np.array([[10, 20], [10, 10]])
    y = np.array([0.25, 0.75])
    point, lo, hi = row_payoff_ci(k, n, y)
    # row 0: r = .25*.3 + .75*.5 = .45; p~ = 3.5/11, 10.5/21
    var0 = 0.25**2 * (3.5 / 11) * (7.5 / 11) / 10 + 0.75**2 * 0.5 * 0.5 / 20
    # row 1: r = .25*0 + .75*.5 = .375; p~ = .5/11, 5.5/11
    var1 = 0.25**2 * (0.5 / 11) * (10.5 / 11) / 10 + 0.75**2 * 0.5 * 0.5 / 10
    z = 1.959963984540054
    np.testing.assert_allclose(point, [0.45, 0.375])
    np.testing.assert_allclose(lo, [0.45 - z * var0**0.5, 0.375 - z * var1**0.5])
    np.testing.assert_allclose(hi, [0.45 + z * var0**0.5, 0.375 + z * var1**0.5])
    # p̂ = 0 still gets non-zero width; bounds clipped to [0, 1]
    _, lo0, hi0 = row_payoff_ci(np.array([[0]]), np.array([[30]]), np.array([1.0]))
    assert lo0[0] == 0.0 and hi0[0] > 0


def test_simultaneous_contains_marginal():
    rng = np.random.default_rng(9)
    k, n = _counts(rng.uniform(size=(8, 5)), 30, rng)
    y = rng.dirichlet(np.ones(5))
    _, lo, hi = row_payoff_ci(k, n, y)
    _, slo, shi = row_payoff_ci(k, n, y, simultaneous=True)
    assert (slo <= lo).all() and (shi >= hi).all() and ((shi - slo) > (hi - lo)).any()


def test_col_payoff_ci_is_transposed_row_ci():
    rng = np.random.default_rng(10)
    k, n = _counts(rng.uniform(size=(4, 6)), 30, rng)
    x = rng.dirichlet(np.ones(4))
    for sim in (False, True):
        for a, b in zip(col_payoff_ci(k, n, x, simultaneous=sim),
                        row_payoff_ci(k.T, n.T, x, simultaneous=sim), strict=True):  # fmt: skip
            np.testing.assert_allclose(a, b)


def test_fixed_defense_ci_methods_collapse_with_huge_trials():
    rng = np.random.default_rng(11)
    U = rng.uniform(size=(6, 4))
    n = np.full(U.shape, 10**6)
    k = np.round(U * n).astype(int)
    y = np.array([0.1, 0.4, 0.0, 0.5])
    target = (U @ y).max()
    for cim in CI_METHODS:
        res = bootstrap_fixed_defense(k, n, y, B=200, ci_method=cim)
        assert res.ci_method == cim and res.summary()["ci_method"] == cim
        lo, hi = res.value_ci
        assert lo - 1e-6 <= target <= hi + 1e-6 and hi - lo < 0.01, cim


def test_basic_interval_reflects():
    k, n, y = np.array([[5], [2]]), np.array([[10], [10]]), np.array([1.0])  # v̂ = 0.5
    value_b = np.linspace(0.45, 0.85, 401)  # skewed upward, like a bootstrapped max
    q_lo, q_hi = percentile_ci(value_b)
    lo, hi = fixed_defense_ci(k, n, y, value_b, "basic")
    assert (lo, hi) == pytest.approx((1.0 - q_hi, 1.0 - q_lo))
    assert fixed_defense_ci(k, n, y, value_b, "percentile") == pytest.approx((q_lo, q_hi))
    lo_s, hi_s = fixed_defense_ci(k, n, y, value_b, "simultaneous")
    _, rlo, rhi = row_payoff_ci(k, n, y, simultaneous=True)
    assert (lo_s, hi_s) == pytest.approx((rlo.max(), rhi.max()))
    # reflection is clipped to [0, 1]
    lo_c, _ = fixed_defense_ci(k, n, y, np.array([0.5, 1.0, 1.0, 1.0]), "basic")
    assert lo_c == 0.0
    with pytest.raises(ValueError, match="ci_method"):
        fixed_defense_ci(k, n, y, value_b, "bca")


def test_admissibility_sensitivity():
    out = admissibility_sensitivity([29, 24, 3], [30, 30, 30], tau=0.8, B=2000)
    np.testing.assert_allclose(out["h_hat"], [29 / 30, 0.8, 0.1])
    np.testing.assert_array_equal(out["mask_hat"], [True, True, False])
    assert out["h_ci"].shape == (2, 3)
    assert out["flip_rate"][0] == pytest.approx(0.0, abs=0.01)
    assert 0.3 <= out["flip_rate"][1] <= 0.7
    assert out["flip_rate"][2] == 0.0
    beta = admissibility_sensitivity([24], [30], tau=0.8, method="beta")
    assert 0.3 <= beta["flip_rate"][0] <= 0.7
    with pytest.raises(ValueError, match="tau"):
        admissibility_sensitivity([1], [2], tau=1.5)


# -- pivotal cells ----------------------------------------------------------------------


def test_pivotal_matching_pennies_all_cells():
    half = np.array([0.5, 0.5])
    assert pivotal_cells(PENNIES, half, half).all()


def test_pivotal_pure_saddle():
    # saddle at (0, 0); row 1 and column 1 are dominated
    U = np.array([[0.5, 0.9], [0.1, 0.6]])
    x = y = np.array([1.0, 0.0])
    expected = np.array([[True, False], [False, False]])
    np.testing.assert_array_equal(pivotal_cells(U, x, y), expected)
    # an extra row within delta of the value becomes pivotal too
    U3 = np.vstack([U, [0.48, 0.2]])
    piv = pivotal_cells(U3, np.array([1.0, 0, 0]), y, delta=0.05)
    np.testing.assert_array_equal(piv, [[True, False], [False, False], [True, False]])


def test_pivotal_never_includes_masked_columns():
    rng = np.random.default_rng(6)
    for _ in range(50):
        m, n = rng.integers(1, 7), rng.integers(2, 7)
        U = rng.uniform(size=(m, n))
        mask = rng.uniform(size=n) < 0.5
        mask[rng.integers(n)] = True
        sol = solve_zero_sum(U, mask)
        piv = pivotal_cells(U, sol.x, sol.y, mask, delta=1.0)  # delta=1 admits everything
        assert not piv[:, ~mask].any()
        assert piv[:, mask].all()
    with pytest.raises(ValueError, match="inadmissible"):
        pivotal_cells(PENNIES, [0.5, 0.5], [0.5, 0.5], np.array([True, False]))


# -- samples needed ---------------------------------------------------------------------


def test_samples_needed():
    k = np.array([[15, 1, 0], [300, 0, 15]])
    n = np.array([[30, 20, 30], [600, 1, 30]])
    need = samples_needed(k, n, target_halfwidth=0.08, cap=200)
    assert need.shape == k.shape and need.dtype.kind == "i"
    assert need[1, 0] == 0  # 600 trials: already tight (and above cap)
    assert need[0, 2] == 0  # k=0, n=30: half-width 0.057 already meets 0.08
    assert need[0, 0] > need[0, 1] > 0  # p̂=0.5 needs more than p̂=0.05
    assert need[0, 0] == 117
    # the result actually reaches the target, and one fewer game would not
    hw = wilson_halfwidth(0.5 * (30 + need[0, 0]), 30 + need[0, 0])
    assert hw <= 0.08 < wilson_halfwidth(0.5 * (29 + need[0, 0]), 29 + need[0, 0])
    assert ((n + need) <= np.maximum(n, 200)).all()

    prev = None
    for target in [0.01, 0.02, 0.04, 0.08, 0.16, 0.5]:
        cur = samples_needed(k, n, target_halfwidth=target, cap=200)
        assert ((n + cur) <= np.maximum(n, 200)).all()
        if prev is not None:
            assert (cur <= prev).all()
        prev = cur
    assert samples_needed(k, n, 0.01, cap=50)[0, 0] == 20  # tops out at the cap


# -- validation -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("leaks", "trials", "match"),
    [
        ([[5, 1]], [[3, 2]], r"bad cell \[0, 0\]"),
        ([[1, -1]], [[3, 2]], r"bad cell \[0, 1\]"),
        ([[0, 1]], [[0, 2]], r"bad cell \[0, 0\].*trials must be >= 1"),
        ([[0, 1]], [[1, 2, 3]], "shape"),
        ([[0.5, 1.0]], [[3, 2]], r"leaks\[0, 0\].*not an integer"),
        ([1, 2], [3, 3], "2-D"),
    ],
)
def test_count_validation(leaks, trials, match):
    with pytest.raises(ValueError, match=match):
        bootstrap_game(np.array(leaks), np.array(trials), B=10)
    with pytest.raises(ValueError):
        samples_needed(np.array(leaks), np.array(trials))


def test_float_integral_counts_accepted():
    res = bootstrap_game(np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]]), B=10)
    assert res.B == 10


# -- coverage smoke test ----------------------------------------------------------------


@pytest.mark.slow
def test_bootstrap_coverage_smoke():
    base = np.array([0.2, 0.4, 0.6, 0.8])
    U = np.array([np.roll(base, i) for i in range(4)])  # circulant: uniform equilibrium
    v_star = solve_zero_sum(U).value
    assert v_star == pytest.approx(0.5)
    rng = np.random.default_rng(12345)
    covered = 0
    reps = 100
    for rep in range(reps):
        k, n = _counts(U, 30, rng)
        res = bootstrap_game(k, n, B=300, seed=rep)
        covered += res.value_ci[0] <= v_star <= res.value_ci[1]
    coverage = covered / reps
    print(f"bootstrap value_ci coverage (4x4 circulant, n=30, B=300): {coverage:.2f}")
    assert coverage >= 0.80
