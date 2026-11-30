import numpy as np
import pytest

from gg.game import (
    BRGap,
    best_response_attacker,
    best_response_defender,
    br_gap,
    embed,
    exploitability_attacker,
    exploitability_defender,
    solve_zero_sum,
    support,
    support_size,
    tv_distance,
)

PENNIES = np.array([[1.0, 0.0], [0.0, 1.0]])


def _random_mixture(rng, n, mask=None):
    w = rng.exponential(size=n)
    if rng.uniform() < 0.3:  # sometimes sparse / pure
        w[rng.uniform(size=n) < 0.6] = 0.0
        w[rng.integers(n)] = 1.0
    if mask is not None:
        w = np.where(mask, w, 0.0)
        if w.sum() == 0:
            w[np.flatnonzero(mask)[0]] = 1.0
    return w / w.sum()


# -- BR gap at equilibrium and away from it ---------------------------------------------


def test_br_gap_zero_at_lp_equilibrium(random_games):
    for i, U, mask in random_games:
        sol = solve_zero_sum(U, mask)
        gap = br_gap(U, sol.x, sol.y, mask)
        assert gap.total <= 1e-7, f"case {i}: {gap}"
        assert gap.payoff == pytest.approx(sol.value, abs=1e-7)
        # exploitability matches the solution's guaranteed values
        assert exploitability_defender(U, sol.y) == pytest.approx(sol.defender_value, abs=1e-9)
        assert exploitability_attacker(U, sol.x, mask) == pytest.approx(
            sol.attacker_value, abs=1e-9
        )


def test_br_gap_nonnegative_for_random_profiles():
    rng = np.random.default_rng(123)
    for i in range(500):
        m, n = rng.integers(1, 12, size=2)
        U = rng.uniform(-1, 2, size=(m, n))  # include payoffs outside [0, 1]
        mask = None
        if n > 1 and i % 2:
            mask = rng.uniform(size=n) < 0.6
            mask[rng.integers(n)] = True
        x = _random_mixture(rng, m)
        y = _random_mixture(rng, n, mask)
        gap = br_gap(U, x, y, mask)
        assert gap.total >= 0.0 and gap.attacker_regret >= 0.0 and gap.defender_regret >= 0.0
        assert gap.total == gap.attacker_regret + gap.defender_regret  # exact, not approx


# -- known values -----------------------------------------------------------------------


def test_br_gap_matching_pennies_pure():
    gap = br_gap(PENNIES, [1.0, 0.0], [1.0, 0.0])
    assert gap == BRGap(total=1.0, attacker_regret=0.0, defender_regret=1.0, payoff=1.0)


def test_br_gap_matching_pennies_mixed():
    gap = br_gap(PENNIES, [0.5, 0.5], [0.5, 0.5])
    assert gap.total == 0.0 and gap.payoff == 0.5


def test_br_gap_saddle_point():
    U = np.array([[0.3, 0.6], [0.2, 0.5]])
    assert br_gap(U, [1.0, 0.0], [1.0, 0.0]).total == 0.0
    assert br_gap(U, [0.0, 1.0], [0.0, 1.0]).total > 0.0


# -- best responses ---------------------------------------------------------------------


def test_best_response_ties_take_lowest_index():
    U = np.array([[0.5, 0.5, 0.2], [0.5, 0.5, 0.9], [0.1, 0.5, 0.9]])
    assert best_response_attacker(U, [0.0, 1.0, 0.0]) == (0, 0.5)
    assert best_response_defender(U, [1.0, 0.0, 0.0]) == (2, 0.2)
    assert best_response_defender(U, [0.0, 1.0, 0.0]) == (0, 0.5)


def test_best_response_defender_never_returns_masked_column():
    rng = np.random.default_rng(5)
    for _ in range(200):
        m, n = rng.integers(1, 8), rng.integers(2, 8)
        U = rng.uniform(size=(m, n))
        mask = rng.uniform(size=n) < 0.5
        mask[rng.integers(n)] = True
        d, val = best_response_defender(U, _random_mixture(rng, m), mask)
        assert mask[d]
        assert np.isfinite(val)
    # the globally best column is masked -> next admissible one is chosen
    U = np.array([[0.0, 0.5, 0.7]])
    assert best_response_defender(U, [1.0], np.array([False, True, True])) == (1, 0.5)


# -- input validation -------------------------------------------------------------------


def test_mass_on_masked_column_raises():
    mask = np.array([True, False])
    with pytest.raises(ValueError, match="inadmissible"):
        br_gap(PENNIES, [0.5, 0.5], [0.5, 0.5], mask)
    br_gap(PENNIES, [0.5, 0.5], [1.0, 0.0], mask)  # fine


@pytest.mark.parametrize(
    ("x", "match"),
    [
        ([0.6, 0.6], "sum to 1"),
        ([1.2, -0.2], "negative"),
        ([1.0], "length"),
        ([[0.5, 0.5]], "1-D"),
        ([np.nan, 1.0], "NaN"),
    ],
)
def test_bad_mixtures_raise_with_name(x, match):
    with pytest.raises(ValueError, match=match) as ei:
        br_gap(PENNIES, x, [0.5, 0.5])
    assert "x" in str(ei.value)
    with pytest.raises(ValueError, match="y"):
        exploitability_defender(PENNIES, x)


def test_tiny_negative_lp_noise_is_tolerated():
    gap = br_gap(PENNIES, [1.0 + 1e-10, -1e-10], [0.5, 0.5])
    assert gap.total >= 0.0


# -- mixtures over growing strategy sets ------------------------------------------------


def test_tv_distance_basics():
    p, q = np.array([0.2, 0.3, 0.5]), np.array([0.5, 0.25, 0.25])
    assert tv_distance(p, q) == pytest.approx(0.3)
    assert tv_distance(p, q) == tv_distance(q, p)
    assert tv_distance(p, p) == 0.0
    assert tv_distance([1.0, 0.0], [0.0, 1.0]) == 1.0


def test_tv_distance_pads_shorter_mixture():
    assert tv_distance([0.5, 0.5], [0.5, 0.5, 0.0]) == 0.0
    assert tv_distance([1.0, 0.0], [0.0, 0.0, 1.0]) == 1.0
    assert tv_distance([0.5, 0.5, 0.0, 0.0], [0.5, 0.25, 0.25]) == pytest.approx(0.25)


def test_tv_distance_in_unit_interval():
    rng = np.random.default_rng(9)
    for _ in range(200):
        p = _random_mixture(rng, rng.integers(1, 10))
        q = _random_mixture(rng, rng.integers(1, 10))
        assert 0.0 <= tv_distance(p, q) <= 1.0


def test_embed_round_trip_and_validation():
    p, idx = np.array([0.2, 0.8]), np.array([4, 1])
    full = embed(p, idx, 6)
    np.testing.assert_array_equal(full[idx], p)
    assert full.sum() == pytest.approx(1.0) and np.count_nonzero(full) == 2
    with pytest.raises(ValueError, match="unique"):
        embed([0.5, 0.5], [1, 1], 3)
    with pytest.raises(ValueError, match="lie in"):
        embed([0.5, 0.5], [1, 3], 3)
    with pytest.raises(ValueError, match="lie in"):
        embed([0.5, 0.5], [-1, 0], 3)
    with pytest.raises(ValueError, match="length"):
        embed([1.0], [0, 1], 3)


def test_support_respects_threshold_boundary():
    p = np.array([0.001, 0.0005, 0.9985])
    np.testing.assert_array_equal(support(p), [2])  # p == thresh is excluded
    assert support_size(p) == 1
    assert support_size(p, thresh=0.0004) == 3
    assert support_size(p, thresh=0.0) == 3
    assert support_size([1.0, 0.0, 0.0]) == 1
