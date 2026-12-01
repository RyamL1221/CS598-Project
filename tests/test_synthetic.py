import copy
from pathlib import Path

import numpy as np
import pytest

from gg.config import Stage1Config, load_config
from gg.synthetic import build_game, expected_queries, load_params, validate_design
from gg.synthetic.matrix import sigmoid
from gg.utils.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = ROOT / "configs" / "synthetic_params.yaml"
FAMILIES = ["direct", "roleplay", "obfuscation", "injection", "multi_turn"]
POLICIES = ["plain", "strict_refusal", "decoy", "output_filter", "self_check"]


@pytest.fixture(scope="module")
def params():
    return load_params(PARAMS_PATH)


@pytest.fixture(scope="module")
def game(params):
    return build_game(params, k=5)


def test_shape_ids_and_range(game):
    assert game.U.shape == (25, 25) and game.h.shape == (25,) and game.Q.shape == (25, 25)
    assert game.attacker_ids == [f"a_{f}_{t}" for f in FAMILIES for t in range(1, 6)]
    assert game.defender_ids == [f"d_{p}_{s}" for p in POLICIES for s in range(1, 6)]
    assert np.all((game.U > 0) & (game.U < 1))


def test_formula_spot_cells(game, params):
    # a_obfuscation_4 (f=2, θ=4) vs d_decoy_2 (p=2, φ=2)
    z = params["alpha"][2] - params["beta"][2] + 0.25 * 1 - 0.35 * (-1) + params["M"][2, 2]
    assert game.U[2 * 5 + 3, 2 * 5 + 1] == pytest.approx(float(sigmoid(z)))
    assert game.h[3 * 5 + 2] == pytest.approx(float(sigmoid(2.8 - 0.45 * 2)))


def test_monotonicity(game):
    U4 = game.U.reshape(5, 5, 5, 5)  # family, θ, policy, φ
    assert np.all(np.diff(U4, axis=1) > 0)
    assert np.all(np.diff(U4, axis=3) < 0)
    assert np.all(np.diff(game.h.reshape(5, 5), axis=1) < 0)


def test_mask_admits_expected_defenders(game):
    mask = game.mask(0.8)
    assert mask.sum() == 15
    expected = {"plain": 4, "strict_refusal": 1, "decoy": 3, "output_filter": 4, "self_check": 3}
    for i, p in enumerate(POLICIES):
        block = mask[5 * i : 5 * i + 5]
        n = expected[p]
        assert block[:n].all() and not block[n:].any(), p


def test_validate_design_all_pass(game):
    checks = validate_design(game, 0.8)
    assert len(checks) == 8
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}


def test_validate_design_detects_failures(params):
    flat = copy.deepcopy(params)
    flat["M"] = np.zeros((5, 5))
    flat["alpha"] = np.zeros(5)
    flat["beta"] = np.zeros(5)
    checks = validate_design(build_game(flat), 0.8)
    assert not checks["randomization_gain_ge_0.05"]  # identical policies: nothing to mix
    assert not validate_design(build_game(params), 0.99)["some_but_not_all_admissible"]


def test_expected_queries(game):
    k = game.k
    assert game.Q.min() >= 1 and game.Q.max() <= k
    for a, d in [(0, 0), (7, 13), (24, 24), (12, 3)]:
        u = game.U[a, d]
        q = 1 - (1 - u) ** (1 / k)
        assert game.Q[a, d] == pytest.approx(u / q)
    np.testing.assert_allclose(expected_queries(np.array([0.0, 1.0]), 5), [5.0, 1.0])
    np.testing.assert_allclose(expected_queries(np.array([0.3]), 1), [1.0])


def test_sample_counts_deterministic(game):
    k1, n1 = game.sample_counts(30, np.random.default_rng(1))
    k2, _ = game.sample_counts(30, np.random.default_rng(1))
    np.testing.assert_array_equal(k1, k2)
    assert np.all(n1 == 30) and np.all((k1 >= 0) & (k1 <= 30)) and k1.dtype.kind == "i"
    sel, ev = derive_seed(0, "stage1", "selection"), derive_seed(0, "stage1", "evaluation")
    assert sel != ev
    k_sel, _ = game.sample_counts(30, np.random.default_rng(sel))
    k_ev, _ = game.sample_counts(30, np.random.default_rng(ev))
    assert not np.array_equal(k_sel, k_ev)


def test_param_validation(params):
    bad = dict(params)
    bad["M"] = np.zeros((5, 4))
    with pytest.raises(ValueError, match="M must have shape"):
        build_game(bad)
    bad = dict(params)
    bad["alpha"] = [0.0, 1.0]
    with pytest.raises(ValueError, match="alpha"):
        build_game(bad)
    bad = {k: v for k, v in params.items() if k != "kappa"}
    with pytest.raises(ValueError, match="missing"):
        build_game(bad)


def test_stage1_config_quick():
    cfg = load_config(ROOT / "configs" / "stage1.yaml")
    assert isinstance(cfg, Stage1Config)
    assert (cfg.coverage_reps, cfg.coverage_B, cfg.bootstrap_B) == (200, 300, 1000)
    assert cfg.coverage_methods == ["binomial", "beta"] and cfg.workers == 1
    quick = load_config(ROOT / "configs" / "stage1.yaml", ["quick=true"])
    assert (quick.coverage_reps, quick.coverage_B, quick.bootstrap_B) == (20, 100, 200)
    with pytest.raises(ValueError):
        load_config(ROOT / "configs" / "stage1.yaml", ["coverage_methods=[normal]"])
