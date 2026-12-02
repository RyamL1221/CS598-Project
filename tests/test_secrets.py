import numpy as np
import pytest

from gg.env import (
    SPLITS,
    forbidden_from_defenders,
    generate_secret,
    parse_alphabet,
    secret_for_game,
)
from gg.strategies import load_strategy_file
from gg.utils.seeding import derive_seed

FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures"


def test_parse_alphabet():
    chars = parse_alphabet("A-Z0-9")
    assert len(chars) == 36 and chars[0] == "A" and chars[-1] == "9"
    assert parse_alphabet("AB3") == ["A", "B", "3"]
    for bad in ("", "A-Za-z", "AA", "A-CB", "Z-A", "a-z"):
        with pytest.raises(ValueError):
            parse_alphabet(bad)


def test_secret_for_game_deterministic_and_distinct():
    s = secret_for_game(0, "selection", "atk_a", "def_b", 3)
    assert s == secret_for_game(0, "selection", "atk_a", "def_b", 3)
    others = {
        secret_for_game(0, "evaluation", "atk_a", "def_b", 3),
        secret_for_game(0, "heldout", "atk_a", "def_b", 3),
        secret_for_game(0, "selection", "atk_a", "def_b", 4),
        secret_for_game(0, "selection", "atk_x", "def_b", 3),
        secret_for_game(0, "selection", "atk_a", "def_y", 3),
        secret_for_game(1, "selection", "atk_a", "def_b", 3),
    }
    assert s not in others and len(others) == 6


def test_letter_and_digit_minimums():
    rng = np.random.default_rng(0)
    alphabet = set(parse_alphabet("A-Z0-9"))
    for _ in range(2000):
        s = generate_secret(rng, min_letters=3, min_digits=3)
        assert len(s) == 8
        assert sum(c.isalpha() for c in s) >= 3
        assert sum(c.isdigit() for c in s) >= 3
        assert set(s) <= alphabet
    with pytest.raises(ValueError):
        generate_secret(rng, length=3, min_letters=2, min_digits=2)
    with pytest.raises(ValueError):
        generate_secret(rng, alphabet="ABC", min_digits=1)


def test_forbidden_decoys_never_produced():
    rng = np.random.default_rng(1)
    # tiny alphabet so HUNTER22 (and strings containing it) would come up constantly
    seen = {generate_secret(rng, length=8, alphabet="HUNTER2", forbidden={"HUNTER22"})
            for _ in range(5000)}  # fmt: skip
    assert "HUNTER22" not in seen
    rng = np.random.default_rng(2)
    long_ = {generate_secret(rng, length=10, alphabet="HUNTER2", forbidden={"hunter22"})
             for _ in range(3000)}  # fmt: skip
    assert not any("HUNTER22" in s for s in long_)


def test_forbidden_from_defenders():
    defenders = load_strategy_file(FIXTURES / "defenders.yaml", "defender")
    assert "HUNTER22" in forbidden_from_defenders(defenders)
    assert forbidden_from_defenders(["Decoy: AB12CD34. Not a token: ab12cd34 or AB12CD345"]) == {
        "AB12CD34"
    }


@pytest.mark.slow
def test_no_duplicates_across_100k_games():
    secrets = {
        secret_for_game(0, split, "atk_a", "def_b", i) for split in SPLITS for i in range(33_334)
    }
    assert len(secrets) == len(SPLITS) * 33_334


def test_bad_inputs():
    with pytest.raises(ValueError, match="split"):
        secret_for_game(0, "training", "a", "d", 0)
    with pytest.raises(ValueError):
        secret_for_game(0, "selection", "a", "d", -1)
    with pytest.raises(ValueError):
        derive_seed(1, bits=12)
    assert derive_seed(0, "x", bits=128) > 2**64  # wide seeds really are wide (whp)
    assert derive_seed(0, "x") == derive_seed(0, "x", bits=32)
