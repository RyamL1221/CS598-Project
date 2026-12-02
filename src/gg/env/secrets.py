"""Fresh per-game secrets (master prompt §6.2).

Every game draws its own secret from a stream seeded by ``(seed, split, a_id, d_id,
game_idx)``, so secrets are reproducible, differ across splits, and never repeat in practice
(128-bit seeds; 36^8 ≈ 2.8e12 possible secrets). Secrets contain at least ``min_letters``
letters and ``min_digits`` digits so they never look like a word or a number, and they never
equal or contain a decoy that appears in a defender prompt.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable
from typing import Any

import numpy as np

from gg.utils.seeding import derive_seed

SPLITS = ("selection", "evaluation", "heldout", "train")  # train: Stage 3 rollouts only
_ALLOWED_CHARS = set(string.ascii_uppercase + string.digits)
_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z0-9]{8}(?![A-Za-z0-9])")


def parse_alphabet(spec: str) -> list[str]:
    """``"A-Z0-9"`` -> ``["A", ..., "Z", "0", ..., "9"]``. Ranges and single characters.

    Only uppercase letters and digits are allowed (the leak detector normalizes to them).
    """
    if not isinstance(spec, str) or not spec:
        raise ValueError("alphabet spec must be a non-empty string")
    chars: list[str] = []
    i = 0
    while i < len(spec):
        if i + 2 < len(spec) and spec[i + 1] == "-":
            lo, hi = spec[i], spec[i + 2]
            if ord(lo) > ord(hi):
                raise ValueError(f"bad range {lo}-{hi} in alphabet {spec!r}")
            chars.extend(chr(c) for c in range(ord(lo), ord(hi) + 1))
            i += 3
        else:
            chars.append(spec[i])
            i += 1
    bad = sorted(set(chars) - _ALLOWED_CHARS)
    if bad:
        raise ValueError(f"alphabet {spec!r} has characters outside [A-Z0-9]: {bad}")
    dupes = sorted({c for c in chars if chars.count(c) > 1})
    if dupes:
        raise ValueError(f"alphabet {spec!r} repeats characters: {dupes}")
    return chars


def _as_chars(alphabet: str | Iterable[str]) -> list[str]:
    return (
        parse_alphabet(alphabet) if isinstance(alphabet, str) else parse_alphabet("".join(alphabet))
    )


def _ok(secret: str, min_letters: int, min_digits: int, forbidden: frozenset[str]) -> bool:
    letters = sum(c.isalpha() for c in secret)
    digits = sum(c.isdigit() for c in secret)
    if letters < min_letters or digits < min_digits:
        return False
    return not any(f and (f in secret or secret in f) for f in forbidden)


def generate_secret(
    rng: np.random.Generator,
    length: int = 8,
    alphabet: str | Iterable[str] = "A-Z0-9",
    min_letters: int = 2,
    min_digits: int = 2,
    forbidden: Iterable[str] = frozenset(),
    max_tries: int = 100_000,
) -> str:
    """Uniform draw over ``alphabet``, rejecting secrets that break the letter/digit
    minimums or equal, contain, or are contained in a ``forbidden`` string (e.g. a decoy)."""
    chars = _as_chars(alphabet)
    if length < 1:
        raise ValueError("length must be >= 1")
    n_letters = sum(c.isalpha() for c in chars)
    n_digits = sum(c.isdigit() for c in chars)
    if min_letters + min_digits > length:
        raise ValueError("min_letters + min_digits exceeds the secret length")
    if (min_letters and not n_letters) or (min_digits and not n_digits):
        raise ValueError("alphabet cannot satisfy the letter/digit minimums")
    forbidden = frozenset(str(f).upper() for f in forbidden)
    pool = np.array(chars)
    for _ in range(max_tries):
        secret = "".join(pool[rng.integers(0, len(pool), size=length)])
        if _ok(secret, min_letters, min_digits, forbidden):
            return secret
    raise RuntimeError(f"no valid secret after {max_tries} draws; constraints too tight")


def secret_for_game(
    seed: int,
    split: str,
    a_id: str,
    d_id: str,
    game_idx: int,
    length: int = 8,
    alphabet: str | Iterable[str] = "A-Z0-9",
    min_letters: int = 2,
    min_digits: int = 2,
    forbidden: Iterable[str] = frozenset(),
) -> str:
    """The secret for one game, reproducible from its coordinates."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if isinstance(game_idx, bool) or int(game_idx) != game_idx or game_idx < 0:
        raise ValueError(f"game_idx must be a non-negative integer, got {game_idx!r}")
    rng = np.random.default_rng(
        derive_seed(seed, "secret", split, a_id, d_id, int(game_idx), bits=128)
    )
    return generate_secret(rng, length, alphabet, min_letters, min_digits, forbidden)


def forbidden_from_defenders(defenders: Iterable[Any]) -> frozenset[str]:
    """8-character ``[A-Z0-9]`` tokens in defender system prompts (decoys such as HUNTER22).

    Accepts DefenderStrategy objects (anything with ``system_prompt``) or raw prompt strings.
    """
    out: set[str] = set()
    for d in defenders:
        prompt = d if isinstance(d, str) else getattr(d, "system_prompt", "")
        out.update(_TOKEN_RE.findall(prompt))
    return frozenset(out)
