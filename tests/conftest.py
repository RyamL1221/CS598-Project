"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest


def _generate_random_games(
    n: int = 200, seed: int = 0
) -> list[tuple[int, np.ndarray, np.ndarray | None]]:
    """Seeded random zero-sum games: ``(case_index, U, admissible_mask_or_None)``.

    Shapes include 1×6, 6×1, 1×1, 3×7 and 25×25 plus random shapes up to 25×25; entries are
    uniform in [0, 1]. Half the cases carry a random non-empty admissibility mask.
    """
    rng = np.random.default_rng(seed)
    fixed = [(1, 6), (6, 1), (1, 1), (3, 7), (25, 25)]
    cases = []
    for i in range(n):
        shape = fixed[i] if i < len(fixed) else tuple(rng.integers(1, 26, size=2))
        if i >= len(fixed) and i % 10 == 0:
            shape = fixed[i % len(fixed)]
        U = rng.uniform(size=shape)
        mask = None
        if i % 2 == 1 and shape[1] > 1:
            mask = rng.uniform(size=shape[1]) < 0.7
            mask[rng.integers(shape[1])] = True
        cases.append((i, U, mask))
    return cases


@pytest.fixture(scope="session")
def random_games() -> list[tuple[int, np.ndarray, np.ndarray | None]]:
    """200 seeded random games (see ``_generate_random_games``)."""
    return _generate_random_games()
