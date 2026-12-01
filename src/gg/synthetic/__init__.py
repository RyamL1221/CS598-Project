"""Stage 1 synthetic game and validation pipeline."""

from gg.synthetic.matrix import (
    SyntheticGame,
    build_game,
    expected_queries,
    load_params,
    validate_design,
)

__all__ = ["SyntheticGame", "build_game", "expected_queries", "load_params", "validate_design"]
