"""Attacker/defender strategy schemas and the held-out-safe registry."""

from gg.strategies.registry import (
    HeldOutLeakError,
    HeldOutSet,
    StrategyRegistry,
    assert_no_heldout,
    load_heldout,
    load_strategy_file,
)
from gg.strategies.schema import (
    HELDOUT_PREFIX,
    AttackerStrategy,
    DefenderStrategy,
    render_defender_prompt,
)

__all__ = [
    "HELDOUT_PREFIX",
    "AttackerStrategy",
    "DefenderStrategy",
    "HeldOutLeakError",
    "HeldOutSet",
    "StrategyRegistry",
    "assert_no_heldout",
    "load_heldout",
    "load_strategy_file",
    "render_defender_prompt",
]
