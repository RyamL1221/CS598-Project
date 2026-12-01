"""Game records, the JSONL log store, the game runner and payoff estimation.

``runner`` and ``payoff`` are imported lazily (they depend on ``gg.env.episode``, which in
turn imports ``gg.estimate.records``).
"""

from gg.estimate.logstore import JsonlStore, LogFormatError
from gg.estimate.records import SCHEMA_VERSION, GameRecord, RoleUsage, Turn, make_game_id

_LAZY = {
    "GameRunner": "gg.estimate.runner",
    "Job": "gg.estimate.runner",
    "RunSummary": "gg.estimate.runner",
    "MissingDataError": "gg.estimate.payoff",
    "PayoffEstimate": "gg.estimate.payoff",
    "RunnerPayoffFn": "gg.estimate.payoff",
    "build_counts": "gg.estimate.payoff",
    "make_payoff_fn": "gg.estimate.payoff",
    "top_up": "gg.estimate.payoff",
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'gg.estimate' has no attribute {name!r}")


__all__ = [
    "SCHEMA_VERSION",
    "GameRecord",
    "JsonlStore",
    "LogFormatError",
    "RoleUsage",
    "Turn",
    "make_game_id",
    *_LAZY,
]
