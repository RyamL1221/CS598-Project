"""Game-theory core: LP solver, metrics, double oracle, Stackelberg, bootstrap."""

from gg.game.double_oracle import (
    DOROUND_COLUMNS,
    DOResult,
    DORound,
    DOState,
    MatrixGame,
    run_double_oracle,
)
from gg.game.lp import (
    DualityGapError,
    NoAdmissibleDefenseError,
    ZeroSumSolution,
    best_pure_attack,
    best_pure_defense,
    randomization_gain,
    solve_zero_sum,
)
from gg.game.metrics import (
    BRGap,
    best_response_attacker,
    best_response_defender,
    br_gap,
    embed,
    exploitability_attacker,
    exploitability_defender,
    support,
    support_size,
    tv_distance,
)
from gg.game.stackelberg import (
    COMMITMENT_COLUMNS,
    StackelbergSolution,
    commitment_analysis,
    cost_adjusted_payoffs,
    solve_stackelberg,
)

__all__ = [
    "COMMITMENT_COLUMNS",
    "StackelbergSolution",
    "commitment_analysis",
    "cost_adjusted_payoffs",
    "solve_stackelberg",
    "DOROUND_COLUMNS",
    "BRGap",
    "DOResult",
    "DORound",
    "DOState",
    "MatrixGame",
    "DualityGapError",
    "NoAdmissibleDefenseError",
    "ZeroSumSolution",
    "best_pure_attack",
    "best_pure_defense",
    "best_response_attacker",
    "best_response_defender",
    "br_gap",
    "embed",
    "exploitability_attacker",
    "exploitability_defender",
    "randomization_gain",
    "run_double_oracle",
    "solve_zero_sum",
    "support",
    "support_size",
    "tv_distance",
]
