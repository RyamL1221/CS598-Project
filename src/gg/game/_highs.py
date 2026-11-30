"""Shared HiGHS settings for every LP in gg.game."""

# Tight tolerances: the defaults (1e-7) are too loose for 1e-8 agreement with analytic
# values, the strong-duality check, and Stackelberg incentive constraints.
HIGHS_OPTIONS: dict[str, float] = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}
