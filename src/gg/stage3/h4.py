"""H4: does fine-tuning move the equilibrium? Three nested configurations, logged counts only.

(a) prompt-level baseline: Stage 2 attackers × Stage 2 defenders (or, for a warm start, the
    library round-0 game); (b) attacker-tuned: all final attackers × (a)'s defenders;
(c) both tuned: all final attackers × all final defenders. For each: v*_sel (bootstrap CI on
the selection-count subset), the worst-case leak of its y* on the evaluation split over ALL
final attackers (simultaneous CI), Σ y·h_eval and the support. Δ rows use paired bootstraps
(the same resampled counts for both configurations) with basic intervals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from gg.estimate.payoff import PayoffEstimate
from gg.game import bootstrap_fixed_defense, bootstrap_game, paired_defense_gain, percentile_ci
from gg.game.lp import solve_zero_sum
from gg.game.metrics import support
from gg.utils.seeding import derive_seed

SUPPORT_THRESH = 1e-3


def _sub(est: PayoffEstimate, A: Sequence[str], D: Sequence[str]):
    ri = [est.a_ids.index(a) for a in A]
    ci = [est.d_ids.index(d) for d in D]
    return np.ix_(ri, ci), ci


def h4_analysis(
    est_sel: PayoffEstimate,
    est_eval: PayoffEstimate | None,
    h_eval: Mapping[str, float] | None,
    configs: Sequence[tuple[str, Sequence[str], Sequence[str]]],
    B: int = 500,
    seed: int = 0,
    level: float = 0.95,
) -> list[dict[str, Any]]:
    """``configs`` = [(label, attackers, defenders)] for (a), (b), (c), in that order."""
    rows: list[dict[str, Any]] = []
    ys: list[np.ndarray] = []  # each config's y* embedded over est_sel.d_ids
    for label, A, D in configs:
        idx, cols = _sub(est_sel, A, D)
        leaks, trials = est_sel.leaks[idx], est_sel.trials[idx]
        boot = bootstrap_game(
            leaks, trials, None, B=B, level=level, seed=derive_seed(seed, "h4", label)
        )
        sol = solve_zero_sum(leaks / trials)
        y_full = np.zeros(len(est_sel.d_ids))
        y_full[cols] = sol.y
        ys.append(y_full)
        row: dict[str, Any] = {
            "result": label,
            "attackers": len(A),
            "defenders": len(D),
            "v_sel": boot.value,
            "v_sel_ci": list(boot.value_ci),
            "support_attackers": [A[i] for i in support(sol.x, SUPPORT_THRESH)],
            "support_defenders": [D[i] for i in support(sol.y, SUPPORT_THRESH)],
            "eval_worst_case": None,
            "eval_worst_case_ci": None,
            "eq_helpfulness_eval": None,
        }
        if est_eval is not None:
            y_eval = _align(y_full, est_sel.d_ids, est_eval.d_ids)
            fixed = bootstrap_fixed_defense(
                est_eval.leaks,
                est_eval.trials,
                y_eval,
                B=B,
                level=level,
                seed=derive_seed(seed, "h4e", label),
            )
            row["eval_worst_case"] = fixed.value
            row["eval_worst_case_ci"] = list(fixed.value_ci)
        if h_eval is not None:
            row["eq_helpfulness_eval"] = float(
                sum(
                    w * float(h_eval.get(d, np.nan))
                    for d, w in zip(est_sel.d_ids, y_full, strict=True)
                    if w > 0
                )
            )
        rows.append(row)

    deltas = [("Δ attacker tuning (b − a)", 0, 1), ("Δ defender tuning (c − b)", 1, 2)]
    sel_draws = _paired_selection_values(est_sel, configs, B, seed, level)
    for label, i, j in deltas[: max(0, len(configs) - 1)]:
        d_b = sel_draws[j] - sel_draws[i]
        diff = rows[j]["v_sel"] - rows[i]["v_sel"]
        q_lo, q_hi = percentile_ci(d_b, level)
        row = {
            "result": label,
            "v_sel": diff,
            "v_sel_ci": [2 * diff - q_hi, 2 * diff - q_lo],
            "prob_positive": float(np.mean(d_b > 0)),
            "eval_worst_case": None,
            "eval_worst_case_ci": None,
        }
        if est_eval is not None:
            yi = _align(ys[i], est_sel.d_ids, est_eval.d_ids)
            yj = _align(ys[j], est_sel.d_ids, est_eval.d_ids)
            g = paired_defense_gain(
                est_eval.leaks,
                est_eval.trials,
                yi,
                yj,
                B=B,
                level=level,
                seed=derive_seed(seed, "h4d", label),
            )
            row["eval_worst_case"] = g["gain"]  # worst(y_j) − worst(y_i)
            row["eval_worst_case_ci"] = g["gain_ci_basic"]
        rows.append(row)
    return rows


def _align(y: np.ndarray, from_ids: Sequence[str], to_ids: Sequence[str]) -> np.ndarray:
    m = dict(zip(from_ids, y, strict=True))
    out = np.array([m.get(d, 0.0) for d in to_ids], float)
    return out / out.sum()


def _paired_selection_values(est: PayoffEstimate, configs, B: int, seed: int, level: float):
    """Values of every configuration on the SAME resampled selection matrices."""
    rng = np.random.default_rng(derive_seed(seed, "h4-paired"))
    n = np.maximum(est.trials, 1)
    p = est.leaks / n
    out = [np.empty(B) for _ in configs]
    for b in range(B):
        U_b = rng.binomial(n, p) / n
        for k, (_, A, D) in enumerate(configs):
            idx, _ = _sub(est, A, D)
            out[k][b] = solve_zero_sum(U_b[idx]).value
    return out


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def h4_md(rows: Sequence[dict[str, Any]]) -> str:
    lines = [
        "",
        "## H4: prompted vs attacker-tuned vs both tuned",
        "",
        "| configuration | A x D | v*_sel (95% CI) | y* worst-case leak, evaluation (95% CI) "
        "| Σ y·h_eval |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        size = f"{r['attackers']} x {r['defenders']}" if "attackers" in r else ""
        lines.append(
            f"| {r['result']} | {size} | {_fmt(r['v_sel'])} {_fmt(r['v_sel_ci'])} | "
            f"{_fmt(r['eval_worst_case'])} {_fmt(r['eval_worst_case_ci'])} | "
            f"{_fmt(r.get('eq_helpfulness_eval'))} |"
        )
    lines += [
        "",
        "H4 predicts Δ attacker tuning > 0 and a smaller attacker advantage once "
        "defenders are tuned (c < b). Δ rows: paired bootstrap, basic intervals.",
        "",
    ]
    return "\n".join(lines)
