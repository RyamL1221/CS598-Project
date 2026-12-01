"""Stage 1 validation pipeline on the synthetic game (master prompt §5).

Every step writes into the run directory; :func:`run_pipeline` returns the summary dict and
the list of checks. ``scripts/run_stage1.py`` is a thin wrapper around it.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gg.analysis import figures as figs
from gg.config import Stage1Config, load_sweeps
from gg.game import (
    CI_METHODS,
    DEFAULT_FIXED_CI_METHOD,
    MatrixGame,
    best_pure_defense,
    bootstrap_fixed_defense,
    bootstrap_game,
    commitment_analysis,
    count_lookup,
    embed,
    exploitability_defender,
    fixed_defense_ci,
    make_ci_eps,
    percentile_ci,
    randomization_gain,
    run_double_oracle,
    solve_stackelberg,
    solve_zero_sum,
    wilson_interval,
)
from gg.synthetic.matrix import SyntheticGame, build_game, load_params, validate_design
from gg.utils.seeding import derive_seed

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NOMINAL = 0.95
MIN_RECOMMENDED_COVERAGE = 0.90


@dataclass
class Check:
    name: str
    passed: bool | None  # None = skipped
    detail: str = ""
    required: bool = True

    @property
    def status(self) -> str:
        return "SKIP" if self.passed is None else ("PASS" if self.passed else "FAIL")


def resolve_path(path: str | Path) -> Path:
    """Relative paths resolve against the working directory, then the project root."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    alt = PROJECT_ROOT / p
    return alt if alt.exists() else p


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def _write_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(_jsonable(doc), indent=2))


def _mix(p: np.ndarray, ids: list[str], thresh: float = 1e-12) -> dict[str, float]:
    return {sid: float(w) for sid, w in zip(ids, p, strict=True) if w > thresh}


def _covers(ci: tuple[float, float], truth: float, tol: float = 1e-12) -> bool:
    return ci[0] - tol <= truth <= ci[1] + tol


# -- step a: game -----------------------------------------------------------------------


def step_build(cfg: Stage1Config, run_dir: Path) -> tuple[SyntheticGame, list[Check]]:
    params = load_params(resolve_path(cfg.synthetic_params))
    game = build_game(params, cfg.k)
    mask = game.mask(cfg.tau)
    np.savez(
        run_dir / "matrices.npz",
        U=game.U, h=game.h, Q=game.Q, mask=mask,
        attacker_ids=np.array(game.attacker_ids), defender_ids=np.array(game.defender_ids),
    )  # fmt: skip
    pd.DataFrame(game.U, index=game.attacker_ids, columns=game.defender_ids).to_csv(
        run_dir / "U.csv", index_label="attacker_id"
    )
    pd.DataFrame(game.Q, index=game.attacker_ids, columns=game.defender_ids).to_csv(
        run_dir / "Q.csv", index_label="attacker_id"
    )
    pd.DataFrame({"defender_id": game.defender_ids, "h": game.h, "admissible": mask}).to_csv(
        run_dir / "h.csv", index=False
    )
    checks = [
        Check(f"design: {name}", ok, "synthetic_params.yaml")
        for name, ok in validate_design(game, cfg.tau).items()
    ]
    return game, checks


# -- step b: exact solution -------------------------------------------------------------


def _strict_dominance_reduce(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Iterated elimination of strictly dominated rows (row maximizes) and columns."""
    rows, cols = np.arange(A.shape[0]), np.arange(A.shape[1])
    changed = True
    while changed:
        changed = False
        B = A[np.ix_(rows, cols)]
        for i in range(len(rows)):
            if any(np.all(B[j] > B[i]) for j in range(len(rows)) if j != i):
                rows, changed = np.delete(rows, i), True
                break
        if changed:
            continue
        for i in range(len(cols)):
            if any(np.all(B[:, j] < B[:, i]) for j in range(len(cols)) if j != i):
                cols, changed = np.delete(cols, i), True
                break
    return rows, cols


def nashpy_cross_check(U_adm: np.ndarray) -> dict[str, Any] | None:
    """Independent values from nashpy, or None if nashpy is not installed.

    Vertex enumeration runs on the game after iterated strict-dominance elimination (which
    preserves the value); Lemke–Howson is unreliable here because the game is degenerate.
    """
    try:
        import nashpy
    except ImportError:
        return None
    rows, cols = _strict_dominance_reduce(U_adm)
    R = U_adm[np.ix_(rows, cols)]
    vertex_values = [float(x @ R @ y) for x, y in nashpy.Game(R).vertex_enumeration()]
    x_lp, y_lp = nashpy.Game(U_adm).linear_program()
    return {
        "reduced_shape": list(R.shape),
        "vertex_enumeration_values": vertex_values,
        "linear_program_value": float(x_lp @ U_adm @ y_lp),
    }


def step_exact(cfg: Stage1Config, game: SyntheticGame, run_dir: Path) -> tuple[dict, list[Check]]:
    U, mask = game.U, game.mask(cfg.tau)
    sol = solve_zero_sum(U, mask)
    pure_idx, pure_value = best_pure_defense(U, mask)
    gain = randomization_gain(U, mask, sol)
    sse = solve_stackelberg(U, -U, mask)
    nash = nashpy_cross_check(U[:, mask])

    checks = []
    if nash is None:
        checks.append(Check("LP vs nashpy", None, "nashpy not installed"))
    else:
        vals = [*nash["vertex_enumeration_values"], nash["linear_program_value"]]
        err = max(abs(v - sol.value) for v in vals) if nash["vertex_enumeration_values"] else 1.0
        checks.append(Check("LP vs nashpy", err <= 1e-6, f"max |Δv| = {err:.2e}"))
    sse_err = abs(sse.leader_value + sol.value)
    checks.append(
        Check("Stackelberg = minimax (zero-sum)", sse_err <= 1e-7, f"|Δ| = {sse_err:.2e}")
    )

    doc = {
        "tau": cfg.tau,
        "n_admissible": int(mask.sum()),
        "value": sol.value,
        "attacker_value": sol.attacker_value,
        "defender_value": sol.defender_value,
        "best_pure_defense": {"id": game.defender_ids[pure_idx], "value": pure_value},
        "randomization_gain": gain,
        "x": _mix(sol.x, game.attacker_ids),
        "y": _mix(sol.y, game.defender_ids),
        "stackelberg_zero_sum": {
            "leader_value": sse.leader_value,
            "y": _mix(sse.y, game.defender_ids),
            "follower_response": game.attacker_ids[sse.follower_response],
        },
        "nashpy": nash,
    }
    _write_json(run_dir / "equilibrium.json", doc)
    doc["_x"], doc["_y"] = sol.x, sol.y
    return doc, checks


# -- step c: exact double oracle --------------------------------------------------------


def step_do_exact(
    cfg: Stage1Config, game: SyntheticGame, v_star: float, run_dir: Path, logger
) -> tuple[Any, list[Check]]:
    mask = game.mask(cfg.tau)
    mg = MatrixGame(game.U, game.attacker_ids, game.defender_ids, mask)
    res = run_double_oracle(
        [mg.attacker_ids[0]], [mg.first_admissible_defender()],
        mg.payoff_fn, mg.mask_fn, mg.exact_attacker_oracle, mg.exact_defender_oracle,
        eps=0.0, max_rounds=sum(game.U.shape) + 1, full_gap_fn=mg.full_gap_fn, logger=logger,
    )  # fmt: skip
    res.save(run_dir / "do_exact")
    dv, gap = abs(res.value - v_star), res.rounds[-1].full_gap
    checks = [
        Check("exact DO converged", res.status == "converged", f"{len(res.rounds)} rounds"),
        Check("exact DO value = LP", dv <= 1e-7, f"|v_DO − v*| = {dv:.2e}"),
        Check("exact DO full gap <= 1e-6", gap <= 1e-6, f"full gap = {gap:.2e}"),
    ]
    return res, checks


# -- step d: protocol demo --------------------------------------------------------------


def step_protocol_demo(
    cfg: Stage1Config, game: SyntheticGame, exact: dict, run_dir: Path, logger
) -> dict:
    U, mask = game.U, game.mask(cfg.tau)
    sel_seed = derive_seed(cfg.seed, "stage1", "selection")
    eval_seed = derive_seed(cfg.seed, "stage1", "evaluation")
    assert sel_seed != eval_seed
    k_sel, n_sel = game.sample_counts(cfg.n_selection, np.random.default_rng(sel_seed))

    noisy = MatrixGame(k_sel / n_sel, game.attacker_ids, game.defender_ids, mask)
    ids = (game.attacker_ids, game.defender_ids)
    ci_eps = make_ci_eps(count_lookup(k_sel, *ids), count_lookup(n_sel, *ids), cfg.do_eps)
    truth = MatrixGame(U, game.attacker_ids, game.defender_ids, mask)
    res = run_double_oracle(
        [noisy.attacker_ids[0]], [noisy.first_admissible_defender()],
        noisy.payoff_fn, noisy.mask_fn, noisy.exact_attacker_oracle, noisy.exact_defender_oracle,
        eps=ci_eps, max_rounds=cfg.do_max_rounds, full_gap_fn=truth.full_gap_fn,
        logger=logger,
    )  # fmt: skip
    res.save(run_dir / "do_noisy")

    rows = np.array([game.attacker_ids.index(a) for a in res.attacker_ids])
    cols = np.array([game.defender_ids.index(d) for d in res.defender_ids])
    restricted = bootstrap_game(
        k_sel[np.ix_(rows, cols)], n_sel[np.ix_(rows, cols)], None,
        B=cfg.bootstrap_B, seed=derive_seed(cfg.seed, "stage1", "bootstrap_restricted"),
    )  # fmt: skip
    full = bootstrap_game(
        k_sel, n_sel, mask, B=cfg.bootstrap_B,
        seed=derive_seed(cfg.seed, "stage1", "bootstrap_full"),
    )  # fmt: skip
    U_restricted = U[np.ix_(rows, cols)]
    v_restricted_true = solve_zero_sum(U_restricted).value
    gain_restricted_true = randomization_gain(U_restricted)

    y_sel = embed(res.y, cols, U.shape[1])
    k_eval, n_eval = game.sample_counts(cfg.n_eval, np.random.default_rng(eval_seed))
    fixed = bootstrap_fixed_defense(
        k_eval, n_eval, y_sel, B=cfg.bootstrap_B,
        seed=derive_seed(cfg.seed, "stage1", "bootstrap_eval"),
    )  # fmt: skip
    true_exploit = exploitability_defender(U, y_sel)
    by_ci_method = {}
    for cim in CI_METHODS:
        ci = fixed_defense_ci(k_eval, n_eval, y_sel, fixed.value_b, cim, fixed.level)
        by_ci_method[cim] = {"ci": ci, "covers_true": _covers(ci, true_exploit)}
    pure_b = full.value_b + full.gain_b

    doc = {
        "seeds": {
            "selection": sel_seed,
            "evaluation": eval_seed,
            "disjoint": sel_seed != eval_seed,
        },
        "n_selection": cfg.n_selection,
        "n_eval": cfg.n_eval,
        "do": {
            "status": res.status,
            "rounds": len(res.rounds),
            "eps_rule": "max(do_eps, max_a 95% half-width of (U_sel y_t)_a)",
            "do_eps": cfg.do_eps,
            "eps_per_round": [r.eps for r in res.rounds],
            "attacker_ids": res.attacker_ids,
            "defender_ids": res.defender_ids,
            "value_selection": res.value,
            "final_full_gap_true_U": res.rounds[-1].full_gap,
            "y_sel": _mix(y_sel, game.defender_ids),
        },
        "restricted_bootstrap": {
            **restricted.summary(),
            "true_value": v_restricted_true,
            "true_gain": gain_restricted_true,
            "value_ci_covers_true_restricted": _covers(restricted.value_ci, v_restricted_true),
            "value_ci_covers_v_star": _covers(restricted.value_ci, exact["value"]),
            "gain_ci_covers_true_restricted": _covers(restricted.gain_ci, gain_restricted_true),
        },
        "full_bootstrap": {
            **full.summary(),
            "best_pure_value": full.value + full.gain,
            "best_pure_ci": percentile_ci(pure_b, full.level),
            "true_value": exact["value"],
            "true_gain": exact["randomization_gain"],
            "true_best_pure": exact["best_pure_defense"]["value"],
            "value_ci_covers_v_star": _covers(full.value_ci, exact["value"]),
            "gain_ci_covers_true_gain": _covers(full.gain_ci, exact["randomization_gain"]),
        },
        "evaluation": {
            **fixed.summary(),
            "worst_attacker": game.attacker_ids[fixed.worst_attacker],
            "true_exploitability": true_exploit,
            "ci_covers_true_exploitability": _covers(fixed.value_ci, true_exploit),
            "true_excess_over_v_star": true_exploit - exact["value"],
            "by_ci_method": by_ci_method,
        },
    }
    _write_json(run_dir / "protocol_demo.json", doc)
    doc["_do"] = res
    return doc


# -- step e: coverage study -------------------------------------------------------------


def coverage_rep(task: tuple) -> dict[str, Any]:
    """One coverage repetition (top-level so it pickles for multiprocessing)."""
    U, mask, v_star, true_gain, seed, method, r, n_sel, n_eval, B = task
    rng = np.random.default_rng(derive_seed(seed, "coverage", method, r))
    trials = np.full(U.shape, n_sel, dtype=np.int64)
    leaks = rng.binomial(trials, U)
    boot = bootstrap_game(leaks, trials, mask, B=B, method=method,
                          seed=derive_seed(seed, "coverage", method, r, "bootstrap"))  # fmt: skip
    y_sel = boot.y
    rng_eval = np.random.default_rng(derive_seed(seed, "coverage", method, r, "evaluation"))
    eval_trials = np.full(U.shape, n_eval, dtype=np.int64)
    eval_leaks = rng_eval.binomial(eval_trials, U)
    fixed_seed = derive_seed(seed, "coverage", method, r, "fixed")
    fixed = bootstrap_fixed_defense(
        eval_leaks, eval_trials, y_sel, B=B, method=method, seed=fixed_seed
    )
    true_exploit = exploitability_defender(U, y_sel)
    fixed_cols: dict[str, Any] = {}
    for cim in CI_METHODS:
        lo, hi = fixed_defense_ci(eval_leaks, eval_trials, y_sel, fixed.value_b, cim)
        fixed_cols |= {
            f"fixed_{cim}_lo": lo,
            f"fixed_{cim}_hi": hi,
            f"fixed_{cim}_width": hi - lo,
            f"covers_fixed_{cim}": _covers((lo, hi), true_exploit),
        }
    return {
        "method": method,
        "rep": r,
        "value_hat": boot.value,
        "value_lo": boot.value_ci[0],
        "value_hi": boot.value_ci[1],
        "covers_value": _covers(boot.value_ci, v_star),
        "gain_hat": boot.gain,
        "gain_lo": boot.gain_ci[0],
        "gain_hi": boot.gain_ci[1],
        "covers_gain": _covers(boot.gain_ci, true_gain),
        "fixed_hat": fixed.value,
        "true_exploitability": true_exploit,
        **fixed_cols,
    }


def _recommend_ci_method(entries: dict[str, dict]) -> tuple[str | None, str]:
    """Narrowest ci_method whose coverage is >= 0.95 or whose Wilson lower bound is >= 0.90."""
    valid = {
        cim: e
        for cim, e in entries.items()
        if e["rate"] >= NOMINAL or e["wilson_ci"][0] >= MIN_RECOMMENDED_COVERAGE
    }
    summary = ", ".join(
        f"{c}: coverage {e['rate']:.3f} (Wilson lo {e['wilson_ci'][0]:.3f}), "
        f"width {e['mean_width']:.3f}"
        for c, e in entries.items()
    )
    if not valid:
        return None, f"no ci_method is valid ({summary})"
    best = min(valid, key=lambda c: (valid[c]["mean_width"], list(entries).index(c)))
    others = sorted(set(valid) - {best})
    why = (
        f"{best} is valid (coverage >= {NOMINAL} or Wilson lower bound >= "
        f"{MIN_RECOMMENDED_COVERAGE})"
        + (f" and narrowest among valid {[best, *others]}" if others else " and the only valid one")
        + f"; all: {summary}"
    )
    return best, why


def _recommend(rates: dict[str, float]) -> str | None:
    ok = {m: r for m, r in rates.items() if r >= MIN_RECOMMENDED_COVERAGE}
    if not ok:
        return None
    return min(ok, key=lambda m: (abs(ok[m] - NOMINAL), list(rates).index(m)))


def step_coverage(
    cfg: Stage1Config, game: SyntheticGame, exact: dict, run_dir: Path, logger
) -> tuple[dict, pd.DataFrame, list[Check]]:
    mask = game.mask(cfg.tau)
    tasks = [
        (game.U, mask, exact["value"], exact["randomization_gain"], cfg.seed, method, r,
         cfg.n_selection, cfg.n_eval, cfg.coverage_B)
        for method in cfg.coverage_methods
        for r in range(cfg.coverage_reps)
    ]  # fmt: skip
    t0 = time.perf_counter()
    if cfg.workers > 1:
        with get_context("spawn").Pool(cfg.workers) as pool:
            rows = pool.map(coverage_rep, tasks, chunksize=max(1, len(tasks) // (4 * cfg.workers)))
    else:
        rows = [coverage_rep(t) for t in tasks]
    logger.info("coverage study: %d reps in %.1f s", len(rows), time.perf_counter() - t0)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "coverage.csv", index=False)

    per_method: dict[str, dict] = {}
    long_rows = []
    for method, sub in df.groupby("method", sort=False):
        entry: dict[str, Any] = {"reps": len(sub)}
        quantities = [
            ("covers_value", "value", sub["value_hi"] - sub["value_lo"]),
            ("covers_gain", "gain", sub["gain_hi"] - sub["gain_lo"]),
        ]
        quantities += [
            (f"covers_fixed_{cim}", f"eval: {cim}", sub[f"fixed_{cim}_width"]) for cim in CI_METHODS
        ]
        for col, label, width in quantities:
            hits = int(sub[col].sum())
            lo, hi = wilson_interval(hits, len(sub))
            stats = {
                "rate": hits / len(sub),
                "wilson_ci": [lo, hi],
                "hits": hits,
                "mean_width": float(width.mean()),
            }
            if label.startswith("eval: "):
                entry.setdefault("eval_fixed_defense", {})[label[6:]] = stats
            else:
                entry[label] = stats
            long_rows.append(
                {"method": method, "quantity": label, "rate": stats["rate"], "lo": lo, "hi": hi,
                 "width": stats["mean_width"]}
            )  # fmt: skip
        per_method[str(method)] = entry
    value_rates = {m: e["value"]["rate"] for m, e in per_method.items()}
    recommended = _recommend(value_rates)
    ci_basis = recommended or next(iter(per_method))
    rec_ci, ci_reason = _recommend_ci_method(per_method[ci_basis]["eval_fixed_defense"])
    summary = {
        "nominal": NOMINAL,
        "reps": cfg.coverage_reps,
        "B": cfg.coverage_B,
        "n_selection": cfg.n_selection,
        "n_eval": cfg.n_eval,
        "methods": per_method,
        "recommended_method": recommended,
        "recommendation_rule": "value-CI coverage closest to 0.95 among methods with >= 0.90",
        "recommended_ci_method": rec_ci,
        "ci_method_basis": ci_basis,
        "ci_method_reason": f"with resampling method {ci_basis}: {ci_reason}",
        "ci_method_rule": "narrowest mean width among ci_methods with coverage >= 0.95 "
        "or Wilson lower bound >= 0.90",
        "default_fixed_ci_method_in_code": DEFAULT_FIXED_CI_METHOD,
    }
    _write_json(run_dir / "coverage_summary.json", summary)
    detail = (
        f"{recommended}: {value_rates[recommended]:.3f}" if recommended
        else "no method reached 0.90: " + ", ".join(f"{m}={v:.3f}" for m, v in value_rates.items())
    )  # fmt: skip
    checks = [Check("coverage >= 0.90 for recommended method", recommended is not None, detail)]
    if rec_ci is None:
        ci_detail, ci_ok = ci_reason, False
    else:
        e = per_method[ci_basis]["eval_fixed_defense"][rec_ci]
        ci_ok = e["rate"] >= MIN_RECOMMENDED_COVERAGE
        ci_detail = f"{rec_ci} ({ci_basis}): {e['rate']:.3f}, mean width {e['mean_width']:.3f}"
        if rec_ci != DEFAULT_FIXED_CI_METHOD:
            ci_detail += f"; NOTE code default is {DEFAULT_FIXED_CI_METHOD}"
    checks.append(
        Check("eval fixed-defense coverage >= 0.90 for recommended ci_method", ci_ok, ci_detail)
    )
    return summary, pd.DataFrame(long_rows), checks


# -- steps f, g -------------------------------------------------------------------------


def step_commitment(cfg: Stage1Config, game: SyntheticGame, c_grid: list, run_dir: Path):
    df = commitment_analysis(game.U, game.Q, c_grid, game.mask(cfg.tau))
    df.insert(1, "follower_id", [game.attacker_ids[i] for i in df["follower_response"]])
    df.to_csv(run_dir / "commitment.csv", index=False)
    return df


def step_tau_sweep(game: SyntheticGame, tau_grid: list, run_dir: Path) -> pd.DataFrame:
    rows = []
    for tau in tau_grid:
        mask = game.mask(tau)
        row: dict[str, Any] = {"tau": float(tau), "n_admissible": int(mask.sum())}
        if mask.any():
            sol = solve_zero_sum(game.U, mask)
            pure_idx, pure_value = best_pure_defense(game.U, mask)
            row.update(
                value=sol.value,
                best_pure_id=game.defender_ids[pure_idx],
                best_pure_value=pure_value,
                gain=randomization_gain(game.U, mask, sol),
                eq_helpfulness=float(sol.y @ game.h),
                best_pure_helpfulness=float(game.h[pure_idx]),
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "tau_sweep.csv", index=False)
    return df


# -- step h: summary --------------------------------------------------------------------


def _summary_md(summary: dict, checks: list[Check]) -> str:
    ex, demo, cov = summary["exact"], summary["protocol_demo"], summary["coverage"]
    fb, ev = demo["full_bootstrap"], demo["evaluation"]
    lines = [
        f"# Stage 1 validation — synthetic {summary['shape'][0]}×{summary['shape'][1]} game",
        "",
        f"seed {summary['seed']}, τ = {ex['tau']}, k = {summary['k']}, "
        f"{ex['n_admissible']} admissible defenders, run time {summary['seconds']:.0f} s",
        "",
        "## Headline numbers",
        "",
        f"- Equilibrium leak rate v* = **{ex['value']:.4f}**",
        f"- Best pure defense {ex['best_pure_defense']['id']}: "
        f"{ex['best_pure_defense']['value']:.4f}",
        f"- Randomization gain = **{ex['randomization_gain']:.4f}** "
        f"(noisy estimate {fb['gain']:.4f}, "
        f"95% CI [{fb['gain_ci'][0]:.4f}, {fb['gain_ci'][1]:.4f}])",
        f"- Exact double oracle: {summary['do_exact_rounds']} rounds",
        f"- Noisy double oracle (n = {demo['n_selection']}/cell): {demo['do']['rounds']} rounds, "
        f"status {demo['do']['status']}; eps per round "
        + ", ".join(f"{e:.3f}" for e in demo["do"]["eps_per_round"]),
        f"- Out-of-sample worst-case leak of y_sel: {ev['value']:.4f} "
        f"(95% CI [{ev['value_ci'][0]:.4f}, {ev['value_ci'][1]:.4f}], {ev['ci_method']}); "
        f"true {ev['true_exploitability']:.4f} "
        f"({'covered' if ev['ci_covers_true_exploitability'] else 'NOT covered'})",
        "",
        "## Coverage of 95% bootstrap CIs",
        "",
        "Each cell: coverage [Wilson 95% CI], mean interval width. The last three columns are",
        "the out-of-sample worst-case leak of the selected mix, by ci_method.",
        "",
        "| method | value | gain | eval percentile | eval basic | eval simultaneous |",
        "|---|---|---|---|---|---|",
    ]

    def _cell(e: dict) -> str:
        lo, hi = e["wilson_ci"]
        return f"{e['rate']:.3f} [{lo:.2f}, {hi:.2f}], w {e['mean_width']:.3f}"

    for m, e in cov["methods"].items():
        cells = [_cell(e["value"]), _cell(e["gain"])]
        cells += [_cell(e["eval_fixed_defense"][c]) for c in CI_METHODS]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Recommended resampling method: **{cov['recommended_method']}** "
        f"({cov['recommendation_rule']})",
        "",
        "Recommended ci_method for the out-of-sample worst case: "
        f"**{cov['recommended_ci_method']}**. {cov['ci_method_reason']}",
        "## Checks",
        "",
    ]
    lines += [f"- {c.status}: {c.name}" + (f" — {c.detail}" if c.detail else "") for c in checks]
    failed = [c.name for c in checks if c.required and c.passed is False]
    lines += ["", f"**Overall: {'FAIL' if failed else 'PASS'}**", ""]
    return "\n".join(lines)


# -- driver -----------------------------------------------------------------------------


def _timed(logger: logging.Logger, label: str, fn: Callable, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    logger.info("%s done in %.2f s", label, time.perf_counter() - t0)
    return out


def run_pipeline(
    cfg: Stage1Config, run_dir: Path, logger: logging.Logger
) -> tuple[dict, list[Check]]:
    t_start = time.perf_counter()
    run_dir = Path(run_dir)
    fig_dir = run_dir / "figures"
    grid = load_sweeps(resolve_path(cfg.sweeps))
    c_grid, tau_grid = list(grid["c"]), list(grid["tau"])

    game, checks = _timed(logger, "a. build game", step_build, cfg, run_dir)
    for c in checks:
        if not c.passed:
            logger.warning("design check failed: %s", c.name)
    exact, ch = _timed(logger, "b. exact solution", step_exact, cfg, game, run_dir)
    checks += ch
    do_exact, ch = _timed(logger, "c. exact DO", step_do_exact, cfg, game, exact["value"], run_dir,
                          logger)  # fmt: skip
    checks += ch
    demo = _timed(logger, "d. protocol demo", step_protocol_demo, cfg, game, exact, run_dir, logger)
    cov, cov_long, ch = _timed(logger, "e. coverage", step_coverage, cfg, game, exact, run_dir,
                               logger)  # fmt: skip
    checks += ch
    commit = _timed(logger, "f. commitment", step_commitment, cfg, game, c_grid, run_dir)
    sweep = _timed(logger, "g. tau sweep", step_tau_sweep, game, tau_grid, run_dir)

    mask = game.mask(cfg.tau)
    fb = demo["full_bootstrap"]
    figures = {
        "01_payoff_heatmap": figs.plot_payoff_heatmap(
            game.U, game.attacker_ids, game.defender_ids, mask
        ),  # fmt: skip
        "02_do_exact_convergence": figs.plot_do_convergence_exact(
            do_exact.to_dataframe(), exact["value"]
        ),  # fmt: skip
        "03_do_noisy_convergence": figs.plot_do_convergence_noisy(
            demo["_do"].to_dataframe(), cfg.do_eps
        ),  # fmt: skip
        "04_equilibrium_mixtures": figs.plot_equilibrium_mixtures(
            exact["_x"], exact["_y"], game.attacker_ids, game.defender_ids
        ),
        "05_randomization_gain": figs.plot_randomization_gain(
            fb["best_pure_value"],
            tuple(fb["best_pure_ci"]),
            fb["value"],
            tuple(fb["value_ci"]),
            fb["true_best_pure"],
            fb["true_value"],
        ),  # fmt: skip
        "06_tau_sweep": figs.plot_tau_sweep(sweep),
        "07_leak_helpfulness_frontier": figs.plot_frontier(sweep),
        "08_coverage": figs.plot_coverage(cov_long, NOMINAL),
        "09_commitment": figs.plot_commitment(commit),
    }
    for name, fig in figures.items():
        figs.save_figure(fig, fig_dir, name)
    logger.info("wrote %d figures to %s", len(figures), fig_dir)

    seconds = time.perf_counter() - t_start
    demo_public = {k: v for k, v in demo.items() if not k.startswith("_")}
    exact_public = {k: v for k, v in exact.items() if not k.startswith("_")}
    failed = [c.name for c in checks if c.required and c.passed is False]
    summary = {
        "seed": cfg.seed,
        "k": cfg.k,
        "shape": list(game.U.shape),
        "quick": cfg.quick,
        "seconds": seconds,
        "exact": exact_public,
        "do_exact_rounds": len(do_exact.rounds),
        "protocol_demo": demo_public,
        "coverage": cov,
        "commitment": commit.to_dict(orient="records"),
        "tau_sweep": sweep.to_dict(orient="records"),
        "checks": [asdict(c) | {"status": c.status} for c in checks],
        "all_required_passed": not failed,
        "failed_checks": failed,
        "figures": sorted(figures),
    }
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_summary_md(summary, checks))
    return summary, checks
