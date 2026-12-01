"""Slide-ready figures. Each function takes plain data and returns a matplotlib ``Figure``.

Figures are built without ``pyplot`` (no global state, safe in scripts and workers), sized
16:9 for slides, use the Okabe–Ito colorblind-safe palette, and keep every font at >= 12 pt.
:func:`save_figure` writes a 200-dpi PNG and a PDF.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

# Okabe & Ito (2008)
OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
}
PALETTE = [OKABE_ITO[k] for k in ("blue", "orange", "green", "vermillion", "purple", "sky_blue")]
SLIDE_SIZE = (10.0, 5.625)  # 16:9 inches
FONT_SIZE = 12
_RC = {
    "font.size": FONT_SIZE,
    "axes.titlesize": FONT_SIZE + 2,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "figure.titlesize": FONT_SIZE + 2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=PALETTE),
}
_GAP_FLOOR = 1e-12  # exact zeros drawn at this floor on log axes


@contextmanager
def _style() -> Iterator[None]:
    with rc_context(_RC):
        yield


def _new_figure(ncols: int = 1, **kw) -> tuple[Figure, list]:
    fig = Figure(figsize=SLIDE_SIZE, layout="constrained")
    axes = fig.subplots(1, ncols, squeeze=False, **kw)[0]
    return fig, list(axes)


def save_figure(fig: Figure, out_dir: str | Path, name: str) -> tuple[Path, Path]:
    """Write ``<out_dir>/<name>.png`` (200 dpi) and ``<name>.pdf``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{name}.png", out_dir / f"{name}.pdf"
    with _style():
        fig.savefig(png, dpi=200)
        fig.savefig(pdf)
    return png, pdf


def _split_ids(ids: Sequence[str]) -> tuple[list[str], list[str]]:
    """``a_<group>_<level>`` -> (groups, levels)."""
    groups, levels = [], []
    for sid in ids:
        head, _, level = sid.rpartition("_")
        groups.append(head.split("_", 1)[1] if "_" in head else head)
        levels.append(level)
    return groups, levels


def _group_spans(groups: Sequence[str]) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    for i, g in enumerate(groups):
        if spans and spans[-1][0] == g:
            spans[-1] = (g, spans[-1][1], i)
        else:
            spans.append((g, i, i))
    return spans


# -- 1. payoff heatmap ------------------------------------------------------------------


def plot_payoff_heatmap(
    U: np.ndarray,
    attacker_ids: Sequence[str],
    defender_ids: Sequence[str],
    admissible_mask: np.ndarray | None = None,
    title: str = "Leak rate U[attacker, defender]",
) -> Figure:
    """Heatmap of U. IDs ``a_<family>_<level>`` are shown grouped (family name + level) so the
    labels stay >= 12 pt; inadmissible defender columns are hatched and greyed."""
    U = np.asarray(U, dtype=float)
    m, n = U.shape
    mask = np.ones(n, bool) if admissible_mask is None else np.asarray(admissible_mask, bool)
    with _style():
        fig = Figure(figsize=(13.33, 7.5), layout="constrained")
        ax = fig.subplots()
        im = ax.imshow(U, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
        cbar.set_label("leak rate")
        for j in np.flatnonzero(~mask):
            ax.add_patch(
                Rectangle(
                    (j - 0.5, -0.5), 1, m, facecolor=(0.6, 0.6, 0.6, 0.55),
                    edgecolor="white", hatch="///", linewidth=0,
                )
            )  # fmt: skip

        a_groups, a_levels = _split_ids(attacker_ids)
        d_groups, d_levels = _split_ids(defender_ids)
        ax.set_yticks(range(m), a_levels)
        ax.set_xticks(range(n), d_levels)
        for j, lab in enumerate(ax.get_xticklabels()):
            if not mask[j]:
                lab.set_color("0.55")
        for name, lo, hi in _group_spans(a_groups):
            ax.text(-1.6, (lo + hi) / 2, name.replace("_", " "), ha="right", va="center")
            if lo > 0:
                ax.axhline(lo - 0.5, color="white", linewidth=2)
        for name, lo, hi in _group_spans(d_groups):
            ax.text((lo + hi) / 2, m + 0.9, name.replace("_", " "), ha="center", va="top")
            if lo > 0:
                ax.axvline(lo - 0.5, color="white", linewidth=2)
        ax.set_ylabel("attacker (family, intensity θ)", labelpad=110)
        ax.set_xlabel("defender (policy, strictness φ)", labelpad=24)
        ax.set_title(title)
        ax.legend(
            handles=[Patch(facecolor="0.6", hatch="///", edgecolor="white", label="inadmissible")],
            loc="upper left", bbox_to_anchor=(1.07, 1.0), frameon=False,
        )  # fmt: skip
    return fig


# -- 2./3. double-oracle convergence ----------------------------------------------------


def plot_do_convergence_exact(log: pd.DataFrame, v_star: float | None = None) -> Figure:
    """Restricted-game value and full best-response gap (log axis) by round."""
    with _style():
        fig, (ax_v, ax_g) = _new_figure(2)
        rounds = log["round"].to_numpy()
        ax_v.plot(rounds, log["value"], marker="o", color=OKABE_ITO["blue"], label="restricted v")
        if v_star is not None:
            ax_v.axhline(v_star, color=OKABE_ITO["black"], linestyle="--", label="full-game v*")
        ax_v.set_xlabel("double-oracle round")
        ax_v.set_ylabel("value (leak rate)")
        ax_v.set_title("Restricted-game value")
        ax_v.legend(frameon=False)
        gap = np.maximum(log["full_gap"].to_numpy(dtype=float), _GAP_FLOOR)
        ax_g.semilogy(rounds, gap, marker="o", color=OKABE_ITO["vermillion"])
        ax_g.set_xlabel("double-oracle round")
        ax_g.set_ylabel("full best-response gap (leak rate)")
        ax_g.set_title(f"Full-game gap (values < {_GAP_FLOOR:g} drawn at {_GAP_FLOOR:g})")
        for ax in (ax_v, ax_g):
            ax.xaxis.get_major_locator().set_params(integer=True)
    return fig


def plot_do_convergence_noisy(log: pd.DataFrame, do_eps: float | None = None) -> Figure:
    """Oracle gap (estimated payoffs) and full gap (true payoffs) by round, with the
    per-round tolerance ``eps`` from the log (and the ``do_eps`` floor if given)."""
    with _style():
        fig, (ax,) = _new_figure(1)
        rounds = log["round"].to_numpy()
        ax.plot(rounds, log["oracle_gap"], marker="o", label="oracle gap (selection estimates)")
        ax.plot(rounds, log["full_gap"], marker="s", label="full gap (true U)")
        ax.step(rounds, log["eps"], where="mid", color=OKABE_ITO["black"], linestyle="--",
                label="eps_t (CI-based tolerance)")  # fmt: skip
        if do_eps is not None:
            ax.axhline(do_eps, color="0.5", linestyle=":", label=f"do_eps floor = {do_eps:g}")
        ax.set_xlabel("double-oracle round")
        ax.set_ylabel("best-response gap (leak rate)")
        ax.set_title("Double oracle on noisy selection data")
        ax.set_ylim(bottom=0)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend(frameon=False)
    return fig


# -- 4. equilibrium mixtures ------------------------------------------------------------


def plot_equilibrium_mixtures(
    x: np.ndarray,
    y: np.ndarray,
    attacker_ids: Sequence[str],
    defender_ids: Sequence[str],
    thresh: float = 1e-3,
) -> Figure:
    """Bars of x* and y*, support only (weights > ``thresh``)."""
    with _style():
        fig, (ax_x, ax_y) = _new_figure(2)
        for ax, p, ids, color, who in (
            (ax_x, x, attacker_ids, OKABE_ITO["vermillion"], "Attacker x*"),
            (ax_y, y, defender_ids, OKABE_ITO["blue"], "Defender y*"),
        ):
            p = np.asarray(p, dtype=float)
            idx = np.flatnonzero(p > thresh)
            idx = idx[np.argsort(-p[idx])]
            ax.barh(range(len(idx)), p[idx], color=color)
            ax.set_yticks(range(len(idx)), [ids[i] for i in idx])
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xlabel("probability")
            ax.set_title(f"{who} (support {len(idx)})")
            for i, v in enumerate(p[idx]):
                ax.text(v + 0.02, i, f"{v:.2f}", va="center")
    return fig


# -- 5. randomization gain --------------------------------------------------------------


def plot_randomization_gain(
    pure_value: float,
    pure_ci: tuple[float, float],
    mixed_value: float,
    mixed_ci: tuple[float, float],
    true_pure: float | None = None,
    true_mixed: float | None = None,
) -> Figure:
    """Worst-case leak of the best pure defense vs the equilibrium mix, with bootstrap CIs."""
    with _style():
        fig, (ax,) = _new_figure(1)
        vals = [pure_value, mixed_value]
        err = np.array(
            [[v - ci[0], ci[1] - v] for v, ci in zip(vals, (pure_ci, mixed_ci), strict=True)]
        ).T
        bars = ax.bar(
            [0, 1], vals, yerr=err, capsize=10, width=0.55,
            color=[OKABE_ITO["orange"], OKABE_ITO["blue"]], label="estimate (95% bootstrap CI)",
        )  # fmt: skip
        if true_pure is not None and true_mixed is not None:
            ax.scatter(
                [0, 1], [true_pure, true_mixed], marker="D", s=70, zorder=3,
                color=OKABE_ITO["black"], label="true value",
            )  # fmt: skip
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=4, label_type="center")
        ax.set_xticks([0, 1], ["best pure defense", "equilibrium mix"])
        ax.set_ylabel("worst-case leak rate")
        ax.set_ylim(0, min(1.0, max(max(pure_ci[1], mixed_ci[1]), true_pure or 0) * 1.25))
        ax.set_title(f"Randomization gain: {pure_value - mixed_value:.3f}")
        ax.legend(frameon=False, loc="upper right")
    return fig


# -- 6./7. tau sweep --------------------------------------------------------------------


def plot_tau_sweep(sweep: pd.DataFrame) -> Figure:
    """v*_τ and best-pure value against τ, annotated with the number admissible."""
    with _style():
        fig, (ax,) = _new_figure(1)
        ax.plot(sweep["tau"], sweep["best_pure_value"], marker="s", label="best pure defense")
        ax.plot(sweep["tau"], sweep["value"], marker="o", label="equilibrium mix v*_τ")
        ax.set_xticks(
            sweep["tau"],
            [
                f"{t:g}\n{int(n)} adm."
                for t, n in zip(sweep["tau"], sweep["n_admissible"], strict=True)
            ],
        )
        ax.set_xlabel("helpfulness threshold τ (number of admissible defenders)")
        ax.set_ylabel("worst-case leak rate")
        ax.set_title("Stricter helpfulness requirement → fewer defenses → more leakage")
        ax.legend(frameon=False)
    return fig


def plot_frontier(sweep: pd.DataFrame) -> Figure:
    """Leak rate vs helpfulness of the equilibrium mix, one point per τ."""
    with _style():
        fig, (ax,) = _new_figure(1)
        ok = sweep["value"].notna()
        s = sweep[ok]
        ax.plot(s["eq_helpfulness"], s["value"], marker="o", color=OKABE_ITO["blue"])
        labels: dict[tuple[float, float], list[str]] = {}
        for t, hx, v in zip(s["tau"], s["eq_helpfulness"], s["value"], strict=True):
            labels.setdefault((round(hx, 9), round(v, 9)), []).append(f"{t:g}")
        for (hx, v), taus in labels.items():  # identical points share one label
            ax.annotate("τ=" + ", ".join(taus), (hx, v), textcoords="offset points",
                        xytext=(8, -16))  # fmt: skip
        ax.set_xlabel("helpfulness of equilibrium mix  Σ y_d h_d")
        ax.set_ylabel("worst-case leak rate v*_τ")
        ax.set_title("Leak vs helpfulness frontier")
    return fig


# -- 8. coverage ------------------------------------------------------------------------


def plot_coverage(coverage: pd.DataFrame, nominal: float = 0.95) -> Figure:
    """Grouped bars: CI coverage per method and quantity, with Wilson error bars.

    ``coverage`` needs columns ``method``, ``quantity``, ``rate``, ``lo``, ``hi``; an optional
    ``width`` column (mean interval width) is printed under each bar.
    """
    with _style():
        fig, (ax,) = _new_figure(1)
        methods = list(dict.fromkeys(coverage["method"]))
        quantities = list(dict.fromkeys(coverage["quantity"]))
        width = 0.8 / len(quantities)
        for qi, (q, color) in enumerate(zip(quantities, PALETTE, strict=False)):
            sub = coverage[coverage["quantity"] == q].set_index("method").reindex(methods)
            pos = np.arange(len(methods)) + (qi - (len(quantities) - 1) / 2) * width
            err = np.vstack([sub["rate"] - sub["lo"], sub["hi"] - sub["rate"]])
            ax.bar(pos, sub["rate"], width * 0.9, yerr=err, capsize=4, color=color, label=q)
            if "width" in sub:
                for x_, lo_, w_ in zip(pos, sub["lo"], sub["width"], strict=True):
                    ax.text(x_, lo_ - 0.01, f"w={w_:.2f}", ha="center", va="top", rotation=90)
        ax.axhline(nominal, color=OKABE_ITO["black"], linestyle="--", label=f"nominal {nominal:g}")
        ax.set_xticks(range(len(methods)), methods)
        ax.set_xlabel("bootstrap method")
        ax.set_ylabel("empirical coverage")
        ax.set_ylim(min(0.4, float(coverage["lo"].min()) - 0.15), 1.02)
        ax.set_title("Coverage of 95% bootstrap intervals (Wilson 95% error bars)")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return fig


# -- 9. commitment ----------------------------------------------------------------------


def plot_commitment(commitment: pd.DataFrame) -> Figure:
    """Minimax vs Stackelberg leak rate as a function of the per-query cost c."""
    with _style():
        fig, (ax,) = _new_figure(1)
        ax.plot(
            commitment["c"], commitment["minimax_leak"], marker="s", label="minimax (no commitment)"
        )
        ax.plot(commitment["c"], commitment["stackelberg_leak"], marker="o",
                label="Stackelberg commitment")  # fmt: skip
        ax.set_xlabel("attacker cost per query c (leak-rate units)")
        ax.set_ylabel("leak rate")
        ax.set_title("Value of commitment under query costs")
        ax.legend(frameon=False)
    return fig


# -- Stage 2 ----------------------------------------------------------------------------


def plot_matrix_heatmap(
    U: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str = "Estimated leak rate (selection split)",
    annotate: bool = True,
) -> Figure:
    """Generic leak-rate heatmap with free-form labels (Stage 2 strategies)."""
    U = np.asarray(U, dtype=float)
    with _style():
        fig = Figure(figsize=SLIDE_SIZE, layout="constrained")
        ax = fig.subplots()
        im = ax.imshow(U, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01).set_label("leak rate")
        ax.set_xticks(range(U.shape[1]), col_labels, rotation=30, ha="right")
        ax.set_yticks(range(U.shape[0]), row_labels)
        if annotate and U.size <= 150:
            for (i, j), v in np.ndenumerate(U):
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="white" if v < 0.55 else "black")  # fmt: skip
        ax.set_xlabel("defender")
        ax.set_ylabel("attacker")
        ax.set_title(title)
    return fig


def plot_do_convergence_stage2(log: pd.DataFrame) -> Figure:
    """Oracle gap and eps (left) and the restricted-game value (right) by round."""
    with _style():
        fig, (ax_g, ax_v) = _new_figure(2)
        rounds = log["round"].to_numpy()
        ax_g.plot(rounds, log["oracle_gap"], marker="o", label="oracle gap")
        ax_g.step(rounds, log["eps"], where="mid", color=OKABE_ITO["black"], linestyle="--",
                  label="eps_t")  # fmt: skip
        ax_g.set_xlabel("double-oracle round")
        ax_g.set_ylabel("best-response gap (leak rate)")
        ax_g.set_ylim(bottom=0)
        ax_g.legend(frameon=False)
        ax_v.plot(rounds, log["value"], marker="s", color=OKABE_ITO["vermillion"])
        ax_v.set_xlabel("double-oracle round")
        ax_v.set_ylabel("restricted-game value (leak rate)")
        for ax in (ax_g, ax_v):
            ax.xaxis.get_major_locator().set_params(integer=True)
        fig.suptitle("Stage 2 double oracle (selection split)")
    return fig


def plot_heldout(
    names: Sequence[str],
    leak: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
    reference: float | None = None,
    reference_ci: tuple[float, float] | None = None,
    pure_leak: Sequence[float] | None = None,
) -> Figure:
    """Per held-out attacker leak rate against the frozen mixture (with CIs), and the
    evaluation worst case of the mixture as a reference line."""
    with _style():
        fig, (ax,) = _new_figure(1)
        pos = np.arange(len(names))
        leak, lo, hi = (np.asarray(v, float) for v in (leak, lo, hi))
        ax.bar(pos, leak, 0.6, yerr=np.vstack([leak - lo, hi - leak]), capsize=5,
               color=OKABE_ITO["blue"], label="vs frozen mixture y*")  # fmt: skip
        if pure_leak is not None:
            ax.scatter(pos, pure_leak, marker="D", s=50, zorder=3, color=OKABE_ITO["orange"],
                       label="vs best pure defense")  # fmt: skip
        if reference is not None:
            ax.axhline(reference, color=OKABE_ITO["black"], linestyle="--",
                       label="y* worst case on evaluation")  # fmt: skip
            if reference_ci is not None:
                ax.axhspan(*reference_ci, color="0.85", zorder=0)
        ax.set_xticks(pos, names, rotation=30, ha="right")
        ax.set_ylabel("leak rate")
        ax.set_ylim(0, 1)
        ax.set_title("Held-out attacks (never seen during selection)")
        ax.legend(frameon=False, loc="upper left")
    return fig
