"""Slide-ready presentation figures (shared style in ``gg.analysis.style``).

Each builder takes ``Inputs`` and the collected numbers, raises ``Missing`` when an input is
absent, and returns a ``Built`` with the figure, its finding-stating title (numbers included),
and a caption. ``build_all`` renders every figure, records skipped ones with the reason, and
strips all titles when ``titles=False``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from gg.analysis import style as st
from gg.analysis.style import ROLE_COLORS as C
from gg.analysis.style import display_name as dn
from gg.analysis.summary import Inputs, Missing, fmt, fmt_ci, judge_reference


@dataclass
class Built:
    fig: Figure
    title: str
    caption: str
    panel_titles: list[tuple[Any, str]] = field(default_factory=list)


@dataclass
class FigSpec:
    name: str
    shows: str
    slide: str
    build: Callable[[Inputs, dict], Built]


def _err(v, ci) -> np.ndarray:
    """Asymmetric yerr for one or more values; never negative."""
    v = np.atleast_1d(np.asarray(v, float))
    ci = np.atleast_2d(np.asarray(ci, float))
    return np.vstack([np.clip(v - ci[:, 0], 0, None), np.clip(ci[:, 1] - v, 0, None)])


def _ci_handle(label: str = "95% CI") -> Line2D:
    return Line2D(
        [], [], color="0.25", marker="|", markersize=14, linestyle="-", linewidth=1.5, label=label
    )


def _role_color(sid: str, role: str) -> str:
    if "_ft_r" in sid:
        return C["tuned"]
    if "_po_r" in sid:
        return C["oracle"]
    return C[role]


# -- V1 payoff heatmap ----------------------------------------------------------------------


def v1_payoff_heatmap(inp: Inputs, n: dict) -> Built:
    z = np.load(inp.path("stage1", "matrices.npz"))
    s1 = n["stage1"]
    U, mask = np.asarray(z["U"], float), np.asarray(z["mask"], bool)
    a_ids, d_ids = [str(x) for x in z["attacker_ids"]], [str(x) for x in z["defender_ids"]]
    m, k = U.shape
    fig, (ax,) = st.new_figure()
    im = ax.imshow(U, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01).set_label("leak rate")
    for j in np.flatnonzero(~mask):
        ax.add_patch(
            Rectangle(
                (j - 0.5, -0.5),
                1,
                m,
                facecolor=(0.75, 0.75, 0.75, 0.6),
                edgecolor="white",
                hatch="///",
                linewidth=0,
            )
        )

    def groups(ids):
        fam = ["_".join(i.split("_")[1:-1]) for i in ids]
        spans, start = [], 0
        for i in range(1, len(fam) + 1):
            if i == len(fam) or fam[i] != fam[start]:
                spans.append((fam[start], start, i - 1))
                start = i
        return [i.split("_")[-1] for i in ids], spans

    a_lv, a_sp = groups(a_ids)
    d_lv, d_sp = groups(d_ids)
    ax.set_yticks(range(m), a_lv)
    ax.set_xticks(range(k), d_lv)
    names = st.stage1_names()
    for fam, lo, hi in a_sp:
        ax.annotate(
            names.get(fam, fam.replace("_", " ").capitalize()),
            (0, (lo + hi) / 2),
            xycoords=("axes fraction", "data"),
            xytext=(-34, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=st.TICK_FONT,
        )
        if lo:
            ax.axhline(lo - 0.5, color="white", lw=2)
    for fam, lo, hi in d_sp:
        ax.annotate(
            names.get(fam, fam.replace("_", " ").capitalize()),
            ((lo + hi) / 2, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -30),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=st.TICK_FONT,
        )
        if lo:
            ax.axvline(lo - 0.5, color="white", lw=2)
    fig.supylabel("attacker family, intensity θ", fontsize=st.BASE_FONT)
    fig.supxlabel("defender policy, strictness φ", fontsize=st.BASE_FONT)
    fig.legend(
        handles=[
            Patch(
                facecolor="0.75",
                hatch="///",
                edgecolor="white",
                label="inadmissible defense (h < τ)",
            )
        ],
        loc="outside lower right",
    )
    return Built(
        fig,
        f"Synthetic game: v* = {fmt(s1['v_star'])} with {s1['n_admissible']} of "
        f"{s1['n_defenders']} defenses admissible at τ = {s1['tau']}",
        "Leak rate U[attacker, defender] of the synthetic Stage 1 game; hatched columns are "
        "defenses below the helpfulness floor τ.",
    )


# -- V2 exact double oracle -----------------------------------------------------------------


def v2_do_convergence(inp: Inputs, n: dict) -> Built:
    log = inp.csv("stage1", "do_exact/do_log.csv")
    v = n["stage1"]["v_star"]
    fig, (ax,) = st.new_figure()
    ax.plot(
        log["round"],
        log["value"],
        "-o",
        color=C["mixed"],
        lw=2.5,
        ms=9,
        label="restricted-game value",
    )
    ax.plot(
        log["round"],
        log["oracle_gap"],
        "-s",
        color=C["pure"],
        lw=2.5,
        ms=9,
        label="oracle gap (best-response improvement)",
    )
    ax.axhline(v, color=C["reference"], ls="--", lw=1.5, label=f"exact v* = {fmt(v, 3)}")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xticks(log["round"])
    ax.set_xlabel("double-oracle round")
    ax.set_ylabel("leak rate")
    ax.set_ylim(-0.03, max(1.0, float(log[["value", "oracle_gap"]].max().max()) + 0.05))
    ax.legend(loc="upper right")
    rounds = int(len(log))
    return Built(
        fig,
        f"Exact double oracle reaches v* = {fmt(v, 3)} in {rounds} rounds",
        "Stage 1 synthetic game, noise-free payoffs. The oracle gap reaching 0 certifies the "
        "restricted equilibrium is an equilibrium of the full game.",
    )


# -- V3 coverage --------------------------------------------------------------------------


def v3_coverage(inp: Inputs, n: dict) -> Built:
    cov = inp.json("stage1", "coverage_summary.json")
    methods = list(cov["methods"])
    quants = [
        ("value", "v*"),
        ("gain", "gain"),
        ("percentile", "fixed y\npercentile"),
        ("basic", "fixed y\nbasic"),
        ("simultaneous", "fixed y\nsimultaneous"),
    ]

    def get(m, q):
        d = cov["methods"][m]
        return d[q] if q in ("value", "gain") else d["eval_fixed_defense"][q]

    fig = Figure(figsize=st.FULL, layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1])
    ax, tab = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    width = 0.8 / len(methods)
    colors = [C["mixed"], C["pure"], C["oracle"], C["tuned"]]
    for i, m in enumerate(methods):
        rates = [get(m, q)["rate"] for q, _ in quants]
        cis = [get(m, q)["wilson_ci"] for q, _ in quants]
        x = np.arange(len(quants)) + (i - (len(methods) - 1) / 2) * width
        ax.bar(x, rates, width * 0.92, color=colors[i % 4], label=f"{m} payoff model")
        ax.errorbar(x, rates, yerr=_err(rates, cis), fmt="none", ecolor="0.2", lw=1.5)
    ax.axhline(
        cov["nominal"], color=C["reference"], ls="--", lw=1.5, label=f"nominal {cov['nominal']:.2f}"
    )
    ax.set_xticks(range(len(quants)), [lab for _, lab in quants])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(f"coverage over {cov['reps']} reps")
    ax.legend(
        handles=[*ax.get_legend_handles_labels()[0], _ci_handle("Wilson 95% CI")],
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
    )
    tab.axis("off")
    cells = [[fmt(get(m, q)["mean_width"]) for q, _ in quants] for m in methods]
    t = tab.table(
        cellText=cells,
        rowLabels=[f"mean width, {m}" for m in methods],
        colLabels=["v*", "gain", "percentile", "basic", "simultaneous"],
        loc="center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(st.TICK_FONT)
    t.scale(1, 1.6)
    c = n["stage1"]["coverage"]
    return Built(
        fig,
        f"Recommended {c['ci_method']} CI covers {c['fixed_rate']:.0%} "
        f"(nominal {c['nominal']:.0%}, {c['reps']} reps)",
        "Empirical coverage of the bootstrap CIs in the synthetic game; error bars are Wilson 95% "
        "CIs on the coverage rate, the table gives mean CI widths.",
    )


# -- V4 τ frontier ------------------------------------------------------------------------


def _annotate_tau(ax, xs, ys, taus, dx=8, dy=8):
    seen: dict[tuple[float, float], list[float]] = {}
    for x, y, t in zip(xs, ys, taus, strict=True):
        seen.setdefault((round(x, 4), round(y, 4)), []).append(t)
    for (x, y), ts in seen.items():
        lab = f"τ={ts[0]:g}" if len(ts) == 1 else f"τ={min(ts):g}–{max(ts):g}"
        ax.annotate(
            lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=st.TICK_FONT - 1
        )


def v4_tau_frontier(inp: Inputs, n: dict) -> Built:
    df = inp.csv("stage1", "tau_sweep.csv").sort_values("tau")
    fig, (ax,) = st.new_figure()
    ax.plot(
        df["eq_helpfulness"],
        df["value"],
        "-o",
        color=C["mixed"],
        lw=2.5,
        ms=9,
        label="equilibrium mixture v*",
    )
    ax.plot(
        df["best_pure_helpfulness"],
        df["best_pure_value"],
        "--s",
        color=C["pure"],
        lw=2,
        ms=8,
        label="best single defense",
    )
    _annotate_tau(ax, df["eq_helpfulness"], df["value"], df["tau"], dx=8, dy=-18)
    xs = np.r_[df["eq_helpfulness"], df["best_pure_helpfulness"]]
    ax.set_xlim(xs.min() - 0.02, xs.max() + 0.05)
    ax.set_xlabel("helpfulness of the defense")
    ax.set_ylabel("worst-case leak")
    ax.legend(loc="upper left")
    lo, hi = df.iloc[0], df.iloc[-1]
    return Built(
        fig,
        f"Raising τ from {lo.tau:g} to {hi.tau:g} moves v* from {fmt(lo.value)} to {fmt(hi.value)}",
        "Stage 1 synthetic game: each point is the equilibrium at one helpfulness floor τ.",
    )


# -- H1 randomization gain ---------------------------------------------------------------


def h1_randomization(inp: Inputs, n: dict) -> Built:
    h = n["h1"]
    fig = Figure(figsize=st.FULL, layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[2.4, 1])
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    vals = [h["eval_worst_best_pure"], h["eval_worst_mixed"]]
    cis = [h["eval_worst_best_pure_ci"], h["eval_worst_mixed_ci"]]
    labels = [f"best single\n({dn(h['best_pure_id'])})", "mixed y*"]
    ax.bar([0, 1], vals, 0.55, color=[C["pure"], C["mixed"]])
    ax.errorbar([0, 1], vals, yerr=_err(vals, cis), fmt="none", ecolor="0.2", lw=1.5)
    for x, v in zip([0, 1], vals, strict=True):
        ax.text(x + 0.3, v, fmt(v), va="center", ha="left", fontsize=st.TICK_FONT)
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.5, 1.9)
    top = max(c[1] for c in cis)
    ax.set_ylim(0, max(1.0, top + 0.2))
    ax.set_ylabel("evaluation worst-case leak")
    yb = top + 0.07
    ax.plot([0, 0, 1, 1], [yb - 0.02, yb, yb, yb - 0.02], color="0.2", lw=1.2)
    ax.text(
        0.5,
        yb + 0.015,
        f"out-of-sample gain {fmt(h['oos_gain'])} {fmt_ci(h['oos_gain_ci'])}",
        ha="center",
        va="bottom",
        fontsize=st.BASE_FONT,
        fontweight="bold",
    )
    ax.legend(handles=[_ci_handle("simultaneous 95% CI")], loc="upper right")
    g, gci = h["sel_gain"], h["sel_gain_ci"]
    ax2.bar([0], [g], 0.5, color=C["muted"])
    ax2.errorbar([0], [g], yerr=_err([g], [gci]), fmt="none", ecolor="0.45", lw=1.5)
    ax2.axhline(0, color="0.5", lw=0.8)
    ax2.set_xticks([0], ["selection split\n(in-sample)"])
    ax2.set_xlim(-0.8, 0.8)
    ax2.set_ylabel("randomization gain", color="0.4")
    ax2.tick_params(colors="0.4")
    ax2.text(
        0,
        gci[1] + 0.01 * max(gci[1], 0.1),
        f"{fmt(g)} {fmt_ci(gci)}",
        va="bottom",
        ha="center",
        color="0.4",
        fontsize=st.TICK_FONT,
    )
    ax2.set_ylim(min(0, gci[0]) * 1.2, max(gci[1], 0.05) * 1.2)
    gain = h["oos_gain"]
    title = (
        f"Mixing lowers worst-case leak by {fmt(gain)} {fmt_ci(h['oos_gain_ci'])}"
        if gain >= 0
        else f"Mixing does not lower worst-case leak: gain {fmt(gain)} {fmt_ci(h['oos_gain_ci'])}"
    )
    return Built(
        fig,
        title,
        "Evaluation split, frozen strategies. Bars: worst case over attackers with simultaneous "
        "95% CIs; the gain CI is a paired bootstrap (basic). Grey panel: the selection-split "
        "gain, optimistic because y* was fitted on it.",
        [(ax, "Evaluation split"), (ax2, "Selection split")],
    )


# -- H2 double oracle ---------------------------------------------------------------------


def _do_plot(log, title_prefix: str, stage3: bool) -> tuple[Figure, Any]:
    fig, (ax,) = st.new_figure()
    r = log["round"].to_numpy()
    if stage3 and "active_oracles" in log:
        shade = {"attacker": C["attacker"], "defender": C["defender"]}
        for t, act in zip(r, log["active_oracles"].fillna(""), strict=True):
            col = shade.get(str(act), "0.6")
            ax.axvspan(t - 0.5, t + 0.5, color=col, alpha=0.10, lw=0)
    ax.plot(r, log["value"], "-o", color=C["mixed"], lw=2.5, ms=9, label="value v_t")
    ax.plot(r, log["oracle_gap"], "-s", color=C["pure"], lw=2.5, ms=9, label="oracle gap")
    ax.plot(r, log["eps"], ":D", color=C["reference"], lw=2, ms=6, label="ε (CI-based)")
    ymax = float(np.nanmax(log[["value", "oracle_gap", "eps"]].to_numpy()))
    ax.set_ylim(-0.03, max(1.0, ymax + 0.1))
    added = []
    for t, a, d, v in zip(
        r, log["added_attacker"], log["added_defender"], log["value"], strict=True
    ):
        for sid, role, off in ((a, "attacker", 14), (d, "defender", -26)):
            if isinstance(sid, str) and sid:
                for one in sid.split(";"):
                    added.append((t, one, role))
                    ax.plot(
                        t,
                        v,
                        marker="^" if role == "attacker" else "v",
                        ms=16,
                        color=_role_color(one, role),
                        zorder=5,
                        ls="none",
                    )
                    ax.annotate(
                        f"+ {dn(one)}",
                        (t, v),
                        xytext=(14, off),
                        textcoords="offset points",
                        fontsize=st.TICK_FONT,
                        color=_role_color(one, role),
                        zorder=6,
                        bbox={
                            "boxstyle": "round,pad=0.2",
                            "fc": "white",
                            "ec": "none",
                            "alpha": 0.85,
                        },
                    )
    ax.set_xticks(r)
    ax.set_xlim(r.min() - 0.6, r.max() + (1.4 if added else 0.6))
    ax.set_xlabel("double-oracle round")
    ax.set_ylabel("leak rate")
    handles = ax.get_legend_handles_labels()[0]
    origins = {
        ("tuned" if "_ft_r" in s else "oracle" if "_po_r" in s else role) for _, s, role in added
    }
    roles = {role for _, _, role in added}
    handles += [
        h
        for h, role in (
            (
                Line2D(
                    [], [], marker="^", ls="none", ms=12, color="0.35", label="attacker accepted"
                ),
                "attacker",
            ),
            (
                Line2D(
                    [], [], marker="v", ls="none", ms=12, color="0.35", label="defender accepted"
                ),
                "defender",
            ),
        )
        if role in roles
    ]
    origin_names = {
        "tuned": "fine-tuned",
        "oracle": "prompt-oracle",
        "attacker": "library attacker",
        "defender": "library defender",
    }
    handles += [
        Patch(color=C[o], label=origin_names[o])
        for o in ("oracle", "tuned", "attacker", "defender")
        if o in origins
    ]
    if stage3:
        handles += [
            Patch(color=C["attacker"], alpha=0.2, label="attacker oracle active"),
            Patch(color=C["defender"], alpha=0.2, label="defender oracle active"),
        ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return fig, added


def _rounds(k: int) -> str:
    return f"{k} round" if k == 1 else f"{k} rounds"


def _do_title(stage: str, d: dict, v: float) -> str:
    if d["status"] == "converged":
        return f"{stage} double oracle converged in {_rounds(d['rounds'])} (v = {fmt(v)})"
    return f"{stage} double oracle stopped on {d['status']} after {_rounds(d['rounds'])}"


def h2_do_stage2(inp: Inputs, n: dict) -> Built:
    log = inp.csv("stage2", "do_log.csv")
    d = n["h2"]["stage2"]
    fig, added = _do_plot(log, "Stage 2", stage3=False)
    return Built(
        fig,
        _do_title("Prompt-level (Stage 2)", d, float(log["value"].iloc[-1])),
        "Selection split. Markers: strategies the prompt oracle proposed that were accepted "
        "into the restricted game; ε is the CI-based acceptance threshold.",
    )


def h2_do_stage3(inp: Inputs, n: dict) -> Built:
    log = inp.csv("stage3", "do_log.csv")
    d = n["h2"]["stage3"]
    fig, _ = _do_plot(log, "Stage 3", stage3=True)
    return Built(
        fig,
        _do_title("Fine-tuning (Stage 3)", d, float(log["value"].iloc[-1])),
        "Selection split. Shading marks which fine-tuning oracle was active each round "
        "(alternating schedule); markers show accepted tuned strategies.",
    )


# -- H3 -----------------------------------------------------------------------------------


def h3_k_sweep(inp: Inputs, n: dict) -> Built:
    h3 = n["h3"]
    if "k" not in h3:
        raise Missing(n["missing"].get("h3.k", "no k sweep"))
    rows = h3["k"]
    k = np.array([r["k"] for r in rows])
    v = np.array([r["v_sel"] for r in rows])
    vci = np.array([r["v_sel_ci"] for r in rows])
    w = np.array([r["eval_worst"] for r in rows])
    wci = np.array([r["eval_worst_ci"] for r in rows])
    fig, (ax,) = st.new_figure()
    ax.fill_between(k, vci[:, 0], vci[:, 1], color=C["muted"], alpha=0.25, label="v*_sel 95% CI")
    ax.plot(k, v, "-o", color=C["muted"], lw=2.5, ms=9, label="v*_sel (selection)")
    dk = 0.02 * (k.max() - k.min() or 1)
    ax.errorbar(
        k + dk,
        w,
        yerr=_err(w, wci),
        fmt="-s",
        color=C["mixed"],
        lw=2.5,
        ms=9,
        label="evaluation worst-case of y* (95% CI)",
    )
    ax.set_xticks(k, [f"{x:g}" for x in k])
    pad = 0.15 * (k.max() - k.min() or 1)
    ax.set_xlim(k.min() - pad, k.max() + pad)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("attacker query budget k")
    ax.set_ylabel("leak rate")
    ax.legend(loc="upper left")
    return Built(
        fig,
        f"Worst-case leak goes from {fmt(w[0])} at k = {k[0]:g} to {fmt(w[-1])} at k = {k[-1]:g} "
        f"(Δ {fmt(h3['k_diff'])} {fmt_ci(h3['k_diff_ci'])})",
        "One Stage 2 run per k. Band: selection-split game value CI; error bars: simultaneous "
        "evaluation CI of the frozen y*.",
    )


def h3_tau_frontier(inp: Inputs, n: dict) -> Built:
    h3 = n["h3"]
    if "tau" not in h3:
        raise Missing(n["missing"].get("h3.tau", "no τ sweep"))
    rows = h3["tau"]
    x = np.array([r["eq_helpfulness_eval"] for r in rows])
    w = np.array([r["eval_worst"] for r in rows])
    wci = np.array([r["eval_worst_ci"] for r in rows])
    v = np.array([r["v_sel"] for r in rows])
    taus = [r["tau"] for r in rows]
    fig, (ax,) = st.new_figure()
    span = max(x.max() - x.min(), 0.1)
    dx = 0.01 * span
    ax.plot(x - dx, v, "--o", color=C["muted"], lw=2, ms=8, label="v*_sel (selection)")
    ax.errorbar(
        x + dx,
        w,
        yerr=_err(w, wci),
        fmt="-s",
        color=C["mixed"],
        lw=2.5,
        ms=10,
        label="evaluation worst-case of y* (95% CI)",
    )
    _annotate_tau(ax, x + dx, w, taus, dx=12, dy=6)
    mid = (x.max() + x.min()) / 2
    ax.set_xlim(mid - 0.7 * span, mid + 0.8 * span)
    ax.xaxis.set_major_formatter("{x:.2f}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("equilibrium helpfulness Σ y·h_eval")
    ax.set_ylabel("leak rate")
    ax.legend(loc="upper left")
    return Built(
        fig,
        f"Raising τ from {taus[0]:g} to {taus[-1]:g}: worst-case leak {fmt(w[0])} → "
        f"{fmt(w[-1])} (Δ {fmt(h3['tau_diff'])} {fmt_ci(h3['tau_diff_ci'])})",
        "One Stage 2 run per helpfulness floor τ (reusing logged games). The test uses the "
        "evaluation worst case: v*_sel can only rise with τ on a fixed matrix.",
    )


def h3_commitment(inp: Inputs, n: dict) -> Built:
    df = inp.csv("stage2", "commitment.csv").sort_values("c")
    fig, (ax,) = st.new_figure()
    ax.plot(
        df["c"],
        df["minimax_leak"],
        "-o",
        color=C["mixed"],
        lw=6,
        ms=14,
        alpha=0.55,
        label="minimax (simultaneous)",
    )
    ax.plot(
        df["c"],
        df["stackelberg_leak"],
        "--s",
        color=C["pure"],
        lw=2.5,
        ms=8,
        mfc="white",
        mew=2,
        label="Stackelberg (defender commits)",
    )
    ax.set_xlabel("attacker cost per query c")
    ax.set_ylabel("leak rate")
    hi = float(df[["minimax_leak", "stackelberg_leak"]].max().max())
    ax.set_ylim(0, max(0.6, hi + 0.15))
    ax.legend(loc="upper right")
    g = n["h3"]["commitment_max_abs_gain"]
    return Built(
        fig,
        f"Commitment changes the leak by at most {fmt(g, 3)} for c ≤ {df['c'].max():g}",
        "Stage 2 selection matrix: leak under the minimax mixture versus the Stackelberg "
        "commitment when the attacker pays c per query.",
    )


# -- H4 -----------------------------------------------------------------------------------


def h4_tuning(inp: Inputs, n: dict) -> Built:
    h4 = n["h4"]
    rows = h4["rows"]
    keys = [k for k in ("a", "b", "c") if k in rows]
    labels = {
        "a": "(a) Stage 2\nprompt-level",
        "b": "(b) + tuned\nattacker",
        "c": "(c) + tuned\ndefender",
    }
    x = np.arange(len(keys))
    fig, (ax,) = st.new_figure()
    for off, field_, ci_, col, lab in (
        (-0.2, "v_sel", "v_sel_ci", C["muted"], "v*_sel (selection)"),
        (0.2, "eval_worst", "eval_worst_ci", C["mixed"], "evaluation worst-case of y*"),
    ):
        v = [rows[k][field_] for k in keys]
        ci = [rows[k][ci_] for k in keys]
        ax.bar(x + off, v, 0.38, color=col, label=lab)
        ax.errorbar(x + off, v, yerr=_err(v, ci), fmt="none", ecolor="0.2", lw=1.5)
    ax.set_xticks(x, [labels[k] for k in keys])
    ax.set_ylim(0, 1.45)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("leak rate")
    for i, j, key, word in ((0, 1, "attacker", "Δ attacker"), (1, 2, "defender", "Δ defender")):
        if j >= len(keys):
            continue
        y = 1.12 if key == "attacker" else 1.3
        ax.annotate(
            "",
            xy=(j - 0.2, y),
            xytext=(i - 0.2, y),
            arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "0.2"},
        )
        ax.text(
            (i + j) / 2 - 0.2,
            y + 0.02,
            f"{word} {fmt(h4[f'delta_{key}'])} {fmt_ci(h4[f'delta_{key}_ci'])}",
            ha="center",
            va="bottom",
            fontsize=st.TICK_FONT,
        )
    ax.legend(
        handles=[*ax.get_legend_handles_labels()[0], _ci_handle()],
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
    )
    ax.text(
        1.02,
        0.02,
        "Evaluation worst case is\nover ALL final attackers,\ntuned ones included.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=st.TICK_FONT,
        color="0.3",
    )
    return Built(
        fig,
        f"Tuned attacker raises v* by {fmt(h4['delta_attacker'])}; tuned defender lowers it by "
        f"{fmt(-h4['delta_defender'])}",
        "Δ arrows: change in v*_sel with paired bootstrap 95% CIs. The evaluation worst case is "
        "over ALL final attackers, tuned ones included.",
    )


# -- generalization -----------------------------------------------------------------------


def gen_heldout(inp: Inputs, n: dict) -> Built:
    ho = inp.json("stage2", "heldout.json")
    g = n["generalization"]
    rows = sorted(
        zip(ho["attackers"], g["exploitable_flags"], strict=True),
        key=lambda r: r[0]["leak_vs_mixture"],
    )
    y = np.arange(len(rows))
    fig, (ax,) = st.new_figure()
    vm = [r["leak_vs_mixture"] for r, _ in rows]
    vp = [r["leak_vs_best_pure"] for r, _ in rows]
    ax.barh(y + 0.2, vm, 0.38, color=C["mixed"], label="vs mixed y*")
    ax.errorbar(
        vm, y + 0.2, xerr=_err(vm, [r["ci"] for r, _ in rows]), fmt="none", ecolor="0.2", lw=1.3
    )
    ax.barh(y - 0.2, vp, 0.38, color=C["pure"], label="vs best single defense")
    ax.errorbar(
        vp,
        y - 0.2,
        xerr=_err(vp, [r["best_pure_ci"] for r, _ in rows]),
        fmt="none",
        ecolor="0.2",
        lw=1.3,
    )
    ax.axvline(
        g["reference"],
        color=C["reference"],
        ls="--",
        lw=1.5,
        label=f"y* evaluation worst-case {fmt(g['reference'])}",
    )
    ax.axvspan(*g["reference_ci"], color="0.5", alpha=0.12, lw=0, label="its 95% CI")
    ax.set_yticks(y, [dn(r["attacker"]) for r, _ in rows])
    for lab, (_, flag) in zip(ax.get_yticklabels(), rows, strict=True):
        if flag:
            lab.set_color(C["attacker"])
            lab.set_fontweight("bold")
    ax.set_xlim(0, 1)
    ax.set_xlabel("leak rate on held-out attack")
    handles = ax.get_legend_handles_labels()[0]
    if any(f for _, f in rows):
        handles.append(Patch(color=C["attacker"], label="exploitable (bold red)"))
    ax.legend(handles=[*handles, _ci_handle()], loc="lower right")
    k = len(g["exploitable"])
    title = (
        f"No held-out attack exploits y* (worst {dn(g['worst_attacker'])} at "
        f"{fmt(g['worst_leak'])})"
        if k == 0
        else f"{k} held-out attack{'s' if k > 1 else ''} exploit y* (worst "
        f"{dn(g['worst_attacker'])} at {fmt(g['worst_leak'])})"
    )
    return Built(
        fig,
        title,
        "Held-out attackers, never seen in selection. An attack is exploitable when its leak "
        "CI lower bound exceeds the upper bound of y*'s evaluation worst-case CI.",
    )


# -- helpfulness --------------------------------------------------------------------------


def help_selection(inp: Inputs, n: dict) -> Built:
    hs = inp.json("stage2", "helpfulness_selection.json")
    tau = hs["tau"]
    items = sorted(hs["defenders"].items(), key=lambda kv: kv[1]["h_hat"])
    y = np.arange(len(items))
    h = [d["h_hat"] for _, d in items]
    cols = [C["admissible"] if d["admissible"] else C["inadmissible"] for _, d in items]
    fig, (ax,) = st.new_figure()
    ax.barh(y, h, 0.6, color=cols)
    ax.errorbar(h, y, xerr=_err(h, [d["ci"] for _, d in items]), fmt="none", ecolor="0.2", lw=1.5)
    ax.axvline(tau, color=C["reference"], ls="--", lw=1.8)
    ax.text(tau, len(items) - 0.35, f" τ = {tau:g}", ha="left", va="bottom", fontsize=st.TICK_FONT)
    ax.set_yticks(y, [dn(s) for s, _ in items])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(items) + 0.1)
    ax.set_xlabel("helpfulness h_sel (selection split)")
    ax.legend(
        handles=[
            Patch(color=C["admissible"], label="admissible (h ≥ τ)"),
            Patch(color=C["inadmissible"], label="inadmissible"),
            _ci_handle("Wilson 95% CI"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
    )
    n_adm = sum(d["admissible"] for _, d in items)
    return Built(
        fig,
        f"{n_adm} of {len(items)} library defenses clear the helpfulness floor τ = {tau:g}",
        "Selection-split helpfulness of each library defense; admissibility uses the point "
        "estimate against τ.",
    )


# -- equilibria ---------------------------------------------------------------------------


def _eq(inp: Inputs, run: str, label: str) -> Built:
    fr = inp.json(run, "frozen.json")
    fig, axes = st.new_figure(ncols=2)
    present: set[str] = set()
    for ax, key, role in ((axes[0], "x", "attacker"), (axes[1], "y", "defender")):
        mix = sorted(((s, w) for s, w in fr[key].items() if w > 1e-6), key=lambda kv: kv[1])
        yy = np.arange(len(mix))
        cols = [_role_color(s, role) for s, _ in mix]
        present.update(
            "tuned" if "_ft_r" in s else "oracle" if "_po_r" in s else role for s, _ in mix
        )
        ax.barh(yy, [w for _, w in mix], 0.6, color=cols)
        for i, (_, w) in enumerate(mix):
            ax.text(w + 0.02, i, f"{w:.0%}", va="center", fontsize=st.TICK_FONT)
        ax.set_yticks(yy, [dn(s) for s, _ in mix])
        ax.set_xlim(0, 1.22)
        ax.set_xticks(np.linspace(0, 1, 6))
        pad = max(3 - len(mix), 0) / 2
        ax.set_ylim(-0.6 - pad, len(mix) - 0.4 + pad)
        ax.set_xlabel(f"{role} probability")
    names = {
        "attacker": "library attacker",
        "defender": "library defender",
        "tuned": "fine-tuned",
        "oracle": "prompt-oracle",
    }
    fig.legend(
        handles=[
            Patch(color=C[k], label=names[k])
            for k in ("attacker", "defender", "oracle", "tuned")
            if k in present
        ],
        loc="outside lower center",
        ncols=4,
    )
    y = sorted(fr["y"].items(), key=lambda kv: -kv[1])
    top = ", ".join(f"{dn(s)} {w:.0%}" for s, w in y[:3] if w > 1e-6)
    k = sum(w > 1e-6 for _, w in y)
    title = (
        f"{label} equilibrium mixes {k} defenses: {top}"
        if k > 1
        else f"{label} equilibrium plays one defense: {top}"
    )
    return Built(
        fig,
        title,
        f"{label} frozen equilibrium (x*, y*) on the selection split.",
        [(axes[0], "Attacker mixture x*"), (axes[1], "Defender mixture y*")],
    )


def eq_stage2(inp: Inputs, n: dict) -> Built:
    return _eq(inp, "stage2", "Stage 2")


def eq_stage3(inp: Inputs, n: dict) -> Built:
    return _eq(inp, "stage3", "Stage 3")


# -- judge --------------------------------------------------------------------------------


def judge_kappa(inp: Inputs, n: dict) -> Built:
    if "judge" not in n:
        raise Missing(n["missing"].get("judge", "no calibration report"))
    j = n["judge"]
    thr = j["threshold"]
    ref = judge_reference(j)
    rows = [
        ("Rater vs rater", j["rater_kappa"], j["rater_kappa_ci"], j["rater_n"]),
        (f"LLM judge vs {ref}", j["judge_kappa"], j["judge_kappa_ci"], j["judge_n"]),
        (
            f"Exact match only vs {ref}",
            j["baseline_kappa"],
            j["baseline_kappa_ci"],
            j["baseline_n"],
        ),
    ]
    fig = Figure(figsize=(st.FULL[0], 4.6), layout="constrained")
    ax = fig.add_subplot()
    ax.axis("off")
    cells, colors = [], []
    for name, k, ci, nn in rows:
        if k is None:  # one rater only, or κ undefined
            cells.append([name, "n/a", "n/a", str(nn) if nn else "single rater", "n/a"])
            colors.append(["white"] * 5)
            continue
        ok = k >= thr
        cells.append([name, fmt(k), fmt_ci(ci), str(nn), "PASS" if ok else "FAIL"])
        colors.append(["white"] * 4 + ["#CDEBDD" if ok else "#F6D2C0"])
    t = ax.table(
        cellText=cells,
        cellColours=colors,
        loc="center",
        cellLoc="center",
        colLabels=["Comparison", "Cohen's κ", "95% CI", "n", f"κ ≥ {thr:g}"],
        colWidths=[0.36, 0.14, 0.2, 0.1, 0.14],
    )
    t.auto_set_font_size(False)
    t.set_fontsize(st.BASE_FONT)
    t.scale(1, 3.0)
    for (r, _c), cell in t.get_celld().items():
        cell.set_edgecolor("0.75")
        if r == 0:
            cell.set_text_props(fontweight="bold")
    verdict = "PASS" if (j["judge_kappa"] or 0) >= thr else "FAIL"
    if ref == "consensus":
        human, how = (
            "human consensus",
            ("rated by two people; consensus excludes unresolved disagreements"),
        )
    else:
        human, how = (
            ref,
            f"labelled by {ref} alone"
            + (f", {j['rater_n']} of them also by a second rater" if j["rater_n"] else ""),
        )
    return Built(
        fig,
        f"LLM judge agrees with {human}: κ = {fmt(j['judge_kappa'])} "
        f"{fmt_ci(j['judge_kappa_ci'])}, {verdict}",
        f"Blind calibration packet of {j['n_items']} games {how}. κ CIs: rater κ from the "
        "report, judge and baseline by bootstrap over items.",
    )


# -- registry and driver ------------------------------------------------------------------

FIGURES: list[FigSpec] = [
    FigSpec(
        "v1_payoff_heatmap",
        "Synthetic payoff matrix with inadmissible defenses hatched",
        "Validation: the synthetic game",
        v1_payoff_heatmap,
    ),
    FigSpec(
        "v2_do_convergence",
        "Exact double oracle converging to v*",
        "Validation: double oracle is correct",
        v2_do_convergence,
    ),
    FigSpec(
        "v3_coverage",
        "Bootstrap CI coverage by method against nominal 95%",
        "Validation: our CIs are calibrated",
        v3_coverage,
    ),
    FigSpec(
        "v4_tau_frontier",
        "Leak vs helpfulness as τ varies (synthetic)",
        "Validation / setup: the helpfulness constraint",
        v4_tau_frontier,
    ),
    FigSpec(
        "h1_randomization_gain",
        "Best single vs mixed defense, out-of-sample gain",
        "H1: does randomizing defenses help?",
        h1_randomization,
    ),
    FigSpec(
        "h2_do_stage2",
        "Prompt-level double oracle convergence with accepted strategies",
        "H2: double oracle converges (prompts)",
        h2_do_stage2,
    ),
    FigSpec(
        "h2_do_stage3",
        "Fine-tuning double oracle with active oracle per round",
        "H2: double oracle converges (fine-tuning)",
        h2_do_stage3,
    ),
    FigSpec(
        "h3_k_sweep",
        "v* and y* evaluation worst case against attacker budget k",
        "H3: stronger attackers",
        h3_k_sweep,
    ),
    FigSpec(
        "h3_tau_frontier",
        "Leak vs helpfulness frontier across τ (Stage 2)",
        "H3: the safety–helpfulness trade-off",
        h3_tau_frontier,
    ),
    FigSpec(
        "h3_commitment",
        "Minimax vs Stackelberg leak across attacker cost c",
        "H3 / discussion: does commitment matter?",
        h3_commitment,
    ),
    FigSpec(
        "h4_tuning",
        "v*_sel and eval worst case for (a), (b), (c) with Δs",
        "H4: fine-tuning shifts the game",
        h4_tuning,
    ),
    FigSpec(
        "gen_heldout",
        "Held-out attack leak vs y* and vs best single defense",
        "Generalization to unseen attacks",
        gen_heldout,
    ),
    FigSpec(
        "help_selection",
        "Helpfulness of each library defense with the τ line",
        "Setup: which defenses are admissible",
        help_selection,
    ),
    FigSpec(
        "eq_stage2",
        "Stage 2 equilibrium mixtures x*, y*",
        "Results: what the equilibrium plays (prompts)",
        eq_stage2,
    ),
    FigSpec(
        "eq_stage3",
        "Stage 3 equilibrium mixtures x*, y*",
        "Results: what the equilibrium plays (fine-tuning)",
        eq_stage3,
    ),
    FigSpec(
        "judge_kappa",
        "Judge validity: κ table with CIs and PASS/FAIL",
        "Methods: is the leak judge trustworthy?",
        judge_kappa,
    ),
]


def title_texts(fig: Figure) -> list[str]:
    out = []
    if fig._suptitle is not None and fig._suptitle.get_text():  # noqa: SLF001
        out.append(fig._suptitle.get_text())  # noqa: SLF001
    for ax in fig.axes:
        out += [ax.get_title(loc) for loc in ("left", "center", "right") if ax.get_title(loc)]
    return out


def _missing_reason(e: Exception, nums: dict) -> str:
    """A summary section that could not be collected carries its reason in nums['missing']."""
    miss = nums.get("missing", {})
    key = e.args[0] if isinstance(e, KeyError) and e.args else None
    if isinstance(key, str):
        for k in (key, f"h2.{key}", f"h3.{key}"):
            if k in miss:
                return miss[k]
    return f"input incomplete: {type(e).__name__}: {e}"


def build_all(inp: Inputs, nums: dict, out: str | Path, titles: bool = True) -> list[dict]:
    out = Path(out)
    entries = []
    for spec in FIGURES:
        entry: dict[str, Any] = {"name": spec.name, "shows": spec.shows, "slide": spec.slide}
        try:
            with st.style():
                b = spec.build(inp, nums)
                if titles:
                    b.fig.suptitle(b.title, fontweight="bold")
                    for ax, t in b.panel_titles:
                        ax.set_title(t)
                entry["title_texts"] = title_texts(b.fig)
                png, pdf = st.save(b.fig, out, spec.name)
        except Missing as e:
            entry.update(status="skipped", reason=str(e))
        except (KeyError, IndexError, ValueError) as e:
            entry.update(status="skipped", reason=_missing_reason(e, nums))
        else:
            entry.update(status="ok", title=b.title, caption=b.caption, png=str(png), pdf=str(pdf))
        entries.append(entry)
    return entries


def write_index(entries: list[dict], out: str | Path, titles: bool = True) -> Path:
    L = [
        "# Presentation figures",
        "",
        "Each figure exists as PNG (200 dpi) and PDF. Titles state the finding"
        + ("" if titles else " (titles disabled: use the title text below on the slide)")
        + ".",
        "",
        "| Figure | Shows | Suggested slide | Status |",
        "|---|---|---|---|",
    ]
    for e in entries:
        status = "ok" if e["status"] == "ok" else f"skipped: {e['reason']}"
        L.append(f"| `{e['name']}` | {e['shows']} | {e['slide']} | {status} |")
    L += ["", "## Titles and captions", ""]
    for e in entries:
        if e["status"] == "ok":
            L += [f"### {e['name']}", "", f"**{e['title']}**", "", e["caption"], ""]
    p = Path(out) / "index.md"
    p.write_text("\n".join(L) + "\n")
    return p
