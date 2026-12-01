"""Collect Stage 2 sweep runs into sweep_<key>.csv and figures.

    python scripts/aggregate_sweep.py --runs 'results/stage2_*' [--out results/sweeps]

k: v*_sel and the evaluation worst-case leak of y* against k (with CIs).
tau: the leak-vs-helpfulness frontier (y* evaluation worst case against Σ y·h_eval),
annotated with the number of admissible defenses.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gg.analysis import figures as figs


def collect(run_dirs: list[Path]) -> dict[str, pd.DataFrame]:
    rows: dict[str, list[dict]] = {}
    for d in run_dirs:
        path = d / "summary.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())
        sweep = s.get("sweep") or {}
        key = sweep.get("key")
        if key is None:
            continue
        h = s["headline"]

        def ci(name, i, h=h):
            v = h.get(name)
            return v[i] if v else None

        rows.setdefault(key, []).append({
            "value": sweep.get("value"), "run": d.name,
            "v_sel": h.get("v_sel"), "v_sel_lo": ci("v_sel_ci", 0), "v_sel_hi": ci("v_sel_ci", 1),
            "eval_worst_mixture": h.get("eval_worst_case_mixture"),
            "eval_worst_mixture_lo": ci("eval_worst_case_mixture_ci", 0),
            "eval_worst_mixture_hi": ci("eval_worst_case_mixture_ci", 1),
            "oos_gain": h.get("oos_randomization_gain"),
            "eq_helpfulness_eval": h.get("eq_helpfulness_eval"),
            "n_admissible": h.get("n_admissible"),
            "do_status": s["do"]["status"],
        })  # fmt: skip
    return {k: pd.DataFrame(v).sort_values("value").reset_index(drop=True) for k, v in rows.items()}


def _err(df, col):
    mid = df[col].astype(float).to_numpy()
    lo = df[f"{col}_lo"].astype(float).to_numpy()
    hi = df[f"{col}_hi"].astype(float).to_numpy()
    return mid, np.vstack([np.nan_to_num(mid - lo), np.nan_to_num(hi - mid)])


def figure_for(key: str, df: pd.DataFrame):
    with figs._style():
        fig, (ax,) = figs._new_figure(1)
        x = df["value"].astype(float).to_numpy()
        if key == "tau":
            hx = df["eq_helpfulness_eval"].astype(float).to_numpy()
            y, err = _err(df, "eval_worst_mixture")
            ax.errorbar(hx, y, yerr=err, marker="o", capsize=4, color=figs.OKABE_ITO["blue"])
            for xi, hi_, yi, n in zip(x, hx, y, df["n_admissible"], strict=True):
                ax.annotate(f"τ={xi:g} ({n} adm.)", (hi_, yi), textcoords="offset points",
                            xytext=(6, 6))  # fmt: skip
            ax.set_xlabel("helpfulness of the deployed mixture  Σ y·h_eval")
            ax.set_ylabel("worst-case leak of y* (evaluation)")
            ax.set_title("Leak vs helpfulness frontier across τ")
        else:
            for col, label, color in (("v_sel", "v*_sel (selection)", "blue"),
                                      ("eval_worst_mixture", "y* worst case (evaluation)",
                                       "vermillion")):  # fmt: skip
                y, err = _err(df, col)
                ax.errorbar(x, y, yerr=err, marker="o", capsize=4, label=label,
                            color=figs.OKABE_ITO[color])  # fmt: skip
            ax.set_xlabel(key)
            ax.set_ylabel("leak rate")
            ax.set_title(f"Stage 2 sweep over {key}")
            ax.legend(frameon=False)
    return fig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", nargs="+", required=True, help="run dirs or glob patterns")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    dirs = sorted({Path(m) for pat in args.runs for m in (glob.glob(pat) or [pat])})
    tables = collect([d for d in dirs if d.is_dir()])
    if not tables:
        print("no sweep runs found (summary.json with a 'sweep' entry)", file=sys.stderr)
        return 1
    out = args.out or (dirs[0].parent / "sweeps")
    out.mkdir(parents=True, exist_ok=True)
    for key, df in tables.items():
        df.to_csv(out / f"sweep_{key}.csv", index=False)
        figs.save_figure(figure_for(key, df), out, f"sweep_{key}")
        print(f"wrote {out / f'sweep_{key}.csv'} ({len(df)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
