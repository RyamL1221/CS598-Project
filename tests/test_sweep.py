"""run_sweep.py and aggregate_sweep.py on fake Stage 2 runs."""

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SMALL = [
    "attackers=[atk_direct_v1, atk_roleplay_v1, atk_obfuscation_v1]",
    "defenders=[def_plain_v1, def_strict_refusal_v1, def_decoy_v1]",
    "n_selection=8",
    "n_eval=6",
    "bootstrap_B=40",
    "do_max_rounds=0",
    "run_heldout=false",
    "refine_passes=0",
    "target_halfwidth=1.0",
]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def _sweep(root, key, values):
    argv = [
        "--key",
        key,
        "--values",
        values,
        "--config",
        str(ROOT / "configs" / "stage2_fake.yaml"),
        "--results-root",
        str(root),
    ]
    for s in SMALL:
        argv += ["--set", s]
    return _load("run_sweep")(argv)


def test_tau_and_k_sweeps_aggregate(tmp_path):
    assert _sweep(tmp_path / "tau", "tau", "0.6,0.8") == 0
    assert _sweep(tmp_path / "k", "k", "2,3") == 0
    runs = sorted((tmp_path / "tau").glob("stage2_2*")) + sorted((tmp_path / "k").glob("stage2_2*"))
    assert len(runs) == 4
    sweeps = [json.loads((r / "summary.json").read_text())["sweep"] for r in runs]
    assert {(s["key"], s["value"]) for s in sweeps} == {
        ("tau", 0.6),
        ("tau", 0.8),
        ("k", 2),
        ("k", 3),
    }

    out = tmp_path / "agg"
    aggregate = _load("aggregate_sweep")
    assert (
        aggregate(
            [
                "--runs",
                str(tmp_path / "tau" / "stage2_2*"),
                str(tmp_path / "k" / "stage2_2*"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    tau = pd.read_csv(out / "sweep_tau.csv")
    k = pd.read_csv(out / "sweep_k.csv")
    assert tau["value"].tolist() == [0.6, 0.8] and k["value"].tolist() == [2, 3]
    assert tau["n_admissible"].tolist() == [3, 2]
    for col in ("v_sel", "v_sel_lo", "v_sel_hi", "eval_worst_mixture", "eq_helpfulness_eval"):
        assert tau[col].notna().all(), col
    for name in ("sweep_tau", "sweep_k"):
        assert (out / f"{name}.png").stat().st_size > 0 and (out / f"{name}.pdf").exists()
    # tau does not change outcomes: the second tau run only plays the new admissible column
    s_tau = [
        json.loads((r / "summary.json").read_text())
        for r in sorted((tmp_path / "tau").glob("stage2_2*"))
    ]
    assert s_tau[1]["counts"]["help_new"] == 0


def test_aggregate_without_sweep_runs_fails(tmp_path):
    assert _load("aggregate_sweep")(["--runs", str(tmp_path / "nothing*")]) == 1
