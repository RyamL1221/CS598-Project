import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FILES = [
    "config.yaml",
    "matrices.npz",
    "U.csv",
    "h.csv",
    "Q.csv",
    "equilibrium.json",
    "do_exact/do_log.csv",
    "do_exact/do_result.json",
    "do_noisy/do_log.csv",
    "do_noisy/do_result.json",
    "protocol_demo.json",
    "coverage.csv",
    "coverage_summary.json",
    "commitment.csv",
    "tau_sweep.csv",
    "summary.json",
    "summary.md",
]
FIGURES = [
    "01_payoff_heatmap",
    "02_do_exact_convergence",
    "03_do_noisy_convergence",
    "04_equilibrium_mixtures",
    "05_randomization_gain",
    "06_tau_sweep",
    "07_leak_helpfulness_frontier",
    "08_coverage",
    "09_commitment",
]


def _load_script():
    spec = importlib.util.spec_from_file_location("run_stage1", ROOT / "scripts" / "run_stage1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.slow
def test_stage1_quick_run(tmp_path):
    argv = ["--config", str(ROOT / "configs" / "stage1.yaml"), "--quick",
            "--results-root", str(tmp_path)]  # fmt: skip
    assert _load_script().main(argv) == 0

    (run_dir,) = list(tmp_path.glob("stage1_*"))
    for name in EXPECTED_FILES:
        assert (run_dir / name).is_file(), name
    for name in FIGURES:
        for ext in ("png", "pdf"):
            assert (run_dir / "figures" / f"{name}.{ext}").stat().st_size > 0, name

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["quick"] is True and summary["all_required_passed"] is True
    assert summary["failed_checks"] == []
    names = {c["name"] for c in summary["checks"]}
    required = {
        "LP vs nashpy",
        "Stackelberg = minimax (zero-sum)",
        "exact DO value = LP",
        "exact DO full gap <= 1e-6",
        "coverage >= 0.90 for recommended method",
    }
    assert required <= names
    assert all(c["status"] in ("PASS", "SKIP") for c in summary["checks"])
    assert "Overall: PASS" in (run_dir / "summary.md").read_text()

    demo = json.loads((run_dir / "protocol_demo.json").read_text())
    assert demo["seeds"]["selection"] != demo["seeds"]["evaluation"]
    ev = demo["evaluation"]
    assert ev["value_ci"][0] <= ev["value_ci"][1] and "true_exploitability" in ev
