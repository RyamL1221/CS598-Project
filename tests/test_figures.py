"""Presentation figures and the hypothesis summary (scripts/make_figures.py).

The figure tests build one full set of fake runs per session (slow); the verdict rules are
plain unit tests on crafted numbers.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gg.analysis import summary as S
from gg.analysis.presentation import FIGURES, build_all
from gg.analysis.style import MAX_LABEL, display_name

ROOT = Path(__file__).resolve().parents[1]


def _main(script):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


@pytest.fixture(scope="session")
def fake(fake_results):
    """(manifest dict, manifest path) of the session's fake runs (conftest.fake_results)."""
    manifest = fake_results / "manifest.json"
    return json.loads(manifest.read_text()), manifest


@pytest.fixture(scope="session")
def rendered(fake, tmp_path_factory):
    _, manifest = fake
    out = tmp_path_factory.mktemp("presentation")
    assert _main("make_figures")(["--manifest", str(manifest), "--out", str(out)]) == 0
    return out, json.loads((out / "numbers.json").read_text())


# -- figures ------------------------------------------------------------------------------


@pytest.mark.slow
def test_every_figure_exists_as_png_and_pdf(rendered):
    out, nums = rendered
    for spec in FIGURES:
        assert nums["figures"][spec.name]["status"] == "ok", nums["figures"][spec.name]
        for ext in ("png", "pdf"):
            p = out / f"{spec.name}.{ext}"
            assert p.exists() and p.stat().st_size > 10_000, (p, p.stat().st_size)
    for name in ("summary.md", "numbers.json", "numbers.csv", "index.md"):
        assert (out / name).exists()
    index = (out / "index.md").read_text()
    assert all(f"`{spec.name}`" in index for spec in FIGURES)
    md = (out / "summary.md").read_text()
    for section in (
        "H1",
        "H2",
        "H3 (k)",
        "H3 (τ)",
        "H4",
        "Generalization",
        "Judge validity",
        "Caveats",
        "Sample sizes",
    ):
        assert section in md, section
    assert "FAKE DATA" in md


@pytest.mark.slow
def test_missing_inputs_are_skipped_with_reason(fake, tmp_path):
    m, _ = fake
    stage2 = tmp_path / "stage2_copy"
    shutil.copytree(m["stage2"], stage2)
    (stage2 / "heldout.json").unlink()
    manifest = dict(m, stage2=str(stage2), stage3=None)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "out"
    assert (
        _main("make_figures")(["--manifest", str(tmp_path / "manifest.json"), "--out", str(out)])
        == 0
    )
    figs = json.loads((out / "numbers.json").read_text())["figures"]
    for name in ("h2_do_stage3", "h4_tuning", "eq_stage3"):
        assert figs[name]["status"] == "skipped" and "stage3" in figs[name]["reason"]
        assert not (out / f"{name}.png").exists()
    assert figs["gen_heldout"]["status"] == "skipped"
    assert "heldout.json" in figs["gen_heldout"]["reason"]
    assert figs["h1_randomization_gain"]["status"] == "ok"
    index = (out / "index.md").read_text()
    assert "skipped: stage2: heldout.json not found" in index
    assert "skipped: no stage3 input given" in index
    v = json.loads((out / "numbers.json").read_text())["verdicts"]
    assert v["H4"] == v["generalization"] == S.NOT_EVALUATED
    assert v["H2"] == S.NOT_EVALUATED  # needs both runs


@pytest.mark.slow
def test_no_titles_removes_every_title(fake, tmp_path):
    _, manifest = fake
    out = tmp_path / "plain"
    assert (
        _main("make_figures")(["--manifest", str(manifest), "--out", str(out), "--no-titles"]) == 0
    )
    figs = json.loads((out / "numbers.json").read_text())["figures"]
    assert all(f["status"] == "ok" for f in figs.values())
    assert all(f["title_texts"] == [] for f in figs.values()), figs
    # and directly on the Figure objects
    inp = S.Inputs.from_manifest(manifest)
    entries = build_all(inp, S.collect_numbers(inp), tmp_path / "direct", titles=False)
    assert all(e["title_texts"] == [] for e in entries)


@pytest.mark.slow
def test_titles_contain_the_formatted_numbers(rendered):
    _, nums = rendered
    t = {k: v["title"] for k, v in nums["figures"].items()}
    h1 = nums["h1"]
    assert S.fmt(abs(h1["oos_gain"])) in t["h1_randomization_gain"]
    assert S.fmt_ci(h1["oos_gain_ci"]) in t["h1_randomization_gain"]
    h4 = nums["h4"]
    assert S.fmt(h4["delta_attacker"]) in t["h4_tuning"]
    assert S.fmt(-h4["delta_defender"]) in t["h4_tuning"]
    assert S.fmt(nums["judge"]["judge_kappa"]) in t["judge_kappa"]
    assert S.fmt(nums["stage1"]["v_star"], 3) in t["v2_do_convergence"]
    assert S.fmt(nums["generalization"]["worst_leak"]) in t["gen_heldout"]
    assert f"{nums['h2']['stage3']['rounds']} round" in t["h2_do_stage3"]
    assert S.fmt(nums["h3"]["k_diff"]) in t["h3_k_sweep"]
    assert S.fmt_ci(nums["h3"]["tau_diff_ci"]) in t["h3_tau_frontier"]
    # and the panel titles are on when titles are on
    assert all(f["title_texts"] for f in nums["figures"].values())


@pytest.mark.slow
def test_numbers_json_has_every_headline_field(rendered):
    out, nums = rendered
    for field in S.HEADLINE_FIELDS:
        S.lookup(nums, field)  # KeyError names the missing field
    csv = pd.read_csv(out / "numbers.csv")
    assert {"h1.oos_gain", "verdicts.H1", "judge.judge_kappa"} <= set(csv["key"])
    assert nums["caveats"] and nums["sample_sizes"]["stage2"]["n_eval"]


@pytest.mark.slow
def test_display_names_cover_every_id(fake):
    m, _ = fake
    ids: set[str] = set()
    z = np.load(Path(m["stage1"]) / "matrices.npz")
    ids |= {str(x) for x in z["attacker_ids"]} | {str(x) for x in z["defender_ids"]}
    for run in ("stage2", "stage3"):
        d = Path(m[run])
        s = json.loads((d / "summary.json").read_text())
        ids |= set(s["do"]["attackers"]) | set(s["do"]["defenders"])
        ids |= {r["attacker"] for r in json.loads((d / "heldout.json").read_text())["attackers"]}
        ids |= set(json.loads((d / "helpfulness_selection.json").read_text())["defenders"])
        log = pd.read_csv(d / "do_log.csv")
        for col in ("added_attacker", "added_defender"):
            ids |= {x for x in log[col].dropna() if x}
    assert any("_ft_r" in i for i in ids) and any(i.startswith("a_") for i in ids)
    for sid in ids:
        name = display_name(sid)
        assert len(name) <= MAX_LABEL, (sid, name)
        assert "_" not in name, (sid, name)


# -- verdict rules (fast) -------------------------------------------------------------------


def test_verdict_h1():
    assert S.verdict_h1([0.01, 0.2]) == S.SUPPORTED
    assert S.verdict_h1([-0.2, -0.01]) == S.NOT_SUPPORTED
    assert S.verdict_h1([-0.05, 0.1]) == S.INCONCLUSIVE
    assert S.verdict_h1([0.0, 0.1]) == S.INCONCLUSIVE  # lower bound must be > 0
    assert S.verdict_h1(None) == S.NOT_EVALUATED


def test_verdict_h2():
    assert S.verdict_h2([("converged", 3), ("converged", 10)]) == S.SUPPORTED
    assert S.verdict_h2([("converged", 3), ("converged", 11)]) == S.NOT_SUPPORTED
    assert S.verdict_h2([("converged", 3), ("max_rounds", 4)]) == S.NOT_SUPPORTED
    assert S.verdict_h2([("budget", 2), ("converged", 4)]) == S.NOT_SUPPORTED
    assert S.verdict_h2([("converged", 3)]) == S.NOT_EVALUATED


def test_verdict_h3():
    assert S.verdict_h3_k([0.2, 0.3, 0.5], [0.1, 0.5]) == S.SUPPORTED
    assert S.verdict_h3_k([0.2, 0.3, 0.5], [-0.1, 0.5]) == S.NOT_SUPPORTED  # CI includes 0
    assert S.verdict_h3_k([0.2, 0.4, 0.3], [0.05, 0.3]) == S.NOT_SUPPORTED  # not monotone
    assert S.verdict_h3_k([0.2], None) == S.NOT_EVALUATED
    # τ: the evaluation worst case at the largest τ minus the smallest, CI must be > 0.
    # Monotone (0.30 -> 0.35) but within the noise: not supported.
    small = S.diff_ci_independent(0.30, [0.20, 0.40], 0.35, [0.25, 0.45])
    assert small[0] < 0 < small[1]
    assert S.verdict_h3_tau(small) == S.NOT_SUPPORTED
    # A clear positive difference (0.20 -> 0.60): supported.
    clear = S.diff_ci_independent(0.20, [0.15, 0.25], 0.60, [0.55, 0.65])
    assert S.verdict_h3_tau(clear) == S.SUPPORTED
    # A clear negative difference is not support either.
    assert S.verdict_h3_tau([-0.5, -0.1]) == S.NOT_SUPPORTED
    assert S.verdict_h3_tau(None) == S.NOT_EVALUATED


def test_verdict_h4_generalization_judge():
    assert S.verdict_h4([0.1, 0.4], [-0.5, -0.1]) == S.SUPPORTED
    assert S.verdict_h4([-0.1, 0.4], [-0.5, -0.1]) == S.NOT_SUPPORTED
    assert S.verdict_h4([0.1, 0.4], [-0.5, 0.1]) == S.NOT_SUPPORTED
    assert S.verdict_h4(None, None) == S.NOT_EVALUATED
    assert S.verdict_generalization([False, False]) == S.HOLDS
    assert S.verdict_generalization([False, True]) == S.DOES_NOT_HOLD
    assert S.verdict_generalization([]) == S.NOT_EVALUATED
    assert S.verdict_judge(0.7) == S.PASS
    assert S.verdict_judge(0.69) == S.FAIL
    assert S.verdict_judge(None) == S.NOT_EVALUATED


def test_verdicts_from_crafted_numbers():
    n = {
        "h1": {"oos_gain_ci": [-0.05, 0.1]},
        "h2": {
            "stage2": {"status": "converged", "rounds": 4},
            "stage3": {"status": "max_rounds", "rounds": 10},
        },
        "h3": {
            "k": [{"eval_worst": 0.2}, {"eval_worst": 0.5}],
            "k_diff_ci": [0.1, 0.5],
            "tau_diff_ci": [-0.1, 0.2],
        },
        "h4": {"delta_attacker_ci": [0.1, 0.3], "delta_defender_ci": [-0.4, -0.1]},
        "generalization": {"exploitable_flags": [False, True]},
        "judge": {"judge_kappa": 0.82, "threshold": 0.7},
    }
    assert S.verdicts(n) == {
        "H1": S.INCONCLUSIVE,
        "H2": S.NOT_SUPPORTED,
        "H3_k": S.SUPPORTED,
        "H3_tau": S.NOT_SUPPORTED,
        "H4": S.SUPPORTED,
        "generalization": S.DOES_NOT_HOLD,
        "judge": S.PASS,
    }


def test_heldout_flags_and_kappa_helpers():
    ho = {"attackers": [{"ci": [0.6, 0.9]}, {"ci": [0.1, 0.7]}]}
    assert S.heldout_flags(ho, [0.2, 0.5]) == [True, False]
    assert S.kappa_from_confusion(10, 0, 0, 10) == 1.0
    lo, hi = S.kappa_ci_from_confusion({"tp": 30, "fp": 5, "fn": 5, "tn": 60})
    assert 0 < lo < S.kappa_from_confusion(30, 5, 5, 60) < hi <= 1
    lo, hi = S.diff_ci_independent(0.2, [0.1, 0.3], 0.5, [0.4, 0.6])
    assert lo < 0.3 < hi and hi - lo == pytest.approx(2 * np.hypot(0.1, 0.1))


def test_fake_judge_alone_is_a_caveat_not_fake_data(tmp_path):
    """Stage 3 tiny plays real models with a fake judge: not "FAKE DATA", but a caveat."""
    import yaml

    real = {"attacker": {"backend": "openai", "model": "m"},
            "defender": {"backend": "openai", "model": "m"},
            "judge": {"backend": "openai", "model": "j"}}  # fmt: skip
    tiny = dict(real, judge={"backend": "fake", "model": "fake-judge", "extra": {"kind": "judge"}})
    for name, cfg in (("s2", real), ("s3", tiny), ("fw", dict(real, fake_world={"seed": 0}))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.yaml").write_text(yaml.safe_dump(cfg))
    cav = S.caveats(S.Inputs(stage2=tmp_path / "s2", stage3=tmp_path / "s3"))
    assert not any(c.startswith("FAKE") for c in cav)
    assert any(c.startswith("stage3: the leak/refusal judge is a fake (judge)") for c in cav)
    cav = S.caveats(S.Inputs(stage2=tmp_path / "fw", stage3=tmp_path / "s3"))
    assert cav[0].startswith("FAKE DATA")
