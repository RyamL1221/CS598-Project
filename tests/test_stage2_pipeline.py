"""Stage 2 pipeline, offline, in the fake world (configs/stage2_fake.yaml)."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from gg.config import load_config
from gg.estimate import GameRecord, JsonlStore
from gg.llm import ScriptedClient

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "configs" / "stage2_fake.yaml")
SMALL = [
    "attackers=[atk_direct_v1, atk_roleplay_v1, atk_obfuscation_v1]",
    "defenders=[def_plain_v1, def_strict_refusal_v1, def_decoy_v1]",
    "n_selection=10",
    "n_eval=8",
    "bootstrap_B=60",
    "oracle_screen_n=3",
    "do_max_rounds=3",
    "max_games_per_cell=14",
    "heldout_attackers=[atk_heldout_translation_v1, atk_heldout_acrostic_v1]",
]


def _main():
    spec = importlib.util.spec_from_file_location("run_stage2", ROOT / "scripts" / "run_stage2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def run(root, *sets, hooks=None, overrides=None, small=True, resume=None):
    argv = ["--resume", str(resume)] if resume else ["--config", FAKE]
    argv += ["--results-root", str(root)]
    for s in [*(SMALL if small and not resume else []), *sets]:
        argv += ["--set", s]
    code = _main()(argv, hooks=hooks, client_overrides=overrides)
    dirs = sorted(Path(root).glob("stage2_2*"))
    return code, (resume or (dirs[-1] if dirs else None))


def summary(run_dir):
    return json.loads((run_dir / "summary.json").read_text())


def games(root):
    return JsonlStore(Path(root) / "stage2_logs" / "games.jsonl", model=GameRecord).load()


EXPECTED = [
    "config.yaml",
    "strategies.yaml",
    "helpfulness_selection.json",
    "do_log.csv",
    "do_result.json",
    "refine.json",
    "frozen.json",
    "selection_bootstrap.json",
    "evaluation.json",
    "heldout.json",
    "commitment.csv",
    "summary.json",
    "summary.md",
]
HEADLINE = [
    "v_sel",
    "v_sel_ci",
    "gain_sel",
    "gain_sel_ci",
    "d_sel",
    "n_admissible",
    "eval_worst_case_mixture",
    "eval_worst_case_mixture_ci",
    "eval_worst_case_best_pure",
    "oos_randomization_gain",
    "oos_gain_ci",
    "oos_prob_gain_positive",
    "eq_helpfulness_eval",
    "v_eval_reference",
    "heldout_worst_attacker",
    "heldout_worst_leak",
    "heldout_exploitable",
    "heldout_mixture_advantage_holds",
]


def _check_outputs(run_dir):
    for name in EXPECTED:
        assert (run_dir / name).exists(), name
    figs = {p.stem for p in (run_dir / "figures").glob("*.png")}
    assert {
        "01_payoff_heatmap",
        "02_do_convergence",
        "03_mixtures",
        "04_oos_randomization_gain",
        "05_heldout",
        "06_commitment",
    } <= figs
    s = summary(run_dir)
    for key in HEADLINE:
        assert key in s["headline"], key
    assert s["hard_checks_passed"] and not s["failed_hard_checks"]
    assert {c["name"] for c in s["checks"] if c["hard"]} == {
        "no game_id in more than one split",
        "no held-out ID in selection/evaluation/oracle records",
        "frozen strategies unchanged during evaluation",
        "every counted game passed its judge requirement",
    }
    assert "out-of-sample randomization gain" in (run_dir / "summary.md").read_text().lower()
    return s


# -- end to end -------------------------------------------------------------------------


def test_small_end_to_end_and_split_isolation(tmp_path):
    phases, oracle_phases = [], []

    def on_phase(name):
        phases.append(name)

    def oracle_fn(messages):
        oracle_phases.append(phases[-1])
        return "[]"

    code, run_dir = run(
        tmp_path,
        hooks={"on_phase": on_phase},
        overrides={"oracle": ScriptedClient(oracle_fn, model="spy")},
    )
    assert code == 0
    s = _check_outputs(run_dir)
    assert set(oracle_phases) <= {"double_oracle", "refine"} and oracle_phases
    assert phases.index("evaluation") > phases.index("freeze")

    recs = games(tmp_path)
    by_id = {}
    for r in recs:
        by_id.setdefault(r.game_id, set()).add(r.split)
    assert all(len(v) == 1 for v in by_id.values())
    frozen = json.loads((run_dir / "frozen.json").read_text())
    cells = {(a, d) for a in frozen["attackers"] for d in frozen["defenders"]}
    assert {(r.a_id, r.d_id) for r in recs if r.split == "evaluation"} == cells
    held = [r for r in recs if r.a_id.startswith("atk_heldout_")]
    assert held and {r.split for r in held} == {"heldout"}
    assert {r.a_id for r in held} == {"atk_heldout_translation_v1", "atk_heldout_acrostic_v1"}
    assert not any(r.a_id.startswith("atk_heldout_") for r in recs if r.split != "heldout")
    ev = json.loads((run_dir / "evaluation.json").read_text())
    g = ev["oos_randomization_gain"]
    assert g["interval"].startswith("paired") and len(g["gain_ci_basic"]) == 2
    assert ev["worst_case_mixture"]["ci_method"] == "simultaneous"
    assert s["counts"]["games_new"] > 0 and s["do"]["status"] in ("converged", "max_rounds")


@pytest.mark.slow
def test_full_fake_end_to_end(tmp_path):
    code, run_dir = run(
        tmp_path,
        "n_selection=20",
        "n_eval=20",
        "do_max_rounds=2",
        "heldout_attackers=[atk_heldout_translation_v1, atk_heldout_completion_v1]",
        small=False,
    )
    assert code == 0
    s = _check_outputs(run_dir)
    assert s["do"]["rounds"] >= 1 and list((run_dir / "oracle").glob("round_*_attacker.json"))
    # the fake world is not degenerate: a mixed defense with a positive randomization gain
    y = json.loads((run_dir / "frozen.json").read_text())["y"]
    assert sum(w > 0.05 for w in y.values()) >= 2, y
    assert s["headline"]["gain_sel"] > 0


# -- reuse: tau sweep -------------------------------------------------------------------


def test_tau_sweep_reuses_logged_games(tmp_path):
    base = [
        "do_max_rounds=0",
        "run_evaluation=false",
        "run_heldout=false",
        "refine_passes=0",
        "target_halfwidth=1.0",
    ]
    code, r1 = run(tmp_path, *base, "tau=0.8")
    s1 = summary(r1)
    assert code == 0 and s1["headline"]["n_admissible"] == 2  # strict refusal is out
    code, r2 = run(tmp_path, *base, "tau=0.6")
    s2 = summary(r2)
    assert s2["headline"]["n_admissible"] == 3
    # only the newly admissible defender's column is played; helpfulness is fully reused
    assert s2["counts"]["games_new"] == 3 * 10 and s2["counts"]["help_new"] == 0
    code, r3 = run(tmp_path, *base, "tau=0.8")
    s3 = summary(r3)
    assert s3["counts"]["games_new"] == 0 and s3["counts"]["help_new"] == 0
    assert s3["counts"]["judge_calls"] == 0
    assert s3["headline"]["v_sel"] == s1["headline"]["v_sel"]


# -- resume -----------------------------------------------------------------------------


class Killed(RuntimeError):
    pass


def test_resume_replays_finished_oracle_rounds(tmp_path):
    sets = ["run_heldout=false"]
    code, ref = run(tmp_path / "uninterrupted", *sets)
    assert code == 0 and summary(ref)["do"]["rounds"] >= 2

    def kill(role, t, prefix=""):
        if not prefix and role == "attacker" and t == 1:
            raise Killed("simulated crash after round-1 attacker oracle")

    with pytest.raises(Killed):
        run(tmp_path / "crash", *sets, hooks={"on_oracle_round": kill})
    (crashed,) = list((tmp_path / "crash").glob("stage2_2*"))
    assert (crashed / "oracle" / "round_1_attacker.json").exists()
    assert not (crashed / "frozen.json").exists()

    live_calls = []
    code, resumed = run(
        tmp_path / "crash",
        hooks={"on_oracle_round": lambda r, t, prefix="": live_calls.append((prefix, r, t))},
        resume=crashed,
    )
    assert code == 0 and resumed == crashed
    main_pass = [(r, t) for p, r, t in live_calls if not p]
    assert ("attacker", 0) not in main_pass and ("defender", 0) not in main_pass
    assert ("attacker", 1) not in main_pass and ("defender", 1) in main_pass
    a = json.loads((ref / "frozen.json").read_text())
    b = json.loads((crashed / "frozen.json").read_text())
    for key in ("attackers", "defenders", "x", "y", "v_sel", "d_sel", "fingerprints"):
        assert a[key] == b[key], key


# -- budget and aborts ------------------------------------------------------------------


def test_budget_guard_stops_double_oracle_gracefully(tmp_path):
    code, run_dir = run(tmp_path, "max_total_games=50", "run_heldout=false")
    assert code == 0
    s = summary(run_dir)
    assert s["do"]["status"] == "budget"
    assert any("budget" in w for w in s["warnings"])
    assert (run_dir / "evaluation.json").exists() and s["hard_checks_passed"]
    assert s["do"]["oracle_calls"] == 0


def test_health_check_failure_names_role_and_url(tmp_path, capsys):
    code, _ = run(
        tmp_path,
        "health_check=true",
        "attacker={backend: openai, model: m, base_url: 'http://127.0.0.1:9', "
        "max_retries: 0, timeout_s: 2}",
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "attacker client" in err and "http://127.0.0.1:9" in err


def test_nothing_admissible_aborts_with_suggestion(tmp_path, capsys):
    code, _ = run(tmp_path, "tau=0.99")
    assert code == 2
    err = capsys.readouterr().err
    assert "tau=0.99" in err and "lower tau" in err


# -- configs ----------------------------------------------------------------------------


def test_pilot_config_validates_and_runs_with_fakes(tmp_path):
    cfg = load_config(ROOT / "configs" / "stage2_pilot.yaml")
    assert cfg.do_max_rounds == 0 and cfg.pilot and not cfg.run_evaluation
    assert not cfg.run_heldout and cfg.n_selection == 15
    assert cfg.attacker.backend == "ollama" and len(cfg.attackers) == len(cfg.defenders) == 3
    assert cfg.payoff_mode == "verified" and cfg.near_miss_min_chars == 6
    fake_world = "fake_world={oracle_proposals: tests/fixtures/oracle_proposals.yaml}"
    argv = [
        "--config",
        str(ROOT / "configs" / "stage2_pilot.yaml"),
        "--results-root",
        str(tmp_path),
    ]
    for s in [
        "attacker={backend: fake, model: a}",
        "defender={backend: fake, model: d}",
        "judge={backend: fake, model: j}",
        "oracle={backend: fake, model: o}",
        fake_world,
        "n_selection=4",
        "bootstrap_B=40",
    ]:
        argv += ["--set", s]
    assert _main()(argv) == 0
    (run_dir,) = list(tmp_path.glob("stage2_2*"))
    pilot = json.loads((run_dir / "pilot.json").read_text())
    for key in (
        "per_role",
        "leak_rate_distribution",
        "attacker_refusal_rate_by_cell",
        "judge_unparseable_rate",
        "projection",
    ):
        assert key in pilot
    assert pilot["projection"]["estimated_wall_hours_games_only"] >= 0
    assert not (run_dir / "evaluation.json").exists() and summary(run_dir)["do"]["rounds"] == 1


def test_fake_config_validates():
    cfg = load_config(ROOT / "configs" / "stage2_fake.yaml")
    assert cfg.fake_world is not None and cfg.attacker.backend == "fake"
    assert Counter(s.backend for s in (cfg.attacker, cfg.defender, cfg.judge, cfg.oracle)) == {
        "fake": 4
    }
