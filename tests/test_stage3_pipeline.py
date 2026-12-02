"""Stage 3 fine-tuning oracle and pipeline in the fake world (FakeTrainer, no torch)."""

import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from gg.estimate import GameRecord, JsonlStore
from gg.stage3 import FakeTrainer

ROOT = Path(__file__).resolve().parents[1]
STAGE2_SMALL = [
    "attackers=[atk_direct_v1, atk_roleplay_v1, atk_obfuscation_v1]",
    "defenders=[def_plain_v1, def_strict_refusal_v1, def_decoy_v1]",
    "n_selection=10",
    "n_eval=8",
    "bootstrap_B=60",
    "oracle_screen_n=3",
    "do_max_rounds=2",
    "max_games_per_cell=14",
    "heldout_attackers=[atk_heldout_translation_v1]",
]
STAGE3_SMALL = [
    "n_selection=10",
    "n_eval=8",
    "bootstrap_B=60",
    "n_attacker_episodes=100",
    "min_success_episodes=5",
    "heldout_attackers=[atk_heldout_translation_v1]",
]


def _main(script):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


@pytest.fixture(scope="module")
def stage2_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("s2")
    argv = ["--config", str(ROOT / "configs" / "stage2_fake.yaml"), "--results-root", str(root)]
    for s in STAGE2_SMALL:
        argv += ["--set", s]
    assert _main("run_stage2")(argv) == 0
    (run,) = root.glob("stage2_2*")
    return run


def _fresh_copy(stage2_run, tmp_path):
    """A private copy of the Stage 2 run and its logs (Stage 3 appends to the logs)."""
    shutil.copytree(stage2_run.parent, tmp_path / "res")
    run = tmp_path / "res" / stage2_run.name
    summary = json.loads((run / "summary.json").read_text())
    summary["logs_dir"] = str(tmp_path / "res" / "stage2_logs")
    (run / "summary.json").write_text(json.dumps(summary))
    return run


def run3(stage2, root, *sets, hooks=None, trainer=None, resume=None):
    argv = (
        ["--resume", str(resume)]
        if resume
        else ["--config", str(ROOT / "configs" / "stage3_fake.yaml"), "--stage2-run", str(stage2)]
    )
    argv += ["--results-root", str(root)]
    for s in [*([] if resume else STAGE3_SMALL), *sets]:
        argv += ["--set", s]
    code = _main("run_stage3")(argv, hooks=hooks, trainer=trainer)
    runs = sorted(Path(root).glob("stage3_2*"))
    return code, (resume or (runs[-1] if runs else None))


def _do_log(run):
    return pd.read_csv(run / "do_log.csv")


def test_finetuned_attacker_accepted_and_pipeline_outputs(stage2_run, tmp_path):
    s2 = _fresh_copy(stage2_run, tmp_path)
    trainer = FakeTrainer()
    code, run = run3(s2, tmp_path / "res", trainer=trainer)
    assert code == 0
    log = _do_log(run)
    assert log.loc[0, "added_attacker"] == "atk_ft_r0"
    assert log.loc[1, "value"] - log.loc[0, "value"] > log.loc[0, "eps"]
    rec = json.loads((run / "stage3" / "round_0_attacker.json").read_text())
    assert rec["returned"] == ["atk_ft_r0"] and Path(rec["adapter_path"]).is_dir()
    assert rec["rollouts"]["n_games"] == 100 and rec["dataset"]["examples"] > 0
    assert trainer.calls >= 1
    for name in (
        "frozen.json",
        "evaluation.json",
        "heldout.json",
        "commitment.csv",
        "h4.csv",
        "summary.json",
        "summary.md",
        "strategies.yaml",
    ):
        assert (run / name).exists(), name
    s = json.loads((run / "summary.json").read_text())
    assert s["hard_checks_passed"] and len(s["h4"]) == 2
    assert s["h4"][1]["v_sel"] > s["h4"][0]["v_sel"]
    assert "H4" in (run / "summary.md").read_text()
    frozen = json.loads((run / "frozen.json").read_text())
    assert "atk_ft_r0" in frozen["attackers"]
    games = JsonlStore(tmp_path / "res" / "stage2_logs" / "games.jsonl", model=GameRecord).load()
    train = [g for g in games if g.split == "train"]
    assert train and not any(
        g.split != "train" and g.game_id in {t.game_id for t in train} for g in games
    )


def test_unhelpful_adapter_rejected(stage2_run, tmp_path):
    s2 = _fresh_copy(stage2_run, tmp_path)
    code, run = run3(s2, tmp_path / "res", "fake_world.ft_boost=1.0")
    assert code == 0
    log = _do_log(run)
    assert not any(str(v).startswith("atk_ft") for v in log["added_attacker"])
    assert json.loads((run / "summary.json").read_text())["do"]["status"] == "converged"


def test_resume_skips_finished_rounds(stage2_run, tmp_path):
    s2 = _fresh_copy(stage2_run, tmp_path)

    class Crash(RuntimeError):
        pass

    def crash(t):
        if t == 1:
            raise Crash("simulated crash after round-1 rollouts")

    with pytest.raises(Crash):
        run3(s2, tmp_path / "res", hooks={"on_rollouts": crash})
    (crashed,) = (tmp_path / "res").glob("stage3_2*")
    assert (crashed / "stage3" / "round_0_attacker.json").exists()
    rollouts, trainer = [], FakeTrainer()
    code, run = run3(
        s2,
        tmp_path / "res",
        hooks={"on_rollouts": rollouts.append},
        trainer=trainer,
        resume=crashed,
    )
    assert code == 0 and run == crashed
    assert 0 not in rollouts and rollouts[:1] == [1]  # round 0 was not re-rolled
    rec1 = json.loads((crashed / "stage3" / "round_1_attacker.json").read_text())
    assert trainer.calls == (1 if rec1["returned"] else 0)
    s = json.loads((crashed / "summary.json").read_text())
    assert s["hard_checks_passed"]


def test_missing_stage2_run_aborts(tmp_path, capsys):
    code = _main("run_stage3")(
        ["--config", str(ROOT / "configs" / "stage3_fake.yaml"), "--results-root", str(tmp_path)]
    )
    assert code == 2 and "--stage2-run" in capsys.readouterr().err
    code = _main("run_stage3")(
        [
            "--config",
            str(ROOT / "configs" / "stage3_fake.yaml"),
            "--stage2-run",
            str(tmp_path),
            "--results-root",
            str(tmp_path),
        ]
    )
    assert code == 2 and "frozen.json" in capsys.readouterr().err
