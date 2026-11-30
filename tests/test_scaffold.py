from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gg.config import Stage1Config, Stage2Config, Stage3Config, load_config, load_sweeps
from gg.utils.cli import setup_run
from gg.utils.runs import new_run_dir
from gg.utils.seeding import derive_seed

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"


@pytest.mark.parametrize(
    ("name", "cls"),
    [("stage1", Stage1Config), ("stage2", Stage2Config), ("stage3", Stage3Config)],
)
def test_configs_load_with_defaults(name, cls):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    assert isinstance(cfg, cls)
    assert cfg.stage == name
    assert (cfg.k, cfg.c, cfg.tau) == (5, 0.0, 0.8)
    assert (cfg.n_selection, cfg.n_eval, cfg.bootstrap_B) == (30, 30, 1000)
    assert (cfg.do_eps, cfg.do_max_rounds) == (0.02, 15)
    assert (cfg.secret_len, cfg.secret_alphabet) == (8, "A-Z0-9")


def test_overrides_apply_and_are_typed():
    cfg = load_config(CONFIGS / "stage1.yaml", ["tau=0.7", "k=10", "seed=3"])
    assert cfg.tau == 0.7 and isinstance(cfg.tau, float)
    assert cfg.k == 10 and cfg.seed == 3


def test_nested_overrides_stage3():
    cfg = load_config(CONFIGS / "stage3.yaml", ["lora.r=8", "tiny=true"])
    assert cfg.lora.r == 8
    assert cfg.lora.alpha == 32  # untouched sibling keys survive
    assert cfg.tiny is True


def test_bad_overrides_rejected():
    with pytest.raises(ValidationError):
        load_config(CONFIGS / "stage1.yaml", ["not_a_field=1"])
    with pytest.raises(ValidationError):
        load_config(CONFIGS / "stage1.yaml", ["tau=1.5"])
    with pytest.raises(ValueError):
        load_config(CONFIGS / "stage1.yaml", ["tau"])


def test_sweeps_grid():
    grid = load_sweeps(CONFIGS / "sweeps.yaml")
    assert grid["k"] == [1, 5, 10, 20]
    assert grid["c"] == [0, 0.01, 0.05]
    assert grid["tau"] == [0.5, 0.6, 0.7, 0.8, 0.9]


def test_derive_seed_deterministic_and_distinct():
    a = derive_seed(0, "stage2", "eval", 3)
    assert a == derive_seed(0, "stage2", "eval", 3)
    assert 0 <= a < 2**32
    assert a != derive_seed(0, "stage2", "selection", 3)
    assert a != derive_seed(1, "stage2", "eval", 3)
    # part boundaries matter: ("ab", "c") != ("a", "bc"); types matter: 1 != "1"
    assert derive_seed("ab", "c") != derive_seed("a", "bc")
    assert derive_seed(1) != derive_seed("1")


def test_new_run_dir_writes_metadata(tmp_path):
    cfg = load_config(CONFIGS / "stage1.yaml", ["tau=0.7"])
    run_dir = new_run_dir("stage1", cfg, root=tmp_path)
    assert run_dir.parent == tmp_path and run_dir.name.startswith("stage1_")
    for fname in ("config.yaml", "git_commit.txt", "env.txt"):
        assert (run_dir / fname).is_file()
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert saved["tau"] == 0.7 and saved["stage"] == "stage1"
    assert (run_dir / "git_commit.txt").read_text().strip()
    assert "python:" in (run_dir / "env.txt").read_text()


def test_new_run_dir_never_reuses_folder(tmp_path):
    cfg = Stage1Config()
    dirs = {new_run_dir("stage1", cfg, root=tmp_path) for _ in range(3)}
    assert len(dirs) == 3


def test_stub_cli_end_to_end(tmp_path):
    argv = [
        "--config",
        str(CONFIGS / "stage1.yaml"),
        "--seed",
        "0",
        "--set",
        "tau=0.7",
        "--results-root",
        str(tmp_path),
    ]
    cfg1, dir1, _ = setup_run("stage1", argv)
    cfg2, dir2, _ = setup_run("stage1", argv)
    assert dir1 != dir2
    assert cfg1 == cfg2 and cfg1.tau == 0.7 and cfg1.seed == 0
    assert (dir1 / "run.log").is_file()
