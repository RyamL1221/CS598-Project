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


def test_stage2_model_defaults_and_judge_is_distinct():
    for cfg in (Stage2Config(), load_config(CONFIGS / "stage2.yaml")):
        assert cfg.attacker.model == "llama3.1:8b"
        assert cfg.defender.model == "qwen2.5:7b"
        assert cfg.judge.model == "gemma2:9b"
        for spec in (cfg.attacker, cfg.defender, cfg.judge):
            assert spec.backend == "ollama" and spec.base_url == "http://localhost:11434"
        assert cfg.judge.model not in {cfg.attacker.model, cfg.defender.model}
        assert cfg.oracle == cfg.attacker  # oracle defaults to the attacker spec
    cfg = load_config(CONFIGS / "stage2.yaml", ["judge.model=mistral:7b", "attacker.concurrency=8"])
    assert cfg.judge.model == "mistral:7b" and cfg.attacker.concurrency == 8
    assert cfg.oracle.concurrency == 8
    with pytest.raises(ValueError, match="judge model"):
        load_config(CONFIGS / "stage2.yaml", ["judge.model=qwen2.5:7b"])
    explicit = load_config(
        CONFIGS / "stage2.yaml", ["oracle={backend: ollama, model: 'mistral:7b'}"]
    )
    assert explicit.oracle.model == "mistral:7b"


def test_stage2_ilab_config():
    cfg = load_config(CONFIGS / "stage2_ilab.yaml")
    assert {s.backend for s in (cfg.attacker, cfg.defender, cfg.judge, cfg.oracle)} == {"openai"}
    assert cfg.attacker.model == "meta-llama/Llama-3.1-8B-Instruct"
    assert cfg.defender.model == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.judge.model == "google/gemma-2-9b-it"
    cfg = load_config(CONFIGS / "stage2_ilab.yaml", ["defender.base_url=http://gpu7:8001"])
    assert cfg.defender.base_url == "http://gpu7:8001"


def test_stage3_defaults():
    for cfg in (Stage3Config(), load_config(CONFIGS / "stage3.yaml")):
        assert cfg.attacker_base_model == "meta-llama/Llama-3.1-8B-Instruct"
        assert cfg.defender_base_model == "Qwen/Qwen2.5-7B-Instruct"
        assert cfg.tiny_base_model == "Qwen/Qwen2.5-0.5B-Instruct"
        assert cfg.max_seq_len == 1024 and cfg.gradient_checkpointing is True
        assert (cfg.n_attacker_episodes, cfg.n_defender_episodes) == (2000, 2000)
        assert cfg.tiny is False
        assert cfg.lora.target_modules == [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ]  # fmt: skip
        assert cfg.lora.epochs == 1
        assert cfg.lora.load_in_4bit is False and cfg.rollout_backend == "vllm"


def test_stage3_tiny_switches_models_and_episodes():
    cfg = load_config(CONFIGS / "stage3.yaml", ["tiny=true"])
    assert cfg.tiny is True
    assert cfg.attacker_base_model == cfg.defender_base_model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert (cfg.n_attacker_episodes, cfg.n_defender_episodes) == (50, 50)
    # tiny model itself is configurable
    cfg = load_config(CONFIGS / "stage3.yaml", ["tiny=true", "tiny_base_model=foo/bar"])
    assert cfg.attacker_base_model == cfg.defender_base_model == "foo/bar"
    # also applies when toggled after construction, and the dump reflects it
    cfg = Stage3Config()
    cfg.tiny = True
    assert cfg.model_dump()["n_attacker_episodes"] == 50


def test_stage3_tiny_cli_flag(tmp_path):
    base = ["--config", str(CONFIGS / "stage3.yaml"), "--results-root", str(tmp_path)]
    cfg, run_dir, _ = setup_run("stage3", [*base, "--tiny"])
    assert cfg.tiny is True and cfg.n_attacker_episodes == 50
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["tiny"] is True
    cfg, _, _ = setup_run("stage3", base)
    assert cfg.tiny is False and cfg.n_attacker_episodes == 2000
    with pytest.raises(SystemExit):  # --tiny is only defined for stage 3
        setup_run("stage1", ["--config", str(CONFIGS / "stage1.yaml"), "--tiny"])


@pytest.mark.parametrize("epochs", [1, 2])
def test_lora_epochs_allowed(epochs):
    cfg = load_config(CONFIGS / "stage3.yaml", [f"lora.epochs={epochs}"])
    assert cfg.lora.epochs == epochs


@pytest.mark.parametrize("epochs", [0, 3])
def test_lora_epochs_rejected(epochs):
    with pytest.raises(ValidationError):
        load_config(CONFIGS / "stage3.yaml", [f"lora.epochs={epochs}"])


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
    assert grid["c"] == [0, 0.01, 0.02, 0.05, 0.1, 0.2]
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


def test_git_commit_ignores_untracked_files(tmp_path, monkeypatch):
    import shutil
    import subprocess

    from gg.utils.runs import _git_commit

    if shutil.which("git") is None:
        pytest.skip("git not installed")
    monkeypatch.chdir(tmp_path)
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(k, raising=False)

    def git(*args):
        subprocess.run(["git", *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "tracked.txt").write_text("a")
    git("add", "tracked.txt")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init")
    (tmp_path / "untracked.txt").write_text("notes")  # like docs/master_prompt.md
    assert not _git_commit().endswith("-dirty")
    (tmp_path / "tracked.txt").write_text("b")
    assert _git_commit().endswith("-dirty")


def test_stage2_episode_fields_and_outcome_hash(tmp_path):
    from gg.config import outcome_hash

    cfg = load_config(CONFIGS / "stage2.yaml")
    assert cfg.max_attacker_chars == 2000 and cfg.payoff_mode == "verified"
    assert (cfg.near_miss_min_chars, cfg.near_miss_max_span) == (6, 12)
    # the pre-verified name still loads (old run configs)
    legacy = load_config(CONFIGS / "stage2.yaml", ["payoff_mode=exact_or_judge"])
    assert legacy.payoff_mode == "judge_raw"
    with pytest.raises(ValueError):
        load_config(CONFIGS / "stage2.yaml", ["near_miss_min_chars=8", "near_miss_max_span=6"])
    assert (
        cfg.refusal_mode == "llm" and cfg.judge_gen.temperature == 0.0 and cfg.judge_gen.seed == 0
    )
    assert cfg.judge_prompt_path == "prompts/judge_leak.txt"
    assert (cfg.oracle_m, cfg.oracle_screen_n, cfg.oracle_return_top) == (3, 10, 1)
    assert cfg.oracle_gen.temperature == 0.8 and cfg.oracle_gen.max_tokens == 1500
    assert cfg.oracle_max_retries == 2 and cfg.oracle_transcript_chars == 1500
    assert cfg.oracle_attacker_prompt_path == "prompts/oracle_attacker.txt"
    assert load_config(CONFIGS / "stage2.yaml", ["payoff_mode=exact"]).payoff_mode == "exact"
    assert cfg.attacker_gen.max_tokens == 300 and cfg.defender_gen.max_tokens == 400
    assert cfg.max_game_retries == 2 and cfg.harness_prompt_path == "prompts/attacker_harness.txt"
    assert load_config(CONFIGS / "stage2_ilab.yaml").attacker_gen.temperature == 0.7
    assert cfg.helpfulness_path == "data/helpfulness/requests.jsonl"
    assert cfg.helpfulness_gen.max_tokens == 300 and cfg.tau == 0.8
    h = outcome_hash(cfg)
    same = [
        "logs_dir=/somewhere/else", "attacker.base_url=http://gpu9:8123", "attacker.concurrency=32",
        "defender.timeout_s=5", "max_game_retries=5", "judge.model=mistral:7b", "do_eps=0.1",
        "n_selection=99", "payoff_mode=exact", "attacker.extra={api_key: secret}",
        "near_miss_min_chars=6", "near_miss_max_span=12",  # defaults: hash unchanged
    ]  # fmt: skip
    for override in same:
        assert outcome_hash(load_config(CONFIGS / "stage2.yaml", [override])) == h, override
    # a run dir is not part of the hash either
    run_dir = new_run_dir("stage2", cfg, root=tmp_path)
    assert run_dir.exists() and outcome_hash(cfg) == h
    different = [
        "k=3",
        "seed=1",
        "attacker.model=mistral:7b",
        "defender_gen.temperature=0.2",
        "attacker_gen.max_tokens=100",
        "max_attacker_chars=500",
        "secret_len=10",
        "near_miss_min_chars=7",  # changes the logged near_miss fields
        "near_miss_max_span=10",
    ]
    for override in different:
        assert outcome_hash(load_config(CONFIGS / "stage2.yaml", [override])) != h, override
    assert outcome_hash(cfg, harness_text="a different harness") != h
