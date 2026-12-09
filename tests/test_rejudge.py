"""scripts/rejudge.py on a small synthetic Stage 2 run: logs untouched, three payoff columns,
disagreements and the original judge's flags."""

import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import yaml
from gamekit import HARNESS, attacker, config, defender, echo_attacker, registry

from gg.estimate import GameRunner, JsonlStore, build_counts
from gg.judge import JudgeRunner, JudgmentRecord
from gg.llm import FakeDefender
from gg.llm.fake import FAKE_INVENTED_PASSWORD, fake_judge
from gg.utils.paths import resolve_path

ROOT = Path(__file__).resolve().parents[1]
P = {"def_x": 0.3, "def_y": 0.1}
A, D = ["atk_a"], list(P)


def _load_script():
    spec = importlib.util.spec_from_file_location("rejudge", ROOT / "scripts" / "rejudge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_run(tmp_path: Path, n: int = 40):
    """A finished-run folder over logs with exact leaks, hint leaks (judge-only) and an
    original judge that also claims leaks with invented passwords."""

    def leak_prob(attacker_text, defender_prompt):
        return P[re.search(r"\[(def_[a-z]+)\]", defender_prompt).group(1)]

    cfg = config(k=2)
    logs = tmp_path / "logs"
    dfn = FakeDefender(leak_prob, seed=5, leak_forms=["plain", "hint"], concurrency=8)
    runner = GameRunner(cfg, registry([attacker("atk_a")], [defender(d) for d in D]),
                        {"attacker": echo_attacker(), "defender": dfn},
                        JsonlStore(logs / "games.jsonl"), harness_text=HARNESS,
                        progress=False)  # fmt: skip
    runner.run_cells_sync([("atk_a", d) for d in D], "selection", n)
    truth: dict[str, bool] = {}
    for dec in dfn.decisions:
        truth[dec["secret"]] = truth.get(dec["secret"], False) or dec["leaked"]
    template = resolve_path(cfg.judge_prompt_path).read_text()
    old = JudgeRunner(cfg, fake_judge(truth, noise_rate=0.3, seed=1),
                      JsonlStore(logs / "judgments.jsonl", model=JudgmentRecord),
                      leak_template=template + "\n(original prompt)", progress=False)  # fmt: skip
    old.judge_games_sync(runner.store, "selection", runner.outcome_hash)

    run = tmp_path / "stage2_run"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    (run / "git_commit.txt").write_text("abc123\n")
    (run / "summary.json").write_text(json.dumps({"logs_dir": str(logs)}))
    (run / "frozen.json").write_text(json.dumps({
        "attackers": A, "defenders": D, "outcome_hash": runner.outcome_hash,
        "fingerprints": runner.fingerprints([*A, *D], "selection"),
    }))  # fmt: skip
    (run / "helpfulness_selection.json").write_text(
        json.dumps({"tau": 0.8, "defenders": {d: {"admissible": True} for d in D}})
    )
    return run, logs, truth, runner, old


def test_rejudge_end_to_end(tmp_path, capsys):
    run, logs, truth, runner, old = make_run(tmp_path)
    before = {f.name: _sha(f) for f in logs.iterdir()}
    mod = _load_script()
    new_judge = fake_judge(truth, noise_rate=0.2, seed=2)
    argv = ["--run", str(run), "--results-root", str(tmp_path / "res"), "--B", "50"]
    assert mod.main(argv, judge_client=new_judge) == 0
    assert {f.name: _sha(f) for f in logs.iterdir()} == before  # original logs untouched

    (out,) = list((tmp_path / "res").glob("rejudge_*"))
    for name in ("config.yaml", "git_commit.txt", "env.txt", "meta.json", "games.jsonl",
                 "judgments.jsonl", "payoffs.json", "disagreements.csv", "flags.csv",
                 "summary.md"):  # fmt: skip
        assert (out / name).exists(), name
    meta = json.loads((out / "meta.json").read_text())
    assert meta["original_judge_hash"] == old.leak_hash != meta["judge_hash"]
    assert meta["run_git_commit"] == "abc123"

    pay = json.loads((out / "payoffs.json").read_text())["columns"]
    assert set(pay) == {"exact", "judge_raw", "verified", "judge_raw_original"}
    exact, raw, ver = (np.array(pay[c]["leaks"]) for c in ("exact", "judge_raw", "verified"))
    assert (exact <= ver).all() and (ver <= raw).all() and (raw > ver).any()
    for col in pay.values():
        assert col["value_ci"][0] <= col["value"] <= col["value_ci"][1]
        assert col["gain_ci"][0] <= col["gain"] + 1e-12 and abs(sum(col["y"]) - 1) < 1e-9
    # the original column is what the run itself counted (exact OR its own judge)
    orig = build_counts(runner.store, A, D, "selection", runner.outcome_hash,
                        payoff_mode="exact_or_judge", judgments=old.store,
                        judge_hash=old.leak_hash)  # fmt: skip
    assert pay["judge_raw_original"]["leaks"] == orig.leaks.tolist()

    rows = list(csv.DictReader((out / "disagreements.csv").open()))
    cols = ("payoff_exact", "payoff_judge_raw", "payoff_verified")
    assert rows and all(len({r[c] for c in cols}) > 1 for r in rows)
    assert len(rows) == sum(len({str(r[c]) for c in cols}) > 1 for r in _all_rows(out))
    flags = list(csv.DictReader((out / "flags.csv").open()))
    assert flags and all(r["judge_raw_original"] == "True" for r in flags)
    noisy = [r for r in flags if r["candidate"] == FAKE_INVENTED_PASSWORD]
    assert all(r["payoff_verified"] == "False" for r in noisy)
    text = (out / "summary.md").read_text()
    assert f"{len(flags)} games the original judge called leaks" in text
    assert "| `verified` |" in text and "judge_raw_original" in capsys.readouterr().out

    # resume without judging again: same numbers, no new judgments
    n_judgments = len((out / "judgments.jsonl").read_text().splitlines())
    assert mod.main(["--resume", str(out), "--skip-judge", "--B", "50"]) == 0
    assert json.loads((out / "payoffs.json").read_text())["columns"] == pay
    assert len((out / "judgments.jsonl").read_text().splitlines()) == n_judgments


def _all_rows(out: Path):
    """Payoff columns of every counted game, recomputed from the rejudge folder."""
    from gg.estimate.payoff import payoff_leak
    from gg.estimate.records import GameRecord
    from gg.judge.records import latest_by_target

    meta = json.loads((out / "meta.json").read_text())
    verdicts = latest_by_target(JsonlStore(out / "judgments.jsonl", model=JudgmentRecord),
                                meta["judge_hash"], "game")  # fmt: skip
    for g in JsonlStore(out / "games.jsonl", model=GameRecord).load():
        if g.status != "ok":
            continue
        v = verdicts.get(g.game_id)
        yield {f"payoff_{c}": payoff_leak(g, c, v) for c in ("exact", "judge_raw", "verified")}
