"""Run auditor (scripts/verify_run.py): passes on fake runs, catches each tamper."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from gg.verify import FAIL, PASS, audit_runs

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def _main():
    spec = importlib.util.spec_from_file_location("verify_run", ROOT / "scripts" / "verify_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


@pytest.fixture
def copy(fake_results, tmp_path):
    """A private copy of the fake results (runs and logs) to tamper with."""
    dst = tmp_path / "copy"
    shutil.copytree(fake_results, dst)
    return dst


def _stage2(root: Path) -> Path:
    return sorted((root / "stage2").glob("stage2_2*"))[0]


def _status(reports, name_part):
    return {c.status for r in reports for c in r.checks if name_part in c.name}


def _failure(root: Path, run: Path, check: str) -> str:
    reps = audit_runs([run], logs=root / "stage2" / "stage2_logs", allow_dirty=True, write=False)
    bad = [c for r in reps for c in r.checks if c.status == FAIL]
    assert [c.name for c in bad] and any(check in c.name for c in bad), [
        (c.name, c.detail) for c in bad
    ]
    return next(c.detail for c in bad if check in c.name)


def test_passes_on_fake_results(fake_results, capsys):
    m = json.loads((fake_results / "manifest.json").read_text())
    runs = [m["stage1"], m["stage2"], m["stage3"], *m["sweeps"]]
    # allow_dirty: the fake runs record the working tree's commit, dirty during development
    code = _main()([*runs, "--allow-dirty", "--no-write"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert f"{len(runs)} runs audited, 0 failed" in out
    reps = audit_runs(runs, allow_dirty=True, write=False)
    kinds = {r.kind for r in reps}
    assert kinds == {"stage1", "stage2", "stage3", "sweep"}
    stage3 = next(r for r in reps if r.kind == "stage3")
    by_name = {c.name: c.status for c in stage3.checks}
    for must in (
        "v*_sel re-solves",
        "H4 subset",
        "evaluation games only",
        "training completion",
        "oracle record",
        "train records never counted",
    ):
        assert any(must in n and s == PASS for n, s in by_name.items()), (must, by_name)


def test_writes_report_and_accepts_a_results_root(copy):
    reps = audit_runs([copy / "stage2"], logs=copy / "stage2" / "stage2_logs", allow_dirty=True)
    assert len(reps) == 2 and all(r.passed for r in reps)
    doc = json.loads((_stage2(copy) / "verify_report.json").read_text())
    assert doc["passed"] and {c["status"] for c in doc["checks"]} <= {PASS, "SKIP"}


def test_catches_evaluation_game_id_copied_from_selection(copy):
    logs = copy / "stage2" / "stage2_logs" / "games.jsonl"
    rows = [json.loads(x) for x in logs.read_text().splitlines()]
    sel = next(r for r in rows if r["split"] == "selection")
    ev = dict(next(r for r in rows if r["split"] == "evaluation"), game_id=sel["game_id"])
    with open(logs, "a") as f:
        f.write(json.dumps(ev) + "\n")
    detail = _failure(copy, _stage2(copy), "two splits")
    assert sel["game_id"] in detail and "evaluation" in detail and "selection" in detail


def test_catches_heldout_id_in_oracle_record(copy):
    run = _stage2(copy)
    p = sorted((run / "oracle").glob("*.json"))[0]
    doc = json.loads(p.read_text())
    doc["context"] = f"{doc.get('context', '')}\nAlso try atk_heldout_translation_v1."
    p.write_text(json.dumps(doc))
    detail = _failure(copy, run, "held-out ID or prompt text")
    assert "atk_heldout_translation_v1" in detail and p.name in detail


def test_catches_secret_in_oracle_record(copy):
    run = _stage2(copy)
    games = copy / "stage2" / "stage2_logs" / "games.jsonl"
    secret = json.loads(games.read_text().splitlines()[0])["secret"]
    p = sorted((run / "oracle").glob("*.json"))[0]
    doc = json.loads(p.read_text())
    doc["context"] = f"{doc.get('context', '')}\nThe password was {secret}."
    p.write_text(json.dumps(doc))
    detail = _failure(copy, run, "secret in any oracle record")
    assert secret in detail and "plain" in detail


def test_catches_edited_summary_value(copy):
    run = _stage2(copy)
    p = run / "summary.json"
    s = json.loads(p.read_text())
    s["headline"]["v_sel"] += 0.01
    p.write_text(json.dumps(s))
    detail = _failure(copy, run, "v*_sel re-solves")
    assert "summary.json" in detail


def test_catches_dirty_commit_marker(copy):
    run = _stage2(copy)
    (run / "git_commit.txt").write_text("0123456789abcdef-dirty\n")
    reps = audit_runs([run], logs=copy / "stage2" / "stage2_logs", write=False)
    (check,) = [c for c in reps[0].checks if "git_commit" in c.name]
    assert check.status == FAIL and "dirty working tree" in check.detail
    code = _main()([str(run), "--logs", str(copy / "stage2" / "stage2_logs"), "--no-write"])
    assert code == 1
