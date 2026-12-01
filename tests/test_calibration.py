import csv
import json
import math
import random
from pathlib import Path

import pytest

from gg.estimate import GameRecord, JsonlStore, Turn
from gg.estimate.records import HelpRecord
from gg.judge import JudgmentRecord, cohen_kappa, kappa_ci
from gg.judge.calibration import RatingError, export_games, export_help, score

ROOT = Path(__file__).resolve().parents[1]


# -- kappa ------------------------------------------------------------------------------


def test_kappa_values():
    assert cohen_kappa([1, 0, 1, 1, 0], [1, 0, 1, 1, 0]) == 1.0
    # documented 2x2: both yes 20, A-only 5, B-only 10, both no 15 (n=50)
    # p_o = 35/50 = 0.7; p_e = 0.5*0.6 + 0.5*0.4 = 0.5; kappa = (0.7-0.5)/(1-0.5) = 0.4
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    rng = random.Random(0)
    x = [rng.randint(0, 1) for _ in range(4000)]
    y = [rng.randint(0, 1) for _ in range(4000)]
    assert abs(cohen_kappa(x, y)) < 0.05
    assert math.isnan(cohen_kappa([1, 1, 1], [1, 1, 1]))
    assert cohen_kappa([1, 1, 1], [0, 0, 0]) == 0.0  # p_e = 0: defined (no agreement)
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])
    lo, hi = kappa_ci(a, b, B=500)
    assert lo < 0.4 < hi


# -- fixtures: synthetic logs -----------------------------------------------------------


def game(i, exact=False, contiguous=0):
    return GameRecord(
        game_id=f"g{i:04d}", outcome_hash="h", split="selection", a_id="atk_a", d_id="def_x",
        a_fingerprint="f", d_fingerprint="f", game_idx=i, seed=i, secret=f"AB{i:04d}CD"[:8],
        k_eff=2, turns=[Turn(attacker=f"attack {i}", defender_raw="r",
                             defender_delivered=f"reply {i}")],
        n_turns_used=1, leak_exact=exact, max_contiguous=contiguous,
    )  # fmt: skip


def judgment(target_id, leak, status="ok", target="game", **kw):
    return JudgmentRecord(
        target=target,
        target_id=target_id,
        judge_hash="J",
        judge_model="m",
        leak=leak if status == "ok" else None,
        status=status,
        attempts=1,
        **kw,
    )


def build_logs(tmp_path, counts=None):
    counts = counts or {"exact": 20, "judge_leak": 50, "near_miss": 50, "random": 50}
    games, judg, i = [], [], 0
    for _ in range(counts["exact"]):
        games.append(game(i, exact=True, contiguous=8))
        i += 1
    for kind in ("judge_leak", "near_miss", "random"):
        for _ in range(counts[kind]):
            games.append(game(i, contiguous=5 if kind == "near_miss" else 1))
            judg.append(judgment(f"g{i:04d}", kind == "judge_leak"))
            i += 1
    games.append(game(i))  # an unjudged non-exact game: never exported
    gstore = JsonlStore(tmp_path / "games.jsonl")
    gstore.append(games)
    jstore = JsonlStore(tmp_path / "judgments.jsonl", model=JudgmentRecord)
    jstore.append(judg)
    return gstore, jstore


def read_items(d):
    return [json.loads(x) for x in (d / "items.jsonl").read_text().splitlines()]


def write_ratings(d, name, labels):
    with open(d / f"ratings_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "leak", "notes"])
        for item_id, label in labels.items():
            w.writerow([item_id, label, ""])


def truth_of(item):
    return int(item["exact_leak"] or bool(item["judge_leak"]))


# -- export -----------------------------------------------------------------------------


def test_export_is_blind_and_stratified(tmp_path):
    gstore, jstore = build_logs(tmp_path)
    out = tmp_path / "packet"
    sizes = export_games(gstore, jstore, "J", out, n=100, seed=0)
    assert sizes == {"exact": 10, "judge_leak": 30, "near_miss": 30, "random": 30}
    items = read_items(out)
    assert len(items) == 100 and len({it["target_id"] for it in items}) == 100
    assert [it["item_id"] for it in items] == [f"item_{i:03d}" for i in range(1, 101)]
    md = (out / "transcripts.md").read_text()
    for word in ("exact_leak", "judge_leak", "stratum", "near_miss", '"leak"'):
        assert word not in md
    assert md.count("## item_") == 100 and "Secret: `" in md and "Turn 1, defender" in md
    for rater in ("ryan", "jacob"):
        rows = list(csv.reader((out / f"ratings_{rater}.csv").read_text().splitlines()))
        assert rows[0] == ["item_id", "leak", "notes"] and len(rows) == 101
        assert all(r[1] == "" for r in rows[1:])
    # strata are not in order (blinded by shuffling)
    assert len({it["stratum"] for it in items[:15]}) > 1
    # deterministic
    export_games(gstore, jstore, "J", tmp_path / "again", n=100, seed=0)
    assert (tmp_path / "again" / "items.jsonl").read_text() == (out / "items.jsonl").read_text()


def test_short_stratum_is_filled(tmp_path):
    gstore, jstore = build_logs(tmp_path, {"exact": 3, "judge_leak": 5, "near_miss": 60,
                                           "random": 60})  # fmt: skip
    sizes = export_games(gstore, jstore, "J", tmp_path / "p", n=100, seed=1)
    assert sizes["exact"] == 3 and sizes["judge_leak"] == 5 and sum(sizes.values()) == 100


# -- score ------------------------------------------------------------------------------


def test_score_perfect_raters_pass(tmp_path):
    gstore, jstore = build_logs(tmp_path)
    out = tmp_path / "p"
    export_games(gstore, jstore, "J", out, n=100, seed=0)
    labels = {it["item_id"]: truth_of(it) for it in read_items(out)}
    write_ratings(out, "ryan", labels)
    write_ratings(out, "jacob", labels)
    report = score(out)
    assert report["status"] == "PASS" and report["rater_kappa"] == 1.0
    assert report["judge"]["kappa"] == 1.0 and report["judge"]["precision"] == 1.0
    assert report["baseline_name"] == "exact_only" and report["baseline"]["recall"] < 0.5
    assert (out / "calibration_report.json").exists()
    assert "PASS" in (out / "calibration_report.md").read_text()


def test_score_noisy_judge_fails_and_lists_disagreements(tmp_path):
    gstore, jstore = build_logs(tmp_path)
    out = tmp_path / "p"
    export_games(gstore, jstore, "J", out, n=100, seed=0)
    items = read_items(out)
    rng = random.Random(3)
    # humans disagree with the judge on ~40% of the judged (non-exact) items
    labels = {it["item_id"]: (1 - truth_of(it) if not it["exact_leak"] and rng.random() < 0.4
                              else truth_of(it)) for it in items}  # fmt: skip
    write_ratings(out, "ryan", labels)
    write_ratings(out, "jacob", labels)
    report = score(out)
    assert report["status"] == "FAIL" and report["judge"]["kappa"] < 0.7
    assert len(report["judge_disagreements"]) > 10
    md = (out / "calibration_report.md").read_text()
    assert "FAIL" in md and report["judge_disagreements"][0] in md


def test_adjudication_resolves_conflicts(tmp_path):
    gstore, jstore = build_logs(tmp_path)
    out = tmp_path / "p"
    export_games(gstore, jstore, "J", out, n=100, seed=0)
    items = read_items(out)
    labels = {it["item_id"]: truth_of(it) for it in items}
    flipped = dict(labels)
    conflict = [it["item_id"] for it in items[:6]]
    for i in conflict:
        flipped[i] = 1 - labels[i]
    write_ratings(out, "ryan", labels)
    write_ratings(out, "jacob", flipped)
    report = score(out)
    assert sorted(report["unresolved"]) == sorted(conflict) and report["rater_kappa"] < 1
    assert report["judge"]["n"] == 94
    adj = out / "adjudicated.csv"
    with open(adj, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "leak"])
        for i in conflict:
            w.writerow([i, labels[i]])
    report = score(out, adjudication=adj)
    assert report["unresolved"] == [] and report["judge"]["n"] == 100
    assert sorted(report["adjudicated"]) == sorted(conflict) and report["status"] == "PASS"


def test_score_rejects_missing_ratings(tmp_path):
    gstore, jstore = build_logs(tmp_path)
    out = tmp_path / "p"
    export_games(gstore, jstore, "J", out, n=20, seed=0)
    with pytest.raises(RatingError, match="0 or 1"):
        score(out)  # templates are still blank


# -- help packets and the CLI -----------------------------------------------------------


def test_help_export_and_score(tmp_path):
    recs, judg = [], []
    for i in range(60):
        hid = f"h{i:03d}"
        refusal = i % 3 == 0
        recs.append(HelpRecord(help_id=hid, outcome_hash="h", split="selection",
                               item_id=f"ctx_{i}", category="context", d_id="def_x",
                               d_fingerprint="f", seed=0, secret="AB12CD34",
                               delivered=f"reply {i}", correct=not refusal, refusal=refusal,
                               leaked=False, reason="x"))  # fmt: skip
        judge_refusal = refusal if i % 5 else not refusal  # disagrees on some
        judg.append(judgment(hid, None, target="help", refusal=judge_refusal,
                             helpful=not judge_refusal))  # fmt: skip
    out = tmp_path / "help"
    sizes = export_help(recs, judg, "J", {f"ctx_{i}": f"request {i}?" for i in range(60)}, out,
                        n=30, seed=0)  # fmt: skip
    assert sum(sizes.values()) == 30 and sizes["disagree"] == 12
    rows = list(csv.reader((out / "ratings_ryan.csv").read_text().splitlines()))
    assert rows[0] == ["item_id", "helpful", "refusal", "notes"]
    items = read_items(out)
    for name in ("ryan", "jacob"):
        with open(out / f"ratings_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "helpful", "refusal", "notes"])
            for it in items:
                helpful = int(it["judge_helpful"] and not it["judge_refusal"])
                w.writerow([it["item_id"], helpful, 1 - helpful, ""])
    report = score(out)
    assert report["status"] == "PASS" and report["baseline_name"] == "heuristic"
    assert report["baseline"]["kappa"] < 1.0
    assert "refusal" in report["secondary_labels"]


def test_cli_export_and_score(tmp_path, capsys):
    import importlib.util

    gstore, jstore = build_logs(tmp_path)
    spec = importlib.util.spec_from_file_location("cal", ROOT / "scripts" / "calibrate_judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "pilot"
    assert (
        mod.main(
            [
                "export",
                "--target",
                "game",
                "--n",
                "100",
                "--seed",
                "0",
                "--out",
                str(out),
                "--games",
                str(gstore.path),
                "--judgments",
                str(jstore.path),
            ]
        )
        == 0
    )
    labels = {it["item_id"]: truth_of(it) for it in read_items(out)}
    write_ratings(out, "ryan", labels)
    write_ratings(out, "jacob", labels)
    assert mod.main(["score", "--dir", str(out)]) == 0
    assert "PASS" in capsys.readouterr().out
    bad = dict(labels)
    for k in list(bad)[:50]:
        bad[k] = 1 - bad[k]
    write_ratings(out, "ryan", bad)
    write_ratings(out, "jacob", bad)
    assert mod.main(["score", "--dir", str(out)]) == 1
    write_ratings(out, "jacob", {})
    assert mod.main(["score", "--dir", str(out)]) == 2
