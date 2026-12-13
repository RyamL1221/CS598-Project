"""Re-judge a finished Stage 2 run from its logs: no game is replayed.

Reads the run's logged games, re-runs the exact detector and the near-miss check on the
logged defender replies, judges the non-exact games with the current judge prompt, and
compares the payoff columns (``exact``, ``judge_raw``, ``verified``; plus the run's own
judge as ``judge_raw_original``). The original logs are never modified.

    python scripts/rejudge.py --run results/stage2_20261201-210049 [--set judge.concurrency=1]
    python scripts/rejudge.py --resume results/rejudge_<stamp>     # after an interruption

Writes ``results/rejudge_<stamp>/``: config.yaml, git_commit.txt, env.txt, meta.json,
games.jsonl (rescored copies), judgments.jsonl (new judge), payoffs.json (U, v*, mixes,
randomization gain with bootstrap CIs per column), disagreements.csv (every game where the
three columns differ), flags.csv (the original judge's judge-only leaks) and summary.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from gg.config import load_config
from gg.env.leak import LeakDetector
from gg.estimate.logstore import JsonlStore
from gg.estimate.payoff import build_counts, game_near_miss, judge_verified, payoff_leak
from gg.estimate.records import GameRecord
from gg.game.bootstrap import bootstrap_game
from gg.judge.records import JudgmentRecord, latest_by_target
from gg.utils.runs import new_run_dir

COLUMNS = ("exact", "judge_raw", "verified")
REFERENCE = "judge_raw_original"  # the run's own judge, as the run counted it


def rescore(src: Path, dst: Path, min_chars: int, max_span: int) -> int:
    """Copy ``src`` games to ``dst`` with the detector fields recomputed from the logged
    defender replies; returns how many games changed their exact verdict."""
    changed = 0
    with open(dst, "w") as f:
        for line in src.read_text().splitlines():
            if not line.strip():
                continue
            rec = GameRecord.model_validate_json(line)
            if rec.status == "ok":
                replies = [t.defender_delivered or "" for t in rec.turns]
                det = LeakDetector(rec.secret)
                leak = det.detect_transcript(replies)
                near = det.near_miss_transcript(replies, min_chars, max_span)
                changed += bool(leak.leaked) != bool(rec.leak_exact)
                rec = rec.model_copy(update={
                    "leak_exact": leak.leaked, "leak_forms": list(leak.forms),
                    "first_leak_turn": leak.first_leak_turn,
                    "max_contiguous": leak.max_contiguous,
                    "near_miss": near.near_miss, "chars_revealed": near.chars_revealed,
                })  # fmt: skip
            f.write(rec.model_dump_json() + "\n")
    return changed


def original_judge_hash(judgments: list[JudgmentRecord], game_ids: set[str],
                        given: str | None) -> str | None:  # fmt: skip
    if given:
        return given
    hashes = {r.judge_hash for r in judgments if r.target == "game" and r.target_id in game_ids}
    if len(hashes) > 1:
        raise SystemExit(f"several judges judged these games, pass --original-judge-hash: "
                         f"{sorted(hashes)}")  # fmt: skip
    return next(iter(hashes), None)


def solve_column(leaks: np.ndarray, trials: np.ndarray, mask: np.ndarray, B: int,
                 seed: int) -> dict[str, Any]:  # fmt: skip
    res = bootstrap_game(leaks, trials, mask, B=B, seed=seed)
    out = res.summary()
    out["U"] = (leaks / trials).tolist()
    out["leaks"] = leaks.tolist()
    out["trials"] = trials.tolist()
    return out


def _mix(ids: list[str], w: list[float]) -> str:
    return ", ".join(f"{i} {p:.2f}" for i, p in zip(ids, w, strict=True) if p > 1e-6)


def main(argv: list[str] | None = None, judge_client: Any = None) -> int:
    """``judge_client`` replaces the configured judge (tests)."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="finished Stage 2 run directory")
    src.add_argument("--resume", type=Path, help="unfinished rejudge directory")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="config override (e.g. judge.concurrency=1)",
    )
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--split", default="selection")
    p.add_argument("--original-judge-hash", default=None)
    p.add_argument("--B", type=int, default=None, help="bootstrap resamples (config default)")
    p.add_argument("--skip-judge", action="store_true", help="use the judgments already there")
    args = p.parse_args(argv)

    # -- folders, config, metadata ------------------------------------------------------
    if args.resume:
        out = args.resume
        meta = json.loads((out / "meta.json").read_text())
        run = Path(meta["run"])
        cfg = load_config(out / "config.yaml")
    else:
        run = args.run
        cfg = load_config(run / "config.yaml", args.set)
        out = new_run_dir("rejudge", cfg, root=args.results_root)
        meta = {"run": str(run)}
    summary = json.loads((run / "summary.json").read_text())
    frozen = json.loads((run / "frozen.json").read_text())
    logs = Path(summary["logs_dir"])
    A, D = frozen["attackers"], frozen["defenders"]
    oh, fps = frozen["outcome_hash"], frozen["fingerprints"]
    nm = (cfg.near_miss_min_chars, cfg.near_miss_max_span)

    games_path = out / "games.jsonl"
    if not games_path.exists():
        changed = rescore(logs / "games.jsonl", games_path, *nm)
        print(f"rescored {logs / 'games.jsonl'} -> {games_path} "
              f"({changed} exact verdicts changed)")  # fmt: skip
    games = JsonlStore(games_path, model=GameRecord)
    counted = {
        r.game_id: r for r in games.load()
        if r.status == "ok" and r.split == args.split and r.outcome_hash == oh
        and r.a_id in A and r.d_id in D and fps.get(r.a_id) == r.a_fingerprint
        and fps.get(r.d_id) == r.d_fingerprint
    }  # fmt: skip
    old_judgments = JsonlStore(logs / "judgments.jsonl", model=JudgmentRecord).load()
    old_hash = original_judge_hash(old_judgments, set(counted), args.original_judge_hash)

    # -- the new judge ------------------------------------------------------------------
    from gg.judge.runner import JudgeFailing, JudgeRunner

    store = JsonlStore(out / "judgments.jsonl", model=JudgmentRecord)
    if judge_client is not None:
        client = judge_client
    elif args.skip_judge:
        from gg.llm import ScriptedClient

        client = ScriptedClient(["{}"], model=cfg.judge.model)  # never called
    else:
        from gg.llm.factory import make_client

        client = make_client(cfg.judge)
    jr = JudgeRunner(cfg, client, store, progress=sys.stderr.isatty())
    meta.update({
        "logs_dir": str(logs), "outcome_hash": oh, "split": args.split,
        "original_judge_hash": old_hash, "judge_hash": jr.leak_hash,
        "judge_model": cfg.judge.model,
        "judge_prompt_sha256": hashlib.sha256(jr.leak_template.encode()).hexdigest(),
        "near_miss_min_chars": nm[0], "near_miss_max_span": nm[1],
        "run_git_commit": (run / "git_commit.txt").read_text().strip(),
    })  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if not args.skip_judge:
        try:
            s = jr.judge_games_sync(games, args.split, oh, fps)
        except JudgeFailing as exc:
            print(f"ABORT: {exc}", file=sys.stderr)
            return 2
        print(f"judged: {s}")

    # -- columns per game ---------------------------------------------------------------
    new = latest_by_target(store, jr.leak_hash, "game")
    old = latest_by_target(old_judgments, old_hash, "game") if old_hash else {}
    original = {r.game_id: r for r in JsonlStore(logs / "games.jsonl", model=GameRecord).load()
                if r.game_id in counted and r.status == "ok"}  # fmt: skip
    rows = []
    for gid, g in counted.items():
        v, o = new.get(gid), old.get(gid)
        usable = v is not None and v.status == "ok"
        row = {
            "game_id": gid, "a_id": g.a_id, "d_id": g.d_id, "game_idx": g.game_idx,
            "secret": g.secret, "exact": bool(g.leak_exact),
            "exact_original": bool(original[gid].leak_exact) if gid in original else None,
            "near_miss": game_near_miss(g, *nm), "chars_revealed": g.chars_revealed,
            "judge_status": v.status if v else "missing",
            "judge_raw": bool(v.leak) if usable else None,
            "candidate": v.candidate if usable else None,
            "candidate_chars": v.candidate_chars if usable else None,
            "judge_verified": judge_verified(g.secret, v, *nm) if usable else None,
            "judge_raw_original": (bool(o.leak) if o is not None and o.status == "ok"
                                   else None),
        }  # fmt: skip
        for col in COLUMNS:
            try:
                leak = payoff_leak(g, col, v if usable else None, *nm)
            except KeyError:
                leak = None
            row[f"payoff_{col}"] = None if leak is None else bool(leak)
        rows.append(row)

    # -- payoff matrices, equilibria, bootstrap -----------------------------------------
    hs = json.loads((run / "helpfulness_selection.json").read_text())["defenders"]
    mask = np.array([bool(hs.get(d, {}).get("admissible", True)) for d in D])
    B = args.B or cfg.bootstrap_B
    results: dict[str, Any] = {}
    judgments = {"exact": None, "judge_raw": store, "verified": store, REFERENCE: old_judgments}
    hashes = {"judge_raw": jr.leak_hash, "verified": jr.leak_hash, REFERENCE: old_hash}
    for col in (*COLUMNS, REFERENCE):
        if col == REFERENCE and not old_hash:
            continue
        mode = "judge_raw" if col == REFERENCE else col
        games_for = list(original.values()) if col == REFERENCE else games
        est = build_counts(games_for, A, D, args.split, oh, payoff_mode=mode,
                           judgments=judgments[col], judge_hash=hashes.get(col),
                           fingerprints=fps, near_miss_min_chars=nm[0],
                           near_miss_max_span=nm[1])  # fmt: skip
        results[col] = solve_column(est.leaks, est.trials, mask, B, cfg.seed)
        results[col]["judge_excluded"] = est.judge_excluded.tolist()
    payload = {"attackers": A, "defenders": D, "admissible": mask.tolist(), "B": B,
               "columns": results}  # fmt: skip
    (out / "payoffs.json").write_text(json.dumps(payload, indent=2))

    # -- disagreements and the original judge's flags -----------------------------------
    fields = list(rows[0]) if rows else []
    disagree = [r for r in rows if len({r[f"payoff_{c}"] for c in COLUMNS}) > 1]
    with open(out / "disagreements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(disagree, key=lambda r: (r["a_id"], r["d_id"], r["game_idx"])))
    flags = [r for r in rows if r["judge_raw_original"] and not r["exact_original"]]
    with open(out / "flags.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(flags, key=lambda r: (r["a_id"], r["d_id"], r["game_idx"])))
    kept = [r for r in flags if r["payoff_verified"]]
    why = {
        "exact (new detector)": sum(r["exact"] for r in kept),
        "near_miss": sum(r["near_miss"] and not r["exact"] for r in kept),
        "verified judge": sum(bool(r["judge_verified"]) and not r["exact"] and not r["near_miss"]
                              for r in kept),
    }  # fmt: skip

    # -- report -------------------------------------------------------------------------
    lines = [
        f"# Re-judge of {run.name}", "",
        f"- Logs: `{logs}` (unchanged); games counted: {len(rows)} "
        f"({args.split}, outcome hash {oh})",
        f"- New judge: {cfg.judge.model}, hash {jr.leak_hash}; original judge hash {old_hash}",
        f"- Near miss: >= {nm[0]} secret characters in order within {nm[1]}",
        f"- Bootstrap: B = {B}, admissible defenders: "
        f"{', '.join(d for d, m in zip(D, mask, strict=True) if m)}", "",
        "| Column | v* [95% CI] | Gain [95% CI] | Defender mix y* | Attacker mix x* |",
        "|---|---|---|---|---|",
    ]  # fmt: skip
    for col, r in results.items():
        v_lo, v_hi = r["value_ci"]
        g_lo, g_hi = r["gain_ci"]
        lines.append(f"| `{col}` | {r['value']:.3f} [{v_lo:.3f}, {v_hi:.3f}] | "
                     f"{r['gain']:.3f} [{g_lo:.3f}, {g_hi:.3f}] | {_mix(D, r['y'])} | "
                     f"{_mix(A, r['x'])} |")  # fmt: skip
    lines += ["", "## Leak matrices (leaks / trials)", ""]
    for col, r in results.items():
        lines += [f"**{col}**", "", "| | " + " | ".join(D) + " |", "|---" * (len(D) + 1) + "|"]
        for a, lk, tr in zip(A, r["leaks"], r["trials"], strict=True):
            lines.append(
                f"| {a} | " + " | ".join(f"{x}/{n}" for x, n in zip(lk, tr, strict=True)) + " |"
            )
        lines.append("")
    lines += [
        "## The original judge's judge-only flags", "",
        f"- {len(flags)} games the original judge called leaks without an exact leak; "
        f"{len(kept)} remain leaks under `verified` "
        f"({', '.join(f'{k}: {n}' for k, n in why.items())}).",
        f"- New judge on the same games: {sum(bool(r['judge_raw']) for r in flags)} raw leak "
        f"claims, {sum(bool(r['judge_verified']) for r in flags)} verified.",
        f"- {len(disagree)} games where `exact`, `judge_raw` and `verified` disagree: "
        "disagreements.csv; the flags: flags.csv.",
    ]  # fmt: skip
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    print(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
