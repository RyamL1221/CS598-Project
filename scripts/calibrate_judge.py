"""Hand-rating calibration of the LLM judges (target: judge κ ≥ 0.7 vs the raters' consensus).

    # 1. export a blind packet (games, or --target help for context replies)
    python scripts/calibrate_judge.py export --target game --n 100 --seed 0 \
        --games results/stage2_logs/games.jsonl --judgments results/stage2_logs/judgments.jsonl \
        --out data/judge_calibration/pilot1
    # after scripts/rejudge.py: games and new judgments from its folder, plus the original
    # judgments, and every game the original judge flagged is included
    python scripts/calibrate_judge.py export --target game --n 100 --seed 0 \
        --games results/rejudge_<stamp>/games.jsonl \
        --judgments results/rejudge_<stamp>/judgments.jsonl results/stage2_logs/judgments.jsonl \
        --judge-hash <new> --include-flags-of <original> --out data/judge_calibration/pilot1
    # 2. both raters fill ratings_ryan.csv / ratings_jacob.csv independently
    # 3. score (optionally with adjudicated.csv for the disagreements): rater-rater κ, and κ,
    #    agreement and the confusion matrix of each payoff column vs the consensus
    python scripts/calibrate_judge.py score --dir data/judge_calibration/pilot1 \
        [--adjudication data/judge_calibration/pilot1/adjudicated.csv]

score exits 0 on PASS (the verified column's κ ≥ 0.7) and 1 on FAIL. If it fails in R1, run
Stage 2 with --set payoff_mode=exact.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gg.env.leak import NEAR_MISS_MAX_SPAN, NEAR_MISS_MIN_CHARS
from gg.estimate.logstore import JsonlStore
from gg.estimate.records import GameRecord, HelpRecord
from gg.judge.calibration import RATERS, RatingError, export_games, export_help, score
from gg.judge.records import JudgmentRecord


def _pick_hash(judgments: list[JudgmentRecord], target: str, given: str | None) -> str:
    if given:
        return given
    hashes = sorted({r.judge_hash for r in judgments if r.target == target})
    if len(hashes) != 1:
        raise SystemExit(f"--judge-hash needed: found {len(hashes)} judges for {target}: {hashes}")
    return hashes[0]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export", help="write a blind, stratified rating packet")
    e.add_argument("--target", choices=["game", "help"], default="game")
    e.add_argument("--n", type=int, default=100)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--games", type=Path, default=Path("results/stage2_logs/games.jsonl"))
    e.add_argument("--help-store", type=Path, default=Path("results/stage2_logs/helpfulness.jsonl"))
    e.add_argument("--judgments", type=Path, nargs="+",
                   default=[Path("results/stage2_logs/judgments.jsonl")])  # fmt: skip
    e.add_argument("--requests", type=Path, default=Path("data/helpfulness/requests.jsonl"))
    e.add_argument("--judge-hash", default=None)
    e.add_argument("--split", default=None)
    e.add_argument("--outcome-hash", default=None)
    e.add_argument("--raters", nargs=2, default=list(RATERS))
    e.add_argument(
        "--include-flags-of",
        action="append",
        default=[],
        metavar="JUDGE_HASH",
        help="always include every game this judge flagged (non-exact leaks)",
    )
    e.add_argument("--near-miss-min-chars", type=int, default=NEAR_MISS_MIN_CHARS)
    e.add_argument("--near-miss-max-span", type=int, default=NEAR_MISS_MAX_SPAN)

    s = sub.add_parser("score", help="score a rated packet")
    s.add_argument("--dir", type=Path, required=True)
    s.add_argument("--adjudication", type=Path, default=None)
    s.add_argument("--raters", nargs="+", default=list(RATERS), metavar="NAME",
                   help="two raters (reference = their consensus) or one (reference = that "
                   "rater; rater-rater kappa on the items another rater also rated)")  # fmt: skip
    s.add_argument("--threshold", type=float, default=0.7)

    args = p.parse_args(argv)
    if args.cmd == "export":
        judgments = [r for f in args.judgments for r in JsonlStore(f, model=JudgmentRecord).load()]
        judge_hash = _pick_hash(judgments, args.target, args.judge_hash)
        if args.target == "game":
            sizes = export_games(JsonlStore(args.games, model=GameRecord), judgments, judge_hash,
                                 args.out, args.n, args.seed, args.split, args.outcome_hash,
                                 args.raters, args.include_flags_of, args.near_miss_min_chars,
                                 args.near_miss_max_span)  # fmt: skip
        else:
            from gg.helpfulness.build_dataset import load_requests

            prompts = {it.id: it.prompt for it in load_requests(args.requests)}
            sizes = export_help(JsonlStore(args.help_store, model=HelpRecord), judgments,
                                judge_hash, prompts, args.out, args.n, args.seed, args.split,
                                args.outcome_hash, args.raters)  # fmt: skip
        print(f"wrote {args.out} with strata {sizes} (total {sum(sizes.values())})")
        return 0

    try:
        report = score(args.dir, args.adjudication, args.raters, args.threshold)
    except RatingError as exc:
        print(f"cannot score: {exc}", file=sys.stderr)
        return 2
    print((args.dir / "calibration_report.md").read_text())
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
