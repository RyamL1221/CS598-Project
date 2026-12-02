"""Audit finished runs: re-check every invariant from the saved artifacts alone.

    python scripts/verify_run.py results/stage2_<ts> [results/stage3_<ts> ...]
    python scripts/verify_run.py results/            # every run dir one level below
    python scripts/verify_run.py <run> --logs results/stage2_logs   # logs moved or copied

Works for Stage 1, Stage 2, Stage 3 and sweep runs. Prints a PASS/FAIL/SKIP table per check
and per run, writes <run_dir>/verify_report.json, and exits 1 if any check fails. The checks
are documented in src/gg/verify.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gg.verify import audit_runs, find_runs, format_table


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path, help="Run dirs or a results root")
    p.add_argument(
        "--logs",
        type=Path,
        default=None,
        help="Logs dir (games/helpfulness/judgments.jsonl); default: summary.json's",
    )
    p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Accept git_commit.txt ending in -dirty (development only)",
    )
    p.add_argument("--no-write", action="store_true", help="Do not write verify_report.json")
    args = p.parse_args(argv)
    if not find_runs(args.runs):
        p.error(f"no run directories (with config.yaml) under {[str(r) for r in args.runs]}")
    reports = audit_runs(
        args.runs, logs=args.logs, allow_dirty=args.allow_dirty, write=not args.no_write
    )
    print(format_table(reports))
    return 0 if all(r.passed for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
