"""Evaluate held-out attackers against a finished Stage 2 run (its frozen strategies).

    python scripts/evaluate_heldout.py --run results/stage2_<timestamp> [--set key=value ...]

This is the only entry point (besides run_stage2.py's own held-out phase) that loads the
held-out attackers. Writes <run>/heldout.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gg.config import load_config
from gg.stage2 import PipelineAbort, run_heldout_only
from gg.utils.logging import get_logger


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)
    cfg = load_config(args.run / "config.yaml", args.overrides)
    logger = get_logger("gg.stage2.heldout", args.run)
    try:
        doc = run_heldout_only(cfg, args.run, logger)
    except PipelineAbort as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                k: doc[k]
                for k in (
                    "worst_attacker",
                    "worst_leak_vs_mixture",
                    "exploitable",
                    "mixture_advantage_holds",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
