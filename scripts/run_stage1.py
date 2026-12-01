"""Stage 1: validate the game-theory pipeline on the synthetic 25×25 game.

    python scripts/run_stage1.py --config configs/stage1.yaml --seed 0 [--quick]

Writes matrices, equilibrium, double-oracle logs, protocol demo, coverage study, commitment
and τ-sweep tables, summary.{json,md} and figures/ into a new run directory. Exits non-zero
if any required check fails.
"""

from __future__ import annotations

import sys

from gg.synthetic.pipeline import run_pipeline
from gg.utils.cli import setup_run


def main(argv: list[str] | None = None) -> int:
    cfg, run_dir, logger = setup_run("stage1", argv)
    summary, checks = run_pipeline(cfg, run_dir, logger)
    for c in checks:
        logger.info("%s: %s%s", c.status, c.name, f" ({c.detail})" if c.detail else "")
    if summary["failed_checks"]:
        logger.error("FAILED required checks: %s", ", ".join(summary["failed_checks"]))
        return 1
    logger.info("all required checks passed; results in %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
