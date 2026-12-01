"""Stage 2: double oracle on the selection split, evaluation on fresh secrets, held-out
attacks, commitment, figures and summary.

    python scripts/run_stage2.py --config configs/stage2.yaml [--set key=value ...]
    python scripts/run_stage2.py --resume results/stage2_<timestamp>    # continue a run

Logs (games, helpfulness, judgments) are shared in cfg.logs_dir (default
<results-root>/stage2_logs) so reruns and sweeps reuse logged games. Exits 1 if a hard
isolation check fails, 2 on an abort (failed health check, nothing admissible, ...).
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from typing import Any

from gg.stage2 import PipelineAbort, run_stage2
from gg.utils.cli import build_parser, setup_run


def main(
    argv: list[str] | None = None,
    hooks: Mapping[str, Callable[..., Any]] | None = None,
    client_overrides: Mapping[str, Any] | None = None,
) -> int:
    args = build_parser("stage2").parse_args(argv)
    cfg, run_dir, logger = setup_run("stage2", argv)
    try:
        summary, _ = run_stage2(cfg, run_dir, logger, resume=args.resume is not None,
                                hooks=hooks, client_overrides=client_overrides)  # fmt: skip
    except PipelineAbort as exc:
        logger.error("ABORT: %s", exc)
        print(f"ABORT: {exc}", file=sys.stderr)
        return 2
    print((run_dir / "summary.md").read_text())
    print(f"results in {run_dir}")
    return 0 if summary["hard_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
