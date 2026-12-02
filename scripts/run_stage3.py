"""Stage 3: LoRA fine-tuning oracles for both players inside double oracle (H4 table).

    python scripts/run_stage3.py --config configs/stage3.yaml --stage2-run results/stage2_<ts>
    python scripts/run_stage3.py --config configs/stage3.yaml --warm-start   # no Stage 2 yet
    python scripts/run_stage3.py --config configs/stage3.yaml --stage2-run results/stage2_<ts> \
        --import-from results/stage3_<warm ts>    # merge a warm run's checkpoints, no retraining
    python scripts/run_stage3.py --resume results/stage3_<ts>         # continue a run
    python scripts/run_stage3.py --config configs/stage3.yaml --stage2-run ... --tiny

Exits 1 if a hard check fails and 2 on an abort.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from typing import Any

from gg.stage2 import PipelineAbort
from gg.utils.cli import build_parser, setup_run


def main(
    argv: list[str] | None = None,
    hooks: Mapping[str, Callable[..., Any]] | None = None,
    client_overrides: Mapping[str, Any] | None = None,
    trainer: Any = None,
) -> int:
    args = build_parser("stage3").parse_args(argv)
    cfg, run_dir, logger = setup_run("stage3", argv)
    logger.info(
        "stage 3 (tiny=%s, warm_start=%s, rollout_backend=%s, trainer=%s)",
        cfg.tiny,
        cfg.warm_start,
        cfg.rollout_backend,
        cfg.trainer,
    )
    from gg.stage3.pipeline import run_stage3

    try:
        summary, _ = run_stage3(
            cfg,
            run_dir,
            logger,
            resume=args.resume is not None,
            hooks=hooks,
            client_overrides=client_overrides,
            trainer=trainer,
        )
    except PipelineAbort as exc:
        logger.error("ABORT: %s", exc)
        print(f"ABORT: {exc}", file=sys.stderr)
        return 2
    print((run_dir / "summary.md").read_text())
    print(f"results in {run_dir}")
    return 0 if summary["hard_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
