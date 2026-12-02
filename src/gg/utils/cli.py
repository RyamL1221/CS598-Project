"""Shared command-line handling for the ``scripts/run_stage*.py`` entry points."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from gg.config import Config, load_config
from gg.utils.logging import get_logger
from gg.utils.runs import new_run_dir
from gg.utils.seeding import derive_seed, set_global_seed


def build_parser(stage: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"Run {stage}")
    p.add_argument(
        "--config",
        required=stage not in ("stage2", "stage3"),
        type=Path,
        help="Path to a stage YAML config"
        + (" (not needed with --resume)" if stage == "stage2" else ""),
    )
    p.add_argument("--seed", type=int, default=None, help="Overrides the config seed")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Config override (repeatable; dotted keys allowed, e.g. lora.r=8)",
    )
    p.add_argument("--results-root", type=Path, default=None, help="Default: ./results")
    if stage == "stage3":
        p.add_argument(
            "--tiny",
            action="store_true",
            help="Smoke test: ~0.5B model for both roles and 50 episodes (same as --set tiny=true)",
        )
        p.add_argument(
            "--warm-start",
            action="store_true",
            help="Start Stage 3 from the library game, without a Stage 2 run "
            "(same as --set warm_start=true)",
        )
    if stage == "stage3":
        p.add_argument(
            "--stage2-run",
            default=None,
            metavar="RUN_DIR",
            help="Finished Stage 2 run to start from (same as --set stage2_run=RUN_DIR)",
        )
    if stage == "stage3":
        p.add_argument(
            "--import-from",
            action="append",
            default=[],
            metavar="STAGE3_RUN",
            help="Import that run's tuned checkpoints (repeatable; no retraining)",
        )
    if stage in ("stage2", "stage3"):
        p.add_argument(
            "--resume",
            type=Path,
            default=None,
            metavar="RUN_DIR",
            help="Continue an interrupted run in RUN_DIR (its config.yaml and registry snapshot)",
        )
    if stage == "stage1":
        p.add_argument(
            "--quick",
            action="store_true",
            help="Smoke test: 20 coverage reps, B=100 coverage / B=200 bootstrap "
            "(same as --set quick=true)",
        )
    return p


def setup_run(stage: str, argv: Sequence[str] | None = None) -> tuple[Config, Path, logging.Logger]:
    """Parse args, load + validate config, seed everything, create the run dir and logger."""
    args = build_parser(stage).parse_args(argv)
    overrides = list(args.overrides)
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    if getattr(args, "tiny", False):
        overrides.append("tiny=true")
    if getattr(args, "stage2_run", None):
        overrides.append(f"stage2_run={args.stage2_run}")
    if getattr(args, "import_from", None):
        import json as _json

        overrides.append(f"import_from={_json.dumps([str(x) for x in args.import_from])}")
    if getattr(args, "warm_start", False):
        overrides.append("warm_start=true")
    if getattr(args, "quick", False):
        overrides.append("quick=true")
    resume = getattr(args, "resume", None)
    if resume is not None:
        resume = Path(resume)
        if not (resume / "config.yaml").exists():
            raise SystemExit(f"--resume {resume}: no config.yaml there")
        cfg = load_config(resume / "config.yaml", overrides)
    elif args.config is None:
        raise SystemExit("--config is required (or --resume RUN_DIR)")
    else:
        cfg = load_config(args.config, overrides)
    if cfg.stage != stage:
        raise SystemExit(f"Config {args.config} is for {cfg.stage}, expected {stage}")
    set_global_seed(cfg.seed)
    run_dir = resume if resume is not None else new_run_dir(stage, cfg, root=args.results_root)
    logger = get_logger(f"gg.{stage}", run_dir)
    logger.info("run dir: %s", run_dir)
    logger.info("seed=%d derive_seed(seed, %r)=%d", cfg.seed, stage, derive_seed(cfg.seed, stage))
    return cfg, run_dir, logger
