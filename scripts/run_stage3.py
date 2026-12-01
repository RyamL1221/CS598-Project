"""Stage 3 entry point (stub)."""

from gg.utils.cli import setup_run


def main(argv: list[str] | None = None) -> None:
    cfg, run_dir, logger = setup_run("stage3", argv)
    logger.info(
        "stage 3 stub (tiny=%s, warm_start=%s, rollout_backend=%s)",
        cfg.tiny, cfg.warm_start, cfg.rollout_backend,
    )  # fmt: skip


if __name__ == "__main__":
    main()
