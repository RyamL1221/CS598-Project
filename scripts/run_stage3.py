"""Stage 3 entry point (stub)."""

from gg.utils.cli import setup_run


def main(argv: list[str] | None = None) -> None:
    cfg, run_dir, logger = setup_run("stage3", argv)
    logger.info("stage 3 stub")


if __name__ == "__main__":
    main()
