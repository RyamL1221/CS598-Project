"""Console + optional per-run file logging."""

from __future__ import annotations

import logging
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, run_dir: str | Path | None = None) -> logging.Logger:
    """Return a logger writing to stderr and, if ``run_dir`` is given, ``run_dir/run.log``.

    Safe to call repeatedly: handlers are not duplicated.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    if not any(getattr(h, "_gg_console", False) for h in logger.handlers):
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        console._gg_console = True  # type: ignore[attr-defined]
        logger.addHandler(console)

    if run_dir is not None:
        log_path = (Path(run_dir) / "run.log").resolve()
        existing = {
            Path(h.baseFilename).resolve()
            for h in logger.handlers
            if isinstance(h, logging.FileHandler)
        }
        if log_path not in existing:
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(formatter)
            logger.addHandler(fh)
    return logger
