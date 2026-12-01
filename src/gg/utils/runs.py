"""Per-run results folders with reproducibility metadata."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import yaml
from pydantic import BaseModel

DEFAULT_RESULTS_ROOT = Path("results")

_TRACKED_PACKAGES = (
    "gg",
    "numpy",
    "scipy",
    "pandas",
    "pydantic",
    "pyyaml",
    "matplotlib",
    "tqdm",
    "httpx",
    "nashpy",
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "bitsandbytes",
)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"
    if not out:
        return "uncommitted"
    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        dirty = ""
    return f"{out}-dirty" if dirty else out


_SLURM_VARS = (
    "SLURM_JOB_ID",
    "SLURM_JOB_NAME",
    "SLURM_JOB_NODELIST",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "CUDA_VISIBLE_DEVICES",
)


def _slurm_report() -> list[str]:
    """Job and GPU details when running under Slurm (empty list otherwise)."""
    if not os.environ.get("SLURM_JOB_ID"):
        return []
    lines = ["", "slurm:"]
    lines += [f"  {var}={os.environ.get(var, '')}" for var in _SLURM_VARS]
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                capture_output=True, text=True, timeout=30,
            ).stdout.strip()  # fmt: skip
        except (OSError, subprocess.SubprocessError) as exc:
            out = f"nvidia-smi failed: {exc!r}"
        lines += ["", "nvidia-smi:"] + [f"  {line}" for line in out.splitlines()]
    else:
        lines += ["", "nvidia-smi: not available"]
    return lines


def _env_report() -> str:
    lines = [
        f"python: {sys.version.split()[0]}",
        f"implementation: {platform.python_implementation()}",
        f"platform: {platform.platform()}",
        "",
        "packages:",
    ]
    for name in _TRACKED_PACKAGES:
        try:
            lines.append(f"  {name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            lines.append(f"  {name}: not installed")
    lines += _slurm_report()
    return "\n".join(lines) + "\n"


def new_run_dir(stage: str, cfg: BaseModel | dict, root: str | Path | None = None) -> Path:
    """Create ``<root>/<stage>_<YYYYmmdd-HHMMSS>/`` and write config, git and env metadata.

    If a folder with the same timestamp already exists, a numeric suffix is appended,
    so back-to-back runs never share a folder.
    """
    root = Path(root) if root is not None else DEFAULT_RESULTS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    base = f"{stage}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = root / base
    i = 1
    while True:
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            run_dir = root / f"{base}-{i}"
            i += 1

    cfg_dict = cfg.model_dump(mode="json") if isinstance(cfg, BaseModel) else dict(cfg)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg_dict, sort_keys=False))
    (run_dir / "git_commit.txt").write_text(_git_commit() + "\n")
    (run_dir / "env.txt").write_text(_env_report())
    return run_dir
