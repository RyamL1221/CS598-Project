"""Run Stage 2 once per value of one config key (each value gets its own run dir).

    python scripts/run_sweep.py --key k --values 1,5,10,20 [--config configs/stage2.yaml]
        [--set other=value ...] [--results-root results]

All runs share cfg.logs_dir, so values that do not change outcomes (tau) reuse logged games.
The sweep key and value are recorded in each summary (cfg.sweep). On iLab the array job
calls run_stage2.py with --set key=value per task instead.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _run_stage2_main():
    spec = importlib.util.spec_from_file_location("run_stage2", ROOT / "scripts" / "run_stage2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.main


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--key", required=True)
    p.add_argument("--values", required=True, help="comma-separated values")
    p.add_argument("--config", default="configs/stage2.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    p.add_argument("--results-root", default=None)
    args = p.parse_args(argv)
    run = _run_stage2_main()
    codes = []
    for raw in args.values.split(","):
        value = yaml.safe_load(raw.strip())
        sweep = yaml.safe_dump({"key": args.key, "value": value}, default_flow_style=True).strip()
        cmd = ["--config", args.config, "--set", f"{args.key}={raw.strip()}",
               "--set", f"sweep={sweep}"]  # fmt: skip
        for o in args.overrides:
            cmd += ["--set", o]
        if args.results_root:
            cmd += ["--results-root", args.results_root]
        print(f"=== sweep {args.key}={value}")
        codes.append(run(cmd))
    print(f"sweep exit codes: {codes}")
    return max(codes) if codes else 0


if __name__ == "__main__":
    sys.exit(main())
