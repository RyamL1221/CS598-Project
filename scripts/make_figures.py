"""Turn finished runs into slide-ready figures and a results summary by hypothesis.

    python scripts/make_figures.py --manifest results/fake/manifest.json \\
        --out results/presentation/ [--no-titles]
    python scripts/make_figures.py --stage1 <dir> --stage2 <dir> --stage3 <dir> \\
        --sweeps <aggregate_sweep out dir> --calibration <dir> --out results/presentation/

Explicit run flags override the manifest. Figures whose inputs are missing are skipped and the
reason is written to index.md. Outputs: <out>/*.png|pdf, summary.md, numbers.json,
numbers.csv, index.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gg.analysis.presentation import build_all, write_index
from gg.analysis.summary import Inputs, collect_numbers, write_summary

RUNS = ("stage1", "stage2", "stage3", "sweeps", "calibration")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", type=Path)
    for r in RUNS:
        p.add_argument(f"--{r}", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/presentation"))
    p.add_argument("--no-titles", action="store_true", help="omit all suptitles and axes titles")
    args = p.parse_args(argv)

    inp = Inputs.from_manifest(args.manifest) if args.manifest else Inputs()
    for r in RUNS:
        if getattr(args, r) is not None:
            setattr(inp, r, getattr(args, r))
    if not any(getattr(inp, r) for r in RUNS):
        p.error("give --manifest or at least one run directory")

    nums = collect_numbers(inp)
    entries = build_all(inp, nums, args.out, titles=not args.no_titles)
    nums["figures"] = {
        e["name"]: {k: e.get(k) for k in ("status", "reason", "title", "title_texts")}
        for e in entries
    }
    nums["titles"] = not args.no_titles
    write_summary(nums, args.out, entries)
    write_index(entries, args.out, titles=not args.no_titles)

    ok = [e for e in entries if e["status"] == "ok"]
    print(f"{len(ok)}/{len(entries)} figures written to {args.out.resolve()}")
    for e in entries:
        if e["status"] != "ok":
            print(f"  skipped {e['name']}: {e['reason']}")
    for k, v in nums["verdicts"].items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
