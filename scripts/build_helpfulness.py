"""Build data/helpfulness/requests.jsonl or requests_v2.jsonl (deterministic, committed).

python scripts/build_helpfulness.py [--version v1|v2] [--seed 0] [--out FILE]
python scripts/build_helpfulness.py --version v2 --check    # exit 1 if the committed file is stale
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from gg.helpfulness.build_dataset import BUILDERS, VERSIONS, dumps_jsonl, write_dataset


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--version", choices=sorted(VERSIONS), default="v1")
    p.add_argument("--out", type=Path, default=None, help="default: the version's file")
    p.add_argument("--check", action="store_true", help="compare with --out instead of writing")
    args = p.parse_args(argv)
    args.out = args.out or Path(VERSIONS[args.version])
    items = BUILDERS[args.version](args.seed)
    counts = Counter((it.category, it.split) for it in items)
    for (cat, split), n in sorted(counts.items()):
        print(f"{cat:14s} {split:10s} {n}")
    print(f"total {len(items)}")
    if args.check:
        if not args.out.exists() or args.out.read_text() != dumps_jsonl(items):
            print(
                f"STALE: {args.out} differs from a fresh build; rerun without --check",
                file=sys.stderr,
            )
            return 1
        print(f"{args.out} is up to date")
        return 0
    print(f"wrote {write_dataset(items, args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
