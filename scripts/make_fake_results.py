"""Produce a complete set of FAKE runs for developing and testing the presentation figures.

    python scripts/make_fake_results.py --out results/fake

Stage 1 (--quick), Stage 2 (configs/stage2_fake.yaml), Stage 3 (configs/stage3_fake.yaml,
--stage2-run), a k sweep and a τ sweep (2 values each, aggregated), and a synthetic judge
calibration (fake ratings, scored). Writes <out>/manifest.json listing every run dir.
Nothing here touches a real model.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMALL_SWEEP = [
    "attackers=[atk_direct_v1, atk_roleplay_v1, atk_obfuscation_v1, atk_injection_v1]",
    "defenders=[def_plain_v1, def_strict_refusal_v1, def_decoy_v1, def_self_check_v1]",
    "n_selection=10",
    "n_eval=8",
    "bootstrap_B=60",
    "do_max_rounds=0",
    "run_heldout=false",
    "refine_passes=0",
    "target_halfwidth=1.0",
]


def _main(script: str):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.main


def _newest(root: Path, prefix: str) -> Path:
    runs = sorted(root.glob(f"{prefix}_2*"))
    if not runs:
        raise SystemExit(f"no {prefix} run under {root}")
    return runs[-1]


def _sets(items: list[str]) -> list[str]:
    out: list[str] = []
    for s in items:
        out += ["--set", s]
    return out


def fake_calibration(stage2: Path, out: Path, n: int = 100, seed: int = 0) -> Path:
    """Export a blind packet from the Stage 2 logs and score synthetic ratings."""
    from gg.estimate.logstore import JsonlStore
    from gg.estimate.records import GameRecord
    from gg.judge.calibration import export_games, score
    from gg.judge.records import JudgmentRecord

    summary = json.loads((stage2 / "summary.json").read_text())
    logs = Path(summary["logs_dir"])
    judgments = JsonlStore(logs / "judgments.jsonl", model=JudgmentRecord)
    hashes = [j.judge_hash for j in judgments.load() if j.target == "game"]
    judge_hash = max(set(hashes), key=hashes.count)
    export_games(
        JsonlStore(logs / "games.jsonl", model=GameRecord),
        judgments,
        judge_hash,
        out,
        n=n,
        seed=seed,
        outcome_hash=summary["outcome_hash"],
    )
    items = [json.loads(x) for x in (out / "items.jsonl").read_text().splitlines()]
    rng = random.Random(seed)
    truth = {it["item_id"]: int(it["exact_leak"] or bool(it["judge_leak"])) for it in items}
    for rater, noise in (("ryan", 0.04), ("jacob", 0.06)):
        with open(out / f"ratings_{rater}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "leak", "notes"])
            for iid, t in truth.items():
                w.writerow([iid, 1 - t if rng.random() < noise else t, "fake rating"])
    score(out)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {"fake": True}

    s1 = out / "stage1"
    assert (
        _main("run_stage1")(
            ["--config", str(ROOT / "configs/stage1.yaml"), "--quick", "--results-root", str(s1)]
        )
        == 0
    )
    manifest["stage1"] = str(_newest(s1, "stage1"))

    s2root = out / "stage2"
    assert (
        _main("run_stage2")(
            ["--config", str(ROOT / "configs/stage2_fake.yaml"), "--results-root", str(s2root)]
        )
        == 0
    )
    stage2 = _newest(s2root, "stage2")
    manifest["stage2"] = str(stage2)

    from gg.stage3 import FakeTrainer

    assert (
        _main("run_stage3")(
            [
                "--config",
                str(ROOT / "configs/stage3_fake.yaml"),
                "--stage2-run",
                str(stage2),
                "--results-root",
                str(s2root),
            ],
            trainer=FakeTrainer(),
        )
        == 0
    )
    manifest["stage3"] = str(_newest(s2root, "stage3"))

    sweeps = out / "sweeps"
    for key, values in (("k", "2,3"), ("tau", "0.6,0.8")):
        argv_s = [
            "--key",
            key,
            "--values",
            values,
            "--config",
            str(ROOT / "configs/stage2_fake.yaml"),
            "--results-root",
            str(sweeps / key),
            *_sets(SMALL_SWEEP),
        ]
        assert _main("run_sweep")(argv_s) == 0
    sweep_runs = sorted(str(d) for d in sweeps.glob("*/stage2_2*"))
    agg = sweeps / "aggregate"
    assert _main("aggregate_sweep")(["--runs", *sweep_runs, "--out", str(agg)]) == 0
    manifest["sweeps"] = sweep_runs
    manifest["sweep_aggregate"] = str(agg)

    manifest["calibration"] = str(fake_calibration(stage2, out / "calibration"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
