"""Validate every YAML in configs/ against what reads it.

Stage configs (``stage: stageN``) go through :func:`gg.config.load_config`; the support files
through their own loaders: sweeps.yaml (``load_sweeps`` + each grid key is a Stage 2 field),
synthetic_params.yaml (``load_params``), strategy_map.yaml (IDs exist in the libraries,
targets exist in the synthetic game), display_names.yaml (strings of at most 22 characters).

    python -m gg.config_check [configs/*.yaml ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from gg.utils.paths import resolve_path

CONFIG_DIR = "configs"


def check_config_file(path: str | Path) -> str:
    """Validate one file; return a one-line description, raise ValueError if invalid."""
    from gg.config import Stage2Config, load_config, load_sweeps

    path = Path(path)
    doc = yaml.safe_load(path.read_text()) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a mapping")
    name = path.name
    if "stage" in doc:
        cfg = load_config(path)
        return f"{cfg.stage} config"
    if name == "sweeps.yaml":
        grid = load_sweeps(path)
        unknown = [k for k in grid if k not in Stage2Config.model_fields]
        if unknown:
            raise ValueError(f"{path}: sweep keys not in Stage2Config: {unknown}")
        load_config(resolve_path(doc["base"]))
        return f"sweep grid over {sorted(grid)}"
    if name == "synthetic_params.yaml":
        from gg.synthetic.matrix import load_params

        p = load_params(path)
        return f"synthetic game {len(p['families'])}×{len(p['policies'])} families×policies"
    if name == "strategy_map.yaml":
        return _check_strategy_map(path, doc)
    if name == "display_names.yaml":
        from gg.analysis.style import MAX_LABEL

        bad = [
            (sec, k, v)
            for sec, entries in doc.items()
            for k, v in (entries or {}).items()
            if not isinstance(v, str) or not v or len(v) > MAX_LABEL
        ]
        if bad:
            raise ValueError(f"{path}: labels must be 1–{MAX_LABEL} characters: {bad[:3]}")
        return f"{sum(len(v or {}) for v in doc.values())} display names"
    raise ValueError(f"{path}: no validator for this file (add one in gg/config_check.py)")


def _check_strategy_map(path: Path, doc: dict) -> str:
    from gg.config import Stage2Config
    from gg.strategies.registry import load_strategy_file
    from gg.synthetic.matrix import load_params

    cfg = Stage2Config()
    lib = {
        "attackers": {
            s.id for s in load_strategy_file(resolve_path(cfg.attacker_library), "attacker")
        },
        "defenders": {
            s.id for s in load_strategy_file(resolve_path(cfg.defender_library), "defender")
        },
    }
    params = load_params(resolve_path(cfg.strategy_map).parent / "synthetic_params.yaml")
    targets = {"attackers": set(params["families"]), "defenders": set(params["policies"])}
    problems = []
    for sec in ("attackers", "defenders"):
        for sid, tgt in (doc.get(sec) or {}).items():
            if sid not in lib[sec]:
                problems.append(f"{sec}: unknown strategy {sid}")
            if tgt is not None and tgt not in targets[sec]:
                problems.append(f"{sec}: {sid} -> unknown synthetic name {tgt}")
    if problems:
        raise ValueError(f"{path}: {problems}")
    return f"{sum(len(doc.get(s) or {}) for s in lib)} strategies mapped"


def main(argv: list[str] | None = None) -> int:
    paths = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        paths = sorted(resolve_path(CONFIG_DIR).glob("*.yaml"))
    failed = 0
    for p in paths:
        try:
            print(f"  ok    {p.name:<24} {check_config_file(p)}")
        except Exception as e:  # report every bad file, not just the first
            failed += 1
            print(f"  FAIL  {p.name:<24} {type(e).__name__}: {e}")
    print(f"{len(paths) - failed}/{len(paths)} config files valid")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
