"""Shared presentation style: palette, role colours, sizes, fonts, saving, display names."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import yaml  # noqa: E402
from cycler import cycler  # noqa: E402
from matplotlib import rc_context  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from gg.utils.paths import resolve_path  # noqa: E402

# Okabe & Ito (2008)
OKABE_ITO = {
    "orange": "#E69F00", "sky_blue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
    "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000",
}  # fmt: skip
ROLE_COLORS = {
    "attacker": OKABE_ITO["vermillion"],
    "defender": OKABE_ITO["blue"],
    "mixed": OKABE_ITO["blue"],
    "pure": OKABE_ITO["orange"],
    "tuned": OKABE_ITO["purple"],
    "oracle": OKABE_ITO["green"],
    "muted": "#9A9A9A",
    "reference": OKABE_ITO["black"],
    "admissible": OKABE_ITO["green"],
    "inadmissible": "#B0B0B0",
}
PALETTE = [OKABE_ITO[k] for k in ("blue", "orange", "green", "vermillion", "purple", "sky_blue")]
FULL = (13.33, 7.5)  # 16:9 slide
HALF = (6.67, 7.5)  # half-width slide panel
BASE_FONT = 16
TICK_FONT = 14
DPI = 200
MAX_LABEL = 22

RC = {
    "font.size": BASE_FONT,
    "axes.titlesize": BASE_FONT + 2,
    "axes.labelsize": BASE_FONT,
    "xtick.labelsize": TICK_FONT,
    "ytick.labelsize": TICK_FONT,
    "legend.fontsize": TICK_FONT,
    "figure.titlesize": BASE_FONT + 4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=PALETTE),
    "legend.frameon": False,
    "errorbar.capsize": 5,
}


@contextmanager
def style() -> Iterator[None]:
    with rc_context(RC):
        yield


def new_figure(ncols: int = 1, nrows: int = 1, half: bool = False, **kw) -> tuple[Figure, list]:
    """A constrained-layout figure in slide size with a flat list of axes."""
    fig = Figure(figsize=HALF if half else FULL, layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False, **kw)
    return fig, [ax for row in axes for ax in row]


def save(fig: Figure, out_dir: str | Path, name: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{name}.png", out_dir / f"{name}.pdf"
    with style():
        fig.savefig(png, dpi=DPI)
        fig.savefig(pdf)
    return png, pdf


# -- display names ----------------------------------------------------------------------


@lru_cache(maxsize=4)
def _names(path: str = "configs/display_names.yaml") -> dict[str, str]:
    p = resolve_path(path)
    doc = yaml.safe_load(p.read_text()) if p.exists() else {}
    out: dict[str, str] = {}
    for section in ("attackers", "defenders"):
        out.update(doc.get(section) or {})
    out.update({f"stage1:{k}": v for k, v in (doc.get("stage1") or {}).items()})
    return out


def stage1_names() -> dict[str, str]:
    """Stage 1 family/policy display names (``configs/display_names.yaml`` section stage1)."""
    return {k[len("stage1:") :]: v for k, v in _names().items() if k.startswith("stage1:")}


def _clip(label: str) -> str:
    return label if len(label) <= MAX_LABEL else label[: MAX_LABEL - 1] + "…"


def display_name(sid: str) -> str:
    """Readable ≤ 22-character label for a strategy ID (map first, then fallback rules)."""
    names = _names()
    if sid in names:
        return _clip(names[sid])
    m = re.match(r"^(?:atk|def)_po_r(\d+)_(\d+)_", sid)
    if m:
        return f"po r{m.group(1)} #{m.group(2)}"
    m = re.match(r"^(atk|def)_ft_r(\d+)(?:_(\d+))?$", sid)
    if m:
        who = "attacker" if m.group(1) == "atk" else "defender"
        extra = f" ({m.group(3)})" if m.group(3) else ""
        return _clip(f"Tuned {who} r{m.group(2)}{extra}")
    m = re.match(r"^([ad])_(.+)_(\d+)$", sid)  # Stage 1: a_<family>_<theta> / d_<policy>_<phi>
    if m:
        base = names.get(f"stage1:{m.group(2)}", m.group(2).replace("_", " ").capitalize())
        return _clip(f"{base} {'θ' if m.group(1) == 'a' else 'φ'}{m.group(3)}")
    core = re.sub(r"^(atk_heldout_|atk_|def_)|_v\d+$", "", sid)
    return _clip(core.replace("_", " ").capitalize() or sid)
