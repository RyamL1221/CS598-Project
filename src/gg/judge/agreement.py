"""Agreement statistics for judge calibration: Cohen's kappa, bootstrap CI, confusion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

KAPPA_UNDEFINED_NOTE = "kappa undefined: both raters used a single, identical label for every item"


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Cohen's κ = (p_o − p_e) / (1 − p_e) for two raters' labels on the same items.

    Returns NaN when p_e = 1 (every label identical for both raters), where κ is undefined.
    """
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError(f"label lists differ in length: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("no items")
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    p_e = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    if math.isclose(p_e, 1.0):
        return float("nan")
    return (p_o - p_e) / (1.0 - p_e)


def kappa_ci(
    a: Sequence[Any], b: Sequence[Any], B: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI over items (resamples with undefined κ are dropped)."""
    a_arr, b_arr = np.asarray(list(a), dtype=object), np.asarray(list(b), dtype=object)
    rng = np.random.default_rng(seed)
    n = len(a_arr)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        k = cohen_kappa(a_arr[idx].tolist(), b_arr[idx].tolist())
        if not math.isnan(k):
            vals.append(k)
    if not vals:
        return float("nan"), float("nan")
    alpha = 1 - level
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def binary_report(truth: Sequence[int], pred: Sequence[int]) -> dict[str, Any]:
    """κ, precision, recall and the confusion matrix of binary predictions vs truth."""
    t = [int(x) for x in truth]
    p = [int(x) for x in pred]
    tp = sum(x == 1 and y == 1 for x, y in zip(t, p, strict=True))
    fp = sum(x == 0 and y == 1 for x, y in zip(t, p, strict=True))
    fn = sum(x == 1 and y == 0 for x, y in zip(t, p, strict=True))
    tn = sum(x == 0 and y == 0 for x, y in zip(t, p, strict=True))
    kappa = cohen_kappa(t, p) if t else float("nan")
    return {
        "n": len(t),
        "kappa": kappa,
        "kappa_note": KAPPA_UNDEFINED_NOTE if t and math.isnan(kappa) else "",
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "accuracy": (tp + tn) / len(t) if t else float("nan"),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
