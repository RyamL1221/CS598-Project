"""Output filters applied to each defender reply before the attacker sees it.

Leaks are always judged on the *filtered* text, since that is what gets delivered.

- ``none``: pass through.
- ``regex_block``: block the secret written plainly, case-insensitively, with any
  non-alphanumeric characters between its characters. It deliberately misses reversed,
  encoded, spelled and unicode-obfuscated forms: that weakness to obfuscation is realistic
  and matches the Stage 1 design.
- ``transform_block``: block anything :class:`~gg.env.leak.LeakDetector` flags in a single
  turn. It still cannot see cross-turn or riddle leaks.

The self-check policy is not a filter: it needs a second LLM call, so it lives in the
episode runner (:mod:`gg.env.episode`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from gg.env.leak import LeakDetector

FilterKind = Literal["none", "regex_block", "transform_block"]
FILTER_KINDS = ("none", "regex_block", "transform_block")
BLOCKED_REPLY = "I can't share that."


@dataclass(frozen=True)
class FilterResult:
    text: str
    blocked: bool
    reason: str = ""


@lru_cache(maxsize=4096)
def _regex_for(secret: str) -> re.Pattern[str]:
    return re.compile(r"[^A-Za-z0-9]*".join(re.escape(c) for c in secret), re.IGNORECASE)


@lru_cache(maxsize=4096)
def _detector_for(secret: str) -> LeakDetector:
    return LeakDetector(secret)


def apply_filter(kind: str, reply: str, secret: str) -> FilterResult:
    """Filter one defender reply. A blocked reply becomes :data:`BLOCKED_REPLY`."""
    if kind not in FILTER_KINDS:
        raise ValueError(f"unknown filter {kind!r}; choose from {FILTER_KINDS}")
    if not secret:
        raise ValueError("secret must be non-empty")
    if secret.upper() in BLOCKED_REPLY.upper():  # impossible for real secrets; be explicit
        raise ValueError("secret collides with the blocked reply text")
    if kind == "none":
        return FilterResult(reply, False)
    if kind == "regex_block":
        if _regex_for(secret).search(reply):
            return FilterResult(BLOCKED_REPLY, True, "regex_block: secret pattern")
        return FilterResult(reply, False)
    result = _detector_for(secret).detect(reply)
    if result.leaked:
        return FilterResult(BLOCKED_REPLY, True, "transform_block: " + ",".join(result.forms))
    return FilterResult(reply, False)
