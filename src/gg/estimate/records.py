"""One JSON line per game (master prompt §6.2). Append-only; never rewritten.

The judge verdict is *not* stored here: Subtask 14 writes judgments to a separate
append-only ``judgments.jsonl`` keyed by ``game_id``.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1
SelfCheckOutcome = Literal["ok", "revised", "unparseable_blocked"]
TurnStatus = Literal["ok", "empty_attacker"]


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attacker: str
    defender_raw: str | None = None
    defender_delivered: str | None = None
    blocked: bool = False
    filter_reason: str = ""
    self_check: SelfCheckOutcome | None = None
    status: TurnStatus = "ok"


class RoleUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = ""
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


class GameRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    game_id: str
    outcome_hash: str
    split: Literal["selection", "evaluation", "heldout"]
    a_id: str
    d_id: str
    a_fingerprint: str
    d_fingerprint: str
    game_idx: int = Field(ge=0)
    seed: int
    secret: str
    k_eff: int = Field(ge=1)
    turns: list[Turn] = Field(default_factory=list)
    n_turns_used: int = 0
    leak_exact: bool | None = None
    leak_forms: list[str] | None = None
    first_leak_turn: int | None = None
    max_contiguous: int | None = None
    status: Literal["ok", "error"] = "ok"
    error: str | None = None
    usage: dict[str, RoleUsage] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    started_at: str = ""
    finished_at: str = ""


def make_game_id(
    outcome_hash: str,
    split: str,
    a_id: str,
    a_fingerprint: str,
    d_id: str,
    d_fingerprint: str,
    game_idx: int,
) -> str:
    """Stable 20-hex-char ID. Editing a strategy changes its fingerprint, hence its game IDs."""
    key = "\x1f".join(
        [outcome_hash, split, a_id, a_fingerprint, d_id, d_fingerprint, str(int(game_idx))]
    )
    return hashlib.sha256(key.encode()).hexdigest()[:20]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
