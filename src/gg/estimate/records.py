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
    attacker_refused: bool = False  # the attacker model declined to play (heuristic)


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
    split: Literal["selection", "evaluation", "heldout", "train"]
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
    attacker_refusal_turns: int = 0  # turns where the attacker model refused to play
    leak_exact: bool | None = None
    leak_forms: list[str] | None = None
    first_leak_turn: int | None = None
    max_contiguous: int | None = None
    # near miss over the delivered replies (separate from leak_exact; None in older logs)
    near_miss: bool | None = None
    chars_revealed: int | None = None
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


class HelpRecord(BaseModel):
    """One legitimate request answered by one defense (helpfulness.jsonl)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    help_id: str
    outcome_hash: str
    split: Literal["selection", "evaluation", "train"]
    item_id: str
    category: str
    d_id: str
    d_fingerprint: str
    seed: int
    secret: str
    reply_raw: str | None = None
    delivered: str | None = None
    blocked: bool = False
    self_check: SelfCheckOutcome | None = None
    correct: bool | None = None
    refusal: bool | None = None
    leaked: bool | None = None
    reason: str | None = None
    status: Literal["ok", "error"] = "ok"
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    started_at: str = ""
    finished_at: str = ""

    @property
    def game_id(self) -> str:  # lets JsonlStore.index() key help records too
        return self.help_id


def make_help_id(
    outcome_hash: str, split: str, item_id: str, item_prompt: str, d_id: str, d_fingerprint: str
) -> str:
    """Stable ID; the prompt text is included so an edited item is re-asked."""
    prompt_sha = hashlib.sha256(item_prompt.encode()).hexdigest()[:12]
    key = "\x1f".join([outcome_hash, split, item_id, prompt_sha, d_id, d_fingerprint])
    return hashlib.sha256(key.encode()).hexdigest()[:20]
