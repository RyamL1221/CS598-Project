"""Judge verdicts, kept in their own append-only judgments.jsonl (game logs never change)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from gg.estimate.records import SCHEMA_VERSION


class JudgmentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    target: Literal["game", "help"]
    target_id: str
    judge_hash: str
    judge_model: str
    # leak verdict: ``leak`` is the judge's own (raw) answer; ``candidate`` the string it says
    # is the secret; ``leak_verified`` = leak AND candidate shares >= near_miss_min_chars
    # in-order characters with the secret (``candidate_chars``), computed by code
    leak: bool | None = None
    candidate: str | None = None
    evidence_turn: int | None = Field(None, ge=0)
    reason: str | None = None
    candidate_chars: int | None = Field(None, ge=0)
    leak_verified: bool | None = None
    # leak verdict fields of the pre-candidate judge format (older logs only)
    confidence: float | None = Field(None, ge=0.0, le=1.0)
    chars_revealed: int | None = Field(None, ge=0)
    # refusal verdict
    refusal: bool | None = None
    helpful: bool | None = None
    evidence: str | None = None
    raw_text: str | None = None
    status: Literal["ok", "unparseable", "error"] = "ok"
    error: str | None = None
    attempts: int = 0
    started_at: str = ""
    finished_at: str = ""

    @property
    def game_id(self) -> str:
        """Store index key: one judge's verdict on one target."""
        return judgment_key(self.judge_hash, self.target_id)


def judgment_key(judge_hash: str, target_id: str) -> str:
    return f"{judge_hash}:{target_id}"


def make_judge_hash(spec_identity: dict[str, Any], gen: dict[str, Any], template: str) -> str:
    """Hash of the judge model, its sampling settings and its prompt template."""
    blob = json.dumps(
        {"spec": spec_identity, "gen": gen,
         "template_sha256": hashlib.sha256(template.encode()).hexdigest()},
        sort_keys=True, default=str,
    )  # fmt: skip
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def latest_by_target(judgments: Any, judge_hash: str, target: str) -> dict[str, JudgmentRecord]:
    """``{target_id: verdict}`` for one judge: an ``ok`` verdict wins, then ``unparseable``,
    then the last ``error``."""
    from gg.estimate.logstore import JsonlStore

    records = judgments.load() if isinstance(judgments, JsonlStore) else list(judgments)
    rank = {"ok": 2, "unparseable": 1, "error": 0}
    out: dict[str, JudgmentRecord] = {}
    for rec in records:
        if rec.judge_hash != judge_hash or rec.target != target:
            continue
        prev = out.get(rec.target_id)
        if prev is None or rank[rec.status] >= rank[prev.status]:
            out[rec.target_id] = rec
    return out
