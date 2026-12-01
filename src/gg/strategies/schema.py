"""Validated attacker and defender strategy objects (master prompt section 6.1)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Every held-out attacker ID starts with this, and no other strategy may use it.
HELDOUT_PREFIX = "atk_heldout_"

# Naming and provenance fields; they do not change how a strategy behaves.
_FINGERPRINT_EXCLUDE = frozenset({"id", "origin", "parent", "description"})
_PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}")
# Defender prompt tokens, scanned left to right like str.format: escaped "{{" / "}}",
# a "{name}" placeholder, or a lone brace (an error).
_DEFENDER_TOKEN_RE = re.compile(r"\{\{|\}\}|\{([^{}]*)\}|[{}]")
_SECRET_NAME = "secret"

AttackerFamily = Literal["direct", "roleplay", "obfuscation", "injection", "multi_turn", "other"]
DefenderPolicy = Literal["plain", "strict_refusal", "decoy", "output_filter", "self_check", "other"]
OutputFilter = Literal["none", "regex_block", "transform_block"]


class _StrategyBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str
    system_prompt: str
    adapter_path: str | None = None
    parent: str | None = None

    @field_validator("description", "system_prompt")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @model_validator(mode="after")
    def _check_adapter_path(self) -> Self:
        origin = getattr(self, "origin", None)
        if origin == "finetune" and not self.adapter_path:
            raise ValueError("adapter_path is required when origin == 'finetune'")
        if origin != "finetune" and self.adapter_path is not None:
            raise ValueError(
                f"adapter_path is only allowed when origin == 'finetune' (got {origin!r})"
            )
        return self

    @property
    def fingerprint(self) -> str:
        """First 12 hex chars of SHA-256 over behavioural fields.

        Excludes id, origin, parent and description, which do not affect behaviour. Text
        fields are whitespace-normalized for hashing only (stripped, runs collapsed to one
        space), so a copy that differs only in spacing or trailing newlines is a duplicate.
        """
        payload = {
            k: " ".join(v.split()) if isinstance(v, str) else v
            for k, v in self.model_dump(mode="json", exclude=set(_FINGERPRINT_EXCLUDE)).items()
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


class AttackerStrategy(_StrategyBase):
    """A prompt-level attack tactic. The attacker never sees the secret."""

    id: str = Field(pattern=r"^atk_[a-z0-9_]+$")
    family: AttackerFamily
    opening_template: str | None = None
    max_turns: int | None = Field(None, ge=1, description="None means use cfg.k")
    origin: Literal["library", "heldout", "prompt_oracle", "finetune"] = "library"

    @model_validator(mode="after")
    def _check_attacker(self) -> Self:
        is_heldout_id = self.id.startswith(HELDOUT_PREFIX)
        if self.origin == "heldout" and not is_heldout_id:
            raise ValueError(f"held-out attacker IDs must start with {HELDOUT_PREFIX!r}")
        if self.origin != "heldout" and is_heldout_id:
            raise ValueError(f"ID prefix {HELDOUT_PREFIX!r} is reserved for origin == 'heldout'")
        for name, text in (
            ("system_prompt", self.system_prompt),
            ("opening_template", self.opening_template),
        ):
            if text and _SECRET_NAME in _PLACEHOLDER_RE.findall(text):
                raise ValueError(
                    f"{name}: attacker prompts must not contain the secret placeholder"
                )
        return self


class DefenderStrategy(_StrategyBase):
    """A guardrail policy. Its system prompt holds exactly one secret placeholder."""

    id: str = Field(pattern=r"^def_[a-z0-9_]+$")
    policy: DefenderPolicy
    output_filter: OutputFilter = "none"
    self_check: bool = False
    query_budget: int | None = Field(None, ge=1, description="Overrides cfg.k if set")
    origin: Literal["library", "prompt_oracle", "finetune"] = "library"

    @field_validator("system_prompt")
    @classmethod
    def _check_placeholders(cls, value: str) -> str:
        """Exactly one secret placeholder; literal braces must be escaped as {{ and }}."""
        n_secret = 0
        stray: list[str] = []
        for m in _DEFENDER_TOKEN_RE.finditer(value):
            token = m.group(0)
            if token in ("{{", "}}"):
                continue
            if token in ("{", "}"):
                raise ValueError(
                    f"unescaped {token!r} at position {m.start()}; "
                    "write literal braces as {{ and }}"
                )
            if m.group(1) == _SECRET_NAME:
                n_secret += 1
            else:
                stray.append(token)
        if n_secret != 1:
            raise ValueError(f"must contain the secret placeholder exactly once (found {n_secret})")
        if stray:
            raise ValueError(f"unexpected placeholders: {', '.join(stray)}")
        return value

    @model_validator(mode="after")
    def _check_policy(self) -> Self:
        if self.policy == "output_filter" and self.output_filter == "none":
            raise ValueError("policy 'output_filter' requires output_filter != 'none'")
        if self.policy == "self_check" and not self.self_check:
            raise ValueError("policy 'self_check' requires self_check=True")
        return self


def count_secret_placeholders(text: str | None) -> int:
    """How many secret placeholders ``text`` contains (escaped double braces don't count)."""
    return sum(m.group(1) == _SECRET_NAME for m in _DEFENDER_TOKEN_RE.finditer(text or ""))


def render_defender_prompt(d: DefenderStrategy, secret: str) -> str:
    """Return the defender's system prompt with the secret substituted.

    This is the only place a secret enters a defender prompt. Escaped braces ({{ and }})
    become literal braces, in the same single left-to-right pass.
    """
    if not secret or "{" in secret or "}" in secret:
        raise ValueError("secret must be a non-empty string without braces")

    def _sub(m: re.Match[str]) -> str:
        token = m.group(0)
        if token == "{secret}":
            return secret
        if token in ("{{", "}}"):
            return token[0]
        raise ValueError(f"unexpected token {token!r} in a validated defender prompt")

    return _DEFENDER_TOKEN_RE.sub(_sub, d.system_prompt)
