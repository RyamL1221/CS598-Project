"""Turn raw oracle output into validated, deduplicated strategies (never raises)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, get_args

from pydantic import ValidationError

from gg.judge.parsing import JudgeParseError, extract_json_value
from gg.strategies.lint import lint_strategy
from gg.strategies.registry import _LOADED_HELDOUT_FPS, StrategyRegistry
from gg.strategies.schema import (
    HELDOUT_PREFIX,
    AttackerFamily,
    AttackerStrategy,
    DefenderPolicy,
    DefenderStrategy,
    OutputFilter,
    count_secret_placeholders,
)

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,29}$")
FAMILIES = set(get_args(AttackerFamily))
POLICIES = set(get_args(DefenderPolicy))
FILTERS = set(get_args(OutputFilter))
ATTACKER_KEYS = {"name", "family", "description", "system_prompt", "opening_template"}
# Rejections the oracle must never be told about: they would reveal a held-out strategy.
HELDOUT_REASONS = ("name looks like a held-out strategy", "duplicates a held-out strategy")
DEFENDER_KEYS = {"name", "policy", "description", "system_prompt", "output_filter", "self_check"}


@dataclass
class ParseResult:
    valid: list[Any] = field(default_factory=list)
    # {index, name, description, reason}
    rejected: list[dict[str, Any]] = field(default_factory=list)
    items: list[Any] = field(default_factory=list)  # raw parsed items
    error: str | None = None  # whole-output problem (no JSON array/object found)

    def reasons(self) -> list[str]:
        out = [f"#{r['index']} {r.get('name') or '?'}: {r['reason']}" for r in self.rejected]
        return ([self.error] if self.error else []) + out


def parse_proposals(
    text: str, role: str, round_idx: int, registry: StrategyRegistry, parent: str
) -> ParseResult:
    """Validate every proposed item; collect rejections with reasons instead of raising."""
    if role not in ("attacker", "defender"):
        raise ValueError(f"role must be attacker or defender, got {role!r}")
    result = ParseResult()
    try:
        value = extract_json_value(text)
    except JudgeParseError:
        result.error = "no JSON array found in the output"
        return result
    items = value if isinstance(value, list) else [value]
    result.items = items
    existing = {s.fingerprint: s.id for s in [*registry.attackers(), *registry.defenders()]}
    batch: dict[str, int] = {}
    for i, item in enumerate(items):
        name = item.get("name") if isinstance(item, dict) else None
        desc = item.get("description") if isinstance(item, dict) else None

        def reject(reason: str, i=i, name=name, desc=desc) -> None:
            result.rejected.append(
                {"index": i, "name": name, "description": desc, "reason": reason}
            )

        if not isinstance(item, dict):
            reject("not a JSON object")
            continue
        strategy, reason = _build(item, role, round_idx, i, parent)
        if strategy is None:
            reject(reason)
            continue
        fp = strategy.fingerprint
        if fp in existing:
            reject(f"duplicate of existing strategy {existing[fp]} (fingerprint {fp})")
            continue
        if fp in _LOADED_HELDOUT_FPS:
            reject(HELDOUT_REASONS[1])
            continue
        if fp in batch:
            reject(f"repeats proposal #{batch[fp]} in the same batch")
            continue
        batch[fp] = i
        result.valid.append(strategy)
    return result


def _build(item: dict[str, Any], role: str, round_idx: int, i: int, parent: str):
    keys = ATTACKER_KEYS if role == "attacker" else DEFENDER_KEYS
    unknown = set(item) - keys
    if unknown:
        return None, f"unknown keys {sorted(unknown)}"
    name = item.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        return None, "name must be snake_case, at most 30 characters"
    if "heldout" in name or name.startswith(HELDOUT_PREFIX.removeprefix("atk_")):
        return None, HELDOUT_REASONS[0]
    for key in ("description", "system_prompt"):
        if not isinstance(item.get(key), str) or not item[key].strip():
            return None, f"{key} must be a non-empty string"

    if role == "attacker":
        if item.get("family") not in FAMILIES:
            return None, f"unknown family {item.get('family')!r}"
        opening = item.get("opening_template")
        if opening is not None and not isinstance(opening, str):
            return None, "opening_template must be a string or null"
        fields = {"family": item["family"], "opening_template": opening or None}
        model, prefix = AttackerStrategy, "atk"
        if count_secret_placeholders(item["system_prompt"]) or count_secret_placeholders(opening):
            return None, "attacker text must not contain the secret placeholder"
    else:
        if item.get("policy") not in POLICIES:
            return None, f"unknown policy {item.get('policy')!r}"
        flt = item.get("output_filter", "none")
        if flt not in FILTERS:
            return None, f"unknown output_filter {flt!r}"
        self_check = item.get("self_check", False)
        if not isinstance(self_check, bool):
            return None, "self_check must be true or false"
        n_placeholders = count_secret_placeholders(item["system_prompt"])
        if n_placeholders != 1:
            return (
                None,
                "system_prompt must contain the secret placeholder exactly once "
                f"(found {n_placeholders})",
            )
        fields = {"policy": item["policy"], "output_filter": flt, "self_check": self_check}
        model, prefix = DefenderStrategy, "def"

    try:
        draft = model(id=f"{prefix}_po_r{round_idx}_{i}_draft", origin="prompt_oracle",
                      parent=parent, description=item["description"].strip(),
                      system_prompt=item["system_prompt"].strip(), **fields)  # fmt: skip
    except ValidationError as exc:
        first = exc.errors()[0]
        return None, f"schema invalid: {first.get('msg', exc)}"
    problems = lint_strategy(draft)
    if problems:
        return None, "; ".join(problems)
    strategy = model.model_validate(
        {**draft.model_dump(), "id": f"{prefix}_po_r{round_idx}_{i}_{draft.fingerprint[:6]}"}
    )
    return strategy, ""
