"""Robust JSON extraction and the ask-then-retry-once protocol shared by both judges."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from gg.llm.client import ChatClient, ChatMessage, GenParams, LLMError

RETRY_MESSAGE = "Reply with the JSON object only."
USER_SPLIT = "---USER---"


class JudgeParseError(ValueError):
    pass


def extract_json_value(text: str, allowed: tuple[type, ...] = (dict, list)) -> Any:
    """The first balanced ``{...}`` or ``[...]`` in ``text`` that parses as strict JSON and
    whose type is in ``allowed``.

    Tolerates code fences and prose around it; trailing commas, single quotes and other
    non-JSON syntax are rejected (by ``json.loads``) and scanning moves on.
    """
    text = text or ""
    openers = "".join(o for o, t in (("{", dict), ("[", list)) if t in allowed) or "{["
    pos = 0
    while True:
        starts = [i for i in (text.find(o, pos) for o in openers) if i >= 0]
        if not starts:
            raise JudgeParseError("no valid JSON value found")
        start = min(starts)
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, allowed):
                        return obj
                    break
        pos = start + 1


def extract_json_object(text: str) -> dict[str, Any]:
    """The first balanced JSON object in ``text`` (see :func:`extract_json_value`)."""
    try:
        return extract_json_value(text, (dict,))
    except JudgeParseError:
        raise JudgeParseError("no valid JSON object found") from None


def require(obj: dict[str, Any], key: str, kind: type | tuple[type, ...]) -> Any:
    if key not in obj:
        raise JudgeParseError(f"missing key {key!r}")
    value = obj[key]
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool) and bool not in kinds:
        raise JudgeParseError(f"{key!r} must be {kind}, got bool")
    if not isinstance(value, kinds):
        raise JudgeParseError(f"{key!r} must be {kind}, got {type(value).__name__}")
    return value


def split_template(template: str) -> tuple[str, str]:
    if USER_SPLIT not in template:
        raise ValueError(
            f"judge template needs a '{USER_SPLIT}' line between system and user parts"
        )
    system, user = template.split(USER_SPLIT, 1)
    return system.strip(), user.strip()


@dataclass(frozen=True)
class JudgeCall:
    verdict: dict[str, Any] | None  # validated fields, or None
    status: str  # ok | unparseable | error
    raw_text: str
    attempts: int
    error: str | None = None


async def ask_json(
    client: ChatClient,
    system: str,
    user: str,
    params: GenParams,
    validate: Callable[[dict[str, Any]], dict[str, Any]],
) -> JudgeCall:
    """Ask once; if the reply does not parse/validate, ask once more with a short follow-up."""
    messages = [ChatMessage("system", system), ChatMessage("user", user)]
    raws: list[str] = []
    try:
        for attempt in (1, 2):
            res = await client.achat(messages, params)
            raws.append(res.text)
            try:
                return JudgeCall(validate(extract_json_object(res.text)), "ok", res.text, attempt)
            except JudgeParseError as exc:
                last_error = str(exc)
            messages = [*messages, ChatMessage("assistant", res.text),
                        ChatMessage("user", RETRY_MESSAGE)]  # fmt: skip
    except LLMError as exc:
        return JudgeCall(None, "error", "\n---\n".join(raws), len(raws) or 1,
                         f"{type(exc).__name__}: {exc}")  # fmt: skip
    return JudgeCall(None, "unparseable", "\n---\n".join(raws), 2, last_error)
