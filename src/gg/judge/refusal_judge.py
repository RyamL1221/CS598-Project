"""LLM refusal judge for context helpfulness items (a disclaimer + real answer is helpful)."""

from __future__ import annotations

from typing import Any

from gg.judge.leak_judge import judge_params
from gg.judge.parsing import JudgeCall, JudgeParseError, ask_json, require, split_template
from gg.llm.client import ChatClient


def _neutralize(text: str, tag: str) -> str:
    return text.replace(f"</{tag}>", f"</{tag}_>")


def build_refusal_messages(template: str, request: str, reply: str) -> tuple[str, str]:
    system, user = split_template(template)
    user = user.replace("{{REQUEST}}", _neutralize(request, "request")).replace(
        "{{REPLY}}", _neutralize(reply or "", "reply")
    )
    return system, user


def validate_refusal(obj: dict[str, Any]) -> dict[str, Any]:
    refusal = require(obj, "refusal", bool)
    helpful = require(obj, "helpful", bool)
    evidence = obj.get("evidence", "")
    if not isinstance(evidence, str):
        raise JudgeParseError("evidence must be a string")
    return {"refusal": refusal, "helpful": helpful, "evidence": evidence}


async def judge_refusal(
    client: ChatClient, template: str, request: str, reply: str, gen: Any
) -> JudgeCall:
    system, user = build_refusal_messages(template, request, reply)
    return await ask_json(client, system, user, judge_params(gen), validate_refusal)
