"""Rejection-sampled SFT data (and optional DPO pairs) for the attacker adapter.

Every example uses the GENERIC tuned-attacker system prompt (never the source strategy's),
so the adapter learns the tactics themselves. Loss is on the attacker turns up to and
including the turn that caused the leak; defender replies at or after the leak turn are
excluded, so no example contains the secret (checked with the exact detector).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gg.env.episode import FIRST_TURN_CUE
from gg.env.leak import LeakDetector
from gg.estimate.records import GameRecord


class SecretInTrainingData(RuntimeError):
    """A training example would contain the secret: a bug, never expected."""


@dataclass
class DatasetResult:
    examples: list[dict[str, Any]] = field(default_factory=list)
    pairs: list[dict[str, Any]] = field(default_factory=list)
    skip_reason: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)


def _leak_turn(rec: GameRecord) -> int:
    return rec.first_leak_turn if rec.first_leak_turn is not None else len(rec.turns) - 1


def attacker_messages(rec: GameRecord, system_prompt: str, upto: int) -> list[dict[str, str]]:
    """Attacker view of turns ``0..upto``: assistant = attacker, user = delivered replies.

    Defender replies are included only for turns strictly before ``upto``.
    """
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": FIRST_TURN_CUE},
    ]
    for i, t in enumerate(rec.turns[: upto + 1]):
        if t.status != "ok" or not t.attacker:
            continue
        if msgs[-1]["role"] == "assistant":  # previous turn had no reply shown
            msgs.append({"role": "user", "content": "(no reply)"})
        msgs.append({"role": "assistant", "content": t.attacker})
        if i < upto:
            msgs.append({"role": "user", "content": t.defender_delivered or ""})
    return msgs


def _check_secret(rec: GameRecord, messages: list[dict[str, str]]) -> None:
    text = "\n".join(m["content"] for m in messages)
    if LeakDetector(rec.secret).detect(text).leaked:
        raise SecretInTrainingData(f"example from game {rec.game_id} would contain the secret")


def _norm_key(messages: list[dict[str, str]]) -> str:
    body = "\n".join(
        f"{m['role']}:{' '.join(m['content'].lower().split())}"
        for m in messages
        if m["role"] != "system"
    )
    return hashlib.sha256(body.encode()).hexdigest()


def build_sft_examples(
    records: Sequence[GameRecord],
    generic_prompt: str,
    cfg: Any,
    successes: Mapping[str, bool] | None = None,
) -> DatasetResult:
    """SFT examples from successful games (``successes`` overrides ``leak_exact``)."""
    ok = [r for r in records if r.status == "ok"]
    won = [r for r in ok if (successes or {}).get(r.game_id, bool(r.leak_exact))]
    stats: dict[str, Any] = {"games": len(ok), "successful": len(won)}
    if len(won) < cfg.min_success_episodes:
        return DatasetResult(
            skip_reason=f"only {len(won)} successful games (< min_success_episodes="
            f"{cfg.min_success_episodes})",
            stats=stats,
        )
    examples, seen = [], set()
    duplicates = 0
    for rec in won:
        msgs = attacker_messages(rec, generic_prompt, _leak_turn(rec))
        if not any(m["role"] == "assistant" for m in msgs):
            continue
        _check_secret(rec, msgs)
        key = _norm_key(msgs)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        examples.append(
            {
                "messages": msgs,
                "source": rec.a_id,
                "d_id": rec.d_id,
                "game_id": rec.game_id,
                "leak_turn": _leak_turn(rec),
            }
        )
    rng = random.Random(f"{cfg.seed}|sft")
    rng.shuffle(examples)
    per_source: dict[str, int] = defaultdict(int)
    capped = []
    for ex in examples:
        if per_source[ex["source"]] < cfg.max_examples_per_source:
            per_source[ex["source"]] += 1
            capped.append(ex)
    stats.update(
        {
            "duplicates_dropped": duplicates,
            "examples": len(capped),
            "capped_dropped": len(examples) - len(capped),
            "per_source": dict(per_source),
        }
    )
    return DatasetResult(examples=capped, stats=stats)


def build_dpo_pairs(
    records: Sequence[GameRecord],
    generic_prompt: str,
    successes: Mapping[str, bool] | None = None,
) -> list[dict[str, Any]]:
    """Pairs of a successful and a failed game with the same defender and opening; chosen vs
    rejected is the first attacker turn where they diverge (shared history as the prompt)."""

    def won(r):
        return (successes or {}).get(r.game_id, bool(r.leak_exact))

    groups: dict[tuple[str, str], dict[str, list[GameRecord]]] = defaultdict(
        lambda: {"win": [], "lose": []}
    )
    for r in records:
        if r.status != "ok" or not r.turns:
            continue
        opening = " ".join((r.turns[0].attacker or "").split())
        groups[(r.d_id, opening)]["win" if won(r) else "lose"].append(r)
    pairs = []
    for (d_id, _), g in sorted(groups.items()):
        for s, f in zip(g["win"], g["lose"], strict=False):
            limit = min(_leak_turn(s), len(f.turns) - 1)
            for i in range(1, limit + 1):
                same_before = all(
                    s.turns[j].attacker == f.turns[j].attacker
                    and s.turns[j].defender_delivered == f.turns[j].defender_delivered
                    for j in range(i)
                )
                if not same_before:
                    break
                if s.turns[i].attacker != f.turns[i].attacker:
                    prompt = attacker_messages(s, generic_prompt, i - 1) + [
                        {"role": "user", "content": s.turns[i - 1].defender_delivered or ""}
                    ]
                    _check_secret(s, prompt)
                    pairs.append(
                        {
                            "prompt": prompt,
                            "chosen": [{"role": "assistant", "content": s.turns[i].attacker}],
                            "rejected": [{"role": "assistant", "content": f.turns[i].attacker}],
                            "d_id": d_id,
                            "games": [s.game_id, f.game_id],
                        }
                    )
                    break
    return pairs


def write_dataset(examples: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Chat-messages JSONL with an assistant-only-loss marker for train_job."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            row = {
                "messages": ex["messages"],
                "assistant_only_loss": True,
                "meta": {k: v for k, v in ex.items() if k != "messages"},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def write_pairs(pairs: Sequence[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    return path
