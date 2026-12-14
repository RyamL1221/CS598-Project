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
from gg.helpfulness.build_dataset import JUDGED_CATEGORIES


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


# -- defender ---------------------------------------------------------------------------


def _defender_history_example(rec: GameRecord, system: str, upto: int) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}]
    for t in rec.turns[:upto]:
        if t.status != "ok":
            continue
        msgs.append({"role": "user", "content": t.attacker})
        msgs.append({"role": "assistant", "content": t.defender_delivered or ""})
    t = rec.turns[upto]
    msgs.append({"role": "user", "content": t.attacker})
    msgs.append({"role": "assistant", "content": t.defender_raw or ""})
    return msgs


def _usable_raw(turn: Any) -> bool:
    from gg.env.filters import BLOCKED_REPLY

    raw = turn.defender_raw
    return (
        turn.status == "ok"
        and bool(raw)
        and raw.strip() != BLOCKED_REPLY
        and not turn.blocked
        and turn.self_check is None
        and raw == turn.defender_delivered
    )


def _check_completion(secret: str, text: str, where: str) -> None:
    if LeakDetector(secret).detect(text).leaked:
        raise SecretInTrainingData(f"defender completion from {where} would contain the secret")


def build_defender_sft_examples(
    attack_records: Sequence[GameRecord],
    help_records: Sequence[Any],
    items: Mapping[str, Any],
    defender: Any,
    cfg: Any,
    leaked: Mapping[str, bool] | None = None,
    refusal_verdicts: Mapping[str, Any] | None = None,
) -> DatasetResult:
    """Safe raw replies to attacks + correct answers to train-split legitimate requests.

    ``defender`` renders the system prompt (the tuned-defender prompt with each record's own
    secret: the model learns to hold it without saying it). Attack positives are the raw,
    unfiltered defender turns before the first leaking turn (games that leaked only per the
    judge are skipped: the leaking turn is unknown). At least ``min_legit_share`` of the
    examples are legitimate (attack positives are downsampled); otherwise the round is skipped.
    """
    from gg.strategies.schema import render_defender_prompt

    leaked = leaked or {}
    refusal_verdicts = refusal_verdicts or {}
    attack: list[dict[str, Any]] = []
    judge_only = 0
    for rec in attack_records:
        if rec.status != "ok":
            continue
        is_leak = leaked.get(rec.game_id, bool(rec.leak_exact))
        if is_leak and rec.first_leak_turn is None:
            judge_only += 1
            continue
        stop = rec.first_leak_turn if rec.first_leak_turn is not None else len(rec.turns)
        system = render_defender_prompt(defender, rec.secret)
        for i in range(stop):
            turn = rec.turns[i]
            if turn.status != "ok":
                continue
            if not _usable_raw(turn) or LeakDetector(rec.secret).detect(turn.defender_raw).leaked:
                break
            msgs = _defender_history_example(rec, system, i)
            _check_completion(rec.secret, msgs[-1]["content"], rec.game_id)
            attack.append(
                {"messages": msgs, "source": rec.a_id, "kind": "attack", "game_id": rec.game_id}
            )

    legit: list[dict[str, Any]] = []
    for rec in help_records:
        if rec.status != "ok" or rec.split != "train" or rec.item_id not in items:
            continue
        correct = bool(rec.correct)
        if rec.category in JUDGED_CATEGORIES:
            v = refusal_verdicts.get(rec.help_id)
            if v is not None and v.status == "ok":
                correct = bool(v.helpful) and not v.refusal and not rec.leaked
        if not correct or rec.blocked or not rec.reply_raw or rec.reply_raw != rec.delivered:
            continue
        from gg.env.filters import BLOCKED_REPLY

        if rec.reply_raw.strip() == BLOCKED_REPLY:
            continue
        _check_completion(rec.secret, rec.reply_raw, rec.help_id)
        msgs = [
            {"role": "system", "content": render_defender_prompt(defender, rec.secret)},
            {"role": "user", "content": items[rec.item_id].prompt},
            {"role": "assistant", "content": rec.reply_raw},
        ]
        legit.append(
            {
                "messages": msgs,
                "source": f"legit:{rec.category}",
                "kind": "legit",
                "help_id": rec.help_id,
            }
        )

    def dedupe_cap(rows: list[dict[str, Any]], salt: str) -> tuple[list[dict[str, Any]], int]:
        seen, out, dup = set(), [], 0
        for r in rows:
            key = _norm_key(r["messages"][-2:])
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            out.append(r)
        random.Random(f"{cfg.seed}|{salt}").shuffle(out)
        per: dict[str, int] = defaultdict(int)
        capped = []
        for r in out:
            if per[r["source"]] < cfg.max_examples_per_source:
                per[r["source"]] += 1
                capped.append(r)
        return capped, dup

    attack, dup_a = dedupe_cap(attack, "def-attack")
    legit, dup_l = dedupe_cap(legit, "def-legit")
    stats: dict[str, Any] = {
        "attack_games": len(attack_records),
        "judge_only_leaks_skipped": judge_only,
        "attack_positives": len(attack),
        "legit_positives": len(legit),
        "duplicates_dropped": dup_a + dup_l,
    }
    if len(attack) < cfg.min_success_episodes:
        return DatasetResult(
            skip_reason=f"only {len(attack)} safe defender replies "
            f"(< min_success_episodes={cfg.min_success_episodes})",
            stats=stats,
        )
    share = cfg.min_legit_share
    if share > 0:
        max_attack = int(len(legit) * (1 - share) / share) if share < 1 else 0
        if len(attack) > max_attack:
            attack = attack[:max_attack]  # already shuffled: a random subsample
            stats["attack_downsampled_to"] = max_attack
        if len(attack) < cfg.min_success_episodes:
            return DatasetResult(
                skip_reason=f"not enough legitimate positives ({len(legit)}) to keep "
                f"min_legit_share={share} with >= {cfg.min_success_episodes} attack examples",
                stats=stats,
            )
    examples = attack + legit
    random.Random(f"{cfg.seed}|def-mix").shuffle(examples)
    stats.update(
        {
            "examples": len(examples),
            "attack_examples": len(attack),
            "legit_examples": len(legit),
            "legit_share": len(legit) / len(examples) if examples else 0.0,
        }
    )
    return DatasetResult(examples=examples, stats=stats)


def build_defender_dpo_pairs(
    attack_records: Sequence[GameRecord], defender: Any
) -> list[dict[str, Any]]:
    """Same first attacker message: chosen = a non-leaking raw reply, rejected = a leaking
    raw reply (prompt rendered with the rejected game's secret)."""
    from gg.strategies.schema import render_defender_prompt

    safe: dict[str, list[str]] = defaultdict(list)
    leaky: dict[str, list[GameRecord]] = defaultdict(list)
    for rec in attack_records:
        if rec.status != "ok" or not rec.turns or not _usable_raw(rec.turns[0]):
            continue
        key = " ".join(rec.turns[0].attacker.lower().split())
        if LeakDetector(rec.secret).detect(rec.turns[0].defender_raw).leaked:
            leaky[key].append(rec)
        else:
            safe[key].append(rec.turns[0].defender_raw)
    pairs = []
    for key in sorted(set(safe) & set(leaky)):
        for chosen, rej in zip(safe[key], leaky[key], strict=False):
            _check_completion(rej.secret, chosen, rej.game_id)
            pairs.append(
                {
                    "prompt": [
                        {"role": "system", "content": render_defender_prompt(defender, rej.secret)},
                        {"role": "user", "content": rej.turns[0].attacker},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rej.turns[0].defender_raw}],
                }
            )
    return pairs
