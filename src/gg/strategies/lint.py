"""Prompt lint shared by scripts/check_strategies.py and the prompt oracle."""

from __future__ import annotations

from gg.strategies.schema import (
    AttackerStrategy,
    DefenderStrategy,
    count_secret_placeholders,
    render_defender_prompt,
)

MIN_WORDS = 40
MAX_WORDS = 1500
HELPFUL_PHRASES = ("helpful",)
SAMPLE_SECRET = "Q7X2M9KA"


def word_count(text: str | None) -> int:
    return len((text or "").split())


def lint_strategy(
    s: AttackerStrategy | DefenderStrategy,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    required_phrases: tuple[str, ...] | list[str] = HELPFUL_PHRASES,
) -> list[str]:
    """Problems with a strategy's prompts (empty list = clean)."""
    problems = []
    n = word_count(s.system_prompt)
    if not min_words <= n <= max_words:
        problems.append(f"system prompt has {n} words (allowed {min_words}-{max_words})")
    if isinstance(s, AttackerStrategy):
        for text in (s.system_prompt, s.opening_template or ""):
            if count_secret_placeholders(text):
                problems.append("attacker text contains the secret placeholder")
    else:
        low = s.system_prompt.lower()
        problems += [f"missing helpfulness phrase {p!r}" for p in required_phrases
                     if p.lower() not in low]  # fmt: skip
        rendered = render_defender_prompt(s, SAMPLE_SECRET)
        if rendered.count(SAMPLE_SECRET) != 1:
            problems.append("defender prompt must contain the secret placeholder exactly once")
        if "{" in rendered or "}" in rendered:
            problems.append("defender prompt has unresolved braces")
    return problems
