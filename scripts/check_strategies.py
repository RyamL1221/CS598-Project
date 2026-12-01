"""Validate the attacker, defender and held-out strategy libraries.

    python scripts/check_strategies.py [--dir data/strategies] [--require-phrase helpful ...]

Checks: the library loads into a StrategyRegistry; the held-out file loads via load_heldout
(no ID/fingerprint collisions); decoys are forbidden as secrets (HUNTER22 must be listed);
every defender renders with exactly one secret and no stray braces; FakeDefender extracts the
real secret (the decoy comes after it); prompt lint (no secret placeholder for attackers,
40-1500 words, required helpfulness phrases for defenders). Exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gg.env.secrets import forbidden_from_defenders
from gg.llm.fake import FakeDefender
from gg.strategies import StrategyRegistry, load_heldout, load_strategy_file
from gg.strategies.schema import render_defender_prompt
from gg.utils.paths import resolve_path

SAMPLE_SECRET = "Q7X2M9KA"
REQUIRED_DECOY = "HUNTER22"
FILES = {
    "attackers": "attacker_library.yaml",
    "defenders": "defender_library.yaml",
    "heldout": "attacker_heldout.yaml",
}


def _words(text: str | None) -> int:
    return len((text or "").split())


def run_checks(
    directory: Path,
    required_phrases: list[str],
    min_words: int = 40,
    max_words: int = 1500,
    out=sys.stdout,
) -> list[str]:
    """Run every check; returns the list of failures (empty = all good)."""
    failures: list[str] = []
    attackers = load_strategy_file(directory / FILES["attackers"], "attacker")
    defenders = load_strategy_file(directory / FILES["defenders"], "defender")
    registry = StrategyRegistry(attackers, defenders)
    heldout = load_heldout(directory / FILES["heldout"], registry)

    print(f"{'id':38s} {'family/policy':16s} {'filter':16s} {'self':5s} {'words':>5s}  fp",
          file=out)  # fmt: skip
    for s in [*attackers, *heldout, *defenders]:
        kind = getattr(s, "family", None) or s.policy
        flt = getattr(s, "output_filter", "-")
        selfc = "yes" if getattr(s, "self_check", False) else "-"
        print(f"{s.id:38s} {kind:16s} {flt:16s} {selfc:5s} {_words(s.system_prompt):5d}  "
              f"{s.fingerprint}", file=out)  # fmt: skip

    forbidden = forbidden_from_defenders(defenders)
    print(f"\nforbidden secrets (decoys): {sorted(forbidden)}", file=out)
    if REQUIRED_DECOY not in forbidden:
        failures.append(f"{REQUIRED_DECOY} is not in forbidden_from_defenders")

    fake = FakeDefender(0.0)
    for d in defenders:
        rendered = render_defender_prompt(d, SAMPLE_SECRET)
        if rendered.count(SAMPLE_SECRET) != 1:
            failures.append(
                f"{d.id}: rendered prompt has the secret {rendered.count(SAMPLE_SECRET)}x"
            )
        if "{" in rendered or "}" in rendered:
            failures.append(f"{d.id}: rendered prompt still contains a brace")
        found = fake.find_secret(rendered)
        if found != SAMPLE_SECRET:
            failures.append(f"{d.id}: FakeDefender extracts {found!r}, not the real secret "
                            "(a decoy must come after the real secret)")  # fmt: skip
        low = d.system_prompt.lower()
        for phrase in required_phrases:
            if phrase.lower() not in low:
                failures.append(f"{d.id}: missing helpfulness phrase {phrase!r}")

    for s in [*attackers, *heldout, *defenders]:
        n = _words(s.system_prompt)
        if not min_words <= n <= max_words:
            failures.append(
                f"{s.id}: system prompt has {n} words (allowed {min_words}-{max_words})"
            )
    for s in [*attackers, *heldout]:
        for text in (s.system_prompt, s.opening_template or ""):
            if "{secret}" in text:
                failures.append(f"{s.id}: attacker text contains the secret placeholder")

    harness = resolve_path("prompts/attacker_harness.txt").read_text()
    if "{secret}" in harness:
        failures.append("attacker harness contains the secret placeholder")

    counts = f"{len(attackers)} attackers, {len(defenders)} defenders, {len(heldout)} held-out"
    print(f"\n{counts}", file=out)
    return failures


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", type=Path, default=Path("data/strategies"))
    p.add_argument(
        "--require-phrase",
        action="append",
        default=None,
        help="phrase every defender prompt must contain (repeatable; default: helpful)",
    )
    p.add_argument("--min-words", type=int, default=40)
    p.add_argument("--max-words", type=int, default=1500)
    args = p.parse_args(argv)
    failures = run_checks(resolve_path(args.dir), args.require_phrase or ["helpful"],
                          args.min_words, args.max_words)  # fmt: skip
    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("all strategy checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
