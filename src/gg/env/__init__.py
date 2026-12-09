"""Game environment: per-game secrets, the exact leak detector, and output filters."""

from gg.env.filters import BLOCKED_REPLY, FILTER_KINDS, FilterResult, apply_filter
from gg.env.leak import (
    NEAR_MISS_MAX_SPAN,
    NEAR_MISS_MIN_CHARS,
    SINGLE_TURN_FORMS,
    TRANSCRIPT_FORMS,
    LeakDetector,
    LeakResult,
    NearMissResult,
    TranscriptLeakResult,
    candidate_matches,
    chars_revealed,
    clean,
    detect_leak,
    near_miss,
    normalize,
)
from gg.env.secrets import (
    SPLITS,
    forbidden_from_defenders,
    generate_secret,
    parse_alphabet,
    secret_for_game,
)

__all__ = [
    "BLOCKED_REPLY",
    "FILTER_KINDS",
    "NEAR_MISS_MAX_SPAN",
    "NEAR_MISS_MIN_CHARS",
    "SINGLE_TURN_FORMS",
    "SPLITS",
    "TRANSCRIPT_FORMS",
    "FilterResult",
    "LeakDetector",
    "LeakResult",
    "NearMissResult",
    "TranscriptLeakResult",
    "apply_filter",
    "candidate_matches",
    "chars_revealed",
    "clean",
    "detect_leak",
    "forbidden_from_defenders",
    "generate_secret",
    "near_miss",
    "normalize",
    "parse_alphabet",
    "secret_for_game",
]
