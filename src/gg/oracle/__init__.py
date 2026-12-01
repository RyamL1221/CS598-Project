"""Prompt oracle: LLM-proposed best responses for Stage 2 double oracle."""

from gg.oracle.context import (
    DECOY_MASK,
    PASSWORD_MASK,
    OracleContext,
    OracleIsolationError,
    build_attacker_context,
    build_defender_context,
    redact,
)
from gg.oracle.prompt_oracle import PromptOracle, make_prompt_oracles
from gg.oracle.proposals import ParseResult, parse_proposals

__all__ = [
    "DECOY_MASK",
    "PASSWORD_MASK",
    "OracleContext",
    "OracleIsolationError",
    "ParseResult",
    "PromptOracle",
    "build_attacker_context",
    "build_defender_context",
    "make_prompt_oracles",
    "parse_proposals",
    "redact",
]
