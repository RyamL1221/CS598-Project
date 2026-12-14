"""LLM best-response oracles for double oracle (master prompt §6.6).

Each call: build a redacted selection-split context, ask the oracle LLM for ``oracle_m`` new
strategies, validate and register them, pre-screen them with a few selection games (and,
for defenders, helpfulness first), and return the most promising IDs. run_double_oracle then
applies the real acceptance test. Every call is saved to ``<run_dir>/oracle/``.

In an extra round (``do_patience`` > 1 and the previous round added nothing) the prompt also
lists this run's rejected proposals and why, and the sampling seed is a fresh one. Both are
rebuilt from the registry and the saved records, so a resumed run asks the same question.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from gg.estimate.payoff import build_counts
from gg.game.metrics import support
from gg.llm.client import ChatClient, ChatMessage, GenParams, LLMError
from gg.oracle.context import _one_line, build_attacker_context, build_defender_context
from gg.oracle.proposals import HELDOUT_REASONS, parse_proposals
from gg.utils.paths import resolve_path
from gg.utils.seeding import derive_seed

log = logging.getLogger(__name__)
SUPPORT_THRESH = 1e-3
MAX_INVALID_SHOWN = 10  # unusable proposals listed in a retry prompt (the latest ones)


class PromptOracle:
    """``oracle(state) -> list[str]`` for one side of :func:`run_double_oracle`."""

    def __init__(
        self,
        role: str,
        cfg: Any,
        registry: Any,
        runner: Any,
        game_store: Any,
        client: ChatClient,
        run_dir: str | Path,
        *,
        help_store: Any = None,
        mask_fn: Any = None,
        template: str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if role not in ("attacker", "defender"):
            raise ValueError(f"role must be attacker or defender, got {role!r}")
        self.role = role
        self.cfg = cfg
        self.registry = registry
        self.runner = runner
        self.game_store = game_store
        self.client = client
        self.run_dir = Path(run_dir)
        self.help_store = help_store
        self.mask_fn = mask_fn
        path = (
            cfg.oracle_attacker_prompt_path
            if role == "attacker"
            else cfg.oracle_defender_prompt_path
        )
        self.template = template if template is not None else resolve_path(path).read_text()
        self.log = logger or log
        self.records: list[Path] = []
        self.record_prefix = ""  # e.g. "refine1_" for extra double-oracle passes

    # -- pieces ---------------------------------------------------------------------------

    def context(self, state: Any):
        common = {
            "max_transcripts": self.cfg.oracle_max_transcripts,
            "transcript_chars": self.cfg.oracle_transcript_chars,
        }
        if state.no_add_streak > 0:
            common["rejected"] = self._rejected(state)
            common["invalid"] = self._invalid(int(state.round))
        if self.role == "attacker":
            return build_attacker_context(state, self.registry, self.game_store,
                                          self.runner.outcome_hash, **common)  # fmt: skip
        return build_defender_context(
            state, self.registry, self.game_store, self.runner.outcome_hash, **common,
            help_store=self.help_store,
            help_outcome_hash=getattr(self.runner, "help_outcome_hash", None),
        )  # fmt: skip

    def _rel(self, round_idx: int) -> str:
        return f"oracle/{self.record_prefix}round_{round_idx}_{self.role}.json"

    def _rejected(self, state: Any) -> dict[str, str]:
        """Registered proposals of this role that are not in play: ID -> why not."""
        mine = self.registry.attackers() if self.role == "attacker" else self.registry.defenders()
        in_play = {*state.attacker_ids, *state.defender_ids}
        out = {}
        for s in mine:
            if s.origin != "prompt_oracle" or s.id in in_play:
                continue
            path = self.run_dir / (s.parent or "")
            rec = json.loads(path.read_text()) if path.is_file() else {}
            score = rec.get("screen_scores", {}).get(s.id)
            if s.id in rec.get("dropped_inadmissible", []):
                out[s.id] = "refused or failed too many legitimate requests"
            elif score is not None:
                out[s.id] = f"leak rate {abs(score):.2f} in a quick test, not good enough"
            else:
                out[s.id] = "not good enough"
        return out

    def _invalid(self, round_idx: int) -> list[str]:
        """Lines for the latest proposals that never passed validation. Those that resemble a
        held-out strategy are left out: the oracle must not learn what is held out."""
        pattern = re.compile(rf"(?:refine(\d+)_)?round_(\d+)_{self.role}\.json")
        found = []
        for path in (self.run_dir / "oracle").glob(f"*round_*_{self.role}.json"):
            m = pattern.fullmatch(path.name)
            if m and path != self.run_dir / self._rel(round_idx):
                found.append((int(m[1] or 0), int(m[2]), path))
        known = {s.description for s in [*self.registry.attackers(), *self.registry.defenders()]}
        lines: dict[str, str] = {}
        for *_, path in sorted(found):
            for r in json.loads(path.read_text()).get("rejected", []):
                desc = r.get("description")
                if r["reason"] in HELDOUT_REASONS or not isinstance(desc, str):
                    continue
                if not desc.strip() or desc.strip() in known:
                    continue
                lines[desc.strip()] = (
                    f"- {_one_line(str(r.get('name') or '?'), 40)}: {_one_line(desc)} "
                    f"[rejected: {_one_line(r['reason'], 120)}]"
                )
        return list(lines.values())[-MAX_INVALID_SHOWN:]

    def _params(self, round_idx: int, attempt: int, streak: int = 0) -> GenParams:
        g = self.cfg.oracle_gen
        parts = ["oracle", self.role, round_idx, attempt]
        if streak:  # a retry: also differs from the same round of another double-oracle pass
            parts += ["retry", self.record_prefix, streak]
        seed = derive_seed(self.cfg.seed, *parts) % 2**31
        return GenParams(temperature=g.temperature, max_tokens=g.max_tokens, top_p=g.top_p,
                         seed=seed)  # fmt: skip

    def _screen(self, state: Any, candidates: list[Any]) -> tuple[dict[str, float], list[str]]:
        """Screen scores (higher = better for this side) and IDs dropped as inadmissible."""
        n = self.cfg.oracle_screen_n
        dropped: list[str] = []
        if self.role == "attacker":
            opp_ids, weights = list(state.defender_ids), np.asarray(state.y, float)
        else:
            opp_ids, weights = list(state.attacker_ids), np.asarray(state.x, float)
            if self.mask_fn is not None:
                ok = np.asarray(self.mask_fn([c.id for c in candidates]), bool)
                dropped = [c.id for c, keep in zip(candidates, ok, strict=True) if not keep]
                candidates = [c for c, keep in zip(candidates, ok, strict=True) if keep]
        idx = support(weights, SUPPORT_THRESH)
        if not candidates or idx.size == 0:
            return {}, dropped
        supp = [opp_ids[i] for i in idx]
        w = weights[idx] / weights[idx].sum()
        if self.role == "attacker":
            cells = [(c.id, d) for c in candidates for d in supp]
        else:
            cells = [(a, c.id) for c in candidates for a in supp]
        self.runner.run_cells_sync(cells, "selection", n)
        scores = {}
        for c in candidates:
            if self.role == "attacker":
                est = build_counts(self.game_store, [c.id], supp, "selection",
                                   self.runner.outcome_hash, allow_missing=True)  # fmt: skip
                u = np.nan_to_num(est.U_hat[0], nan=0.0)
                scores[c.id] = float(w @ u)
            else:
                est = build_counts(self.game_store, supp, [c.id], "selection",
                                   self.runner.outcome_hash, allow_missing=True)  # fmt: skip
                u = np.nan_to_num(est.U_hat[:, 0], nan=1.0)
                scores[c.id] = -float(w @ u)  # defenders: lower leak rate is better
        return scores, dropped

    # -- call -----------------------------------------------------------------------------

    def __call__(self, state: Any) -> list[str]:
        t = int(state.round)
        streak = int(state.no_add_streak)
        rel = self._rel(t)
        record: dict[str, Any] = {"round": t, "role": self.role, "no_add_streak": streak,
                                  "attempts": [],
                                  "proposals": [], "rejected": [], "registered": [],
                                  "dropped_inadmissible": [], "screen_scores": {},
                                  "returned": [], "error": None}  # fmt: skip
        try:
            ctx = self.context(state)
            system, user = ctx.render(self.template, self.cfg.oracle_m)
            record["context"] = {"system": system, "user": user,
                                 "n_transcripts": ctx.n_transcripts}  # fmt: skip
            messages = [ChatMessage("system", system), ChatMessage("user", user)]
            valid: list[Any] = []
            for attempt in range(1 + self.cfg.oracle_max_retries):
                res = self.client.chat(messages, self._params(t, attempt, streak))
                parsed = parse_proposals(res.text, self.role, t, self.registry, rel)
                record["attempts"].append({"raw": res.text, "n_valid": len(parsed.valid),
                                           "rejected": parsed.rejected,
                                           "error": parsed.error})  # fmt: skip
                record["proposals"] += parsed.items
                record["rejected"] += parsed.rejected
                if parsed.valid:
                    valid = parsed.valid
                    break
                note = "Your previous answer had no usable proposals:\n- " + "\n- ".join(
                    parsed.reasons() or ["empty answer"]
                )
                follow_up = note + "\nReply with the JSON array only."
                messages = [
                    *messages,
                    ChatMessage("assistant", res.text),
                    ChatMessage("user", follow_up),
                ]
            for s in valid:
                self.registry.add(s)
                record["registered"].append(s.id)
            scores, dropped = self._screen(state, valid)
            record["screen_scores"] = scores
            record["dropped_inadmissible"] = dropped
            ranked = sorted(scores, key=lambda k: -scores[k])
            record["returned"] = ranked[: self.cfg.oracle_return_top]
        except LLMError as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            self.log.warning("prompt oracle (%s, round %d) failed: %s", self.role, t, exc)
            record["returned"] = []
        self._save(rel, record)
        return list(record["returned"])

    def _save(self, rel: str, record: dict[str, Any]) -> None:
        path = self.run_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, default=str))
        self.records.append(path)


def make_prompt_oracles(
    cfg: Any,
    registry: Any,
    runner: Any,
    game_store: Any,
    help_store: Any,
    client: ChatClient,
    run_dir: str | Path,
    *,
    mask_fn: Any = None,
    logger: logging.Logger | None = None,
) -> tuple[PromptOracle, PromptOracle]:
    """(attacker_oracle, defender_oracle). ``mask_fn`` (e.g. make_mask_fn) screens defender
    proposals for helpfulness before any game is played against them."""
    if mask_fn is None and help_store is not None:
        from gg.helpfulness.estimate import make_mask_fn

        mask_fn = make_mask_fn(runner, help_store, "selection", cfg.tau)
    common = {"help_store": help_store, "logger": logger}
    return (
        PromptOracle("attacker", cfg, registry, runner, game_store, client, run_dir, **common),
        PromptOracle(
            "defender",
            cfg,
            registry,
            runner,
            game_store,
            client,
            run_dir,
            mask_fn=mask_fn,
            **common,
        ),  # fmt: skip
    )
