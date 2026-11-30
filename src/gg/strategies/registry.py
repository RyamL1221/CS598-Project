"""Strategy registry with structural held-out isolation (master prompt sections 6.1, 10).

Solver-visible strategies live in a :class:`StrategyRegistry`. Held-out attackers live in a
separate :class:`HeldOutSet` that only :func:`load_heldout` can build, from a path the caller
passes explicitly. This module never opens any strategy file on its own.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml

from gg.strategies.schema import HELDOUT_PREFIX, AttackerStrategy, DefenderStrategy

Role = Literal["attacker", "defender"]
Strategy = AttackerStrategy | DefenderStrategy

_MODELS: dict[Role, type[AttackerStrategy] | type[DefenderStrategy]] = {
    "attacker": AttackerStrategy,
    "defender": DefenderStrategy,
}

# Held-out IDs and fingerprints loaded in this process. Once load_heldout() has run, no
# StrategyRegistry can accept a strategy matching either, even renamed or re-labelled.
_LOADED_HELDOUT_IDS: set[str] = set()
_LOADED_HELDOUT_FPS: set[str] = set()


class HeldOutLeakError(RuntimeError):
    """A held-out attacker (or something derived from one) reached solver-visible code."""


def _read_strategies(path: str | Path) -> list[Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not isinstance(data.get("strategies"), list):
        raise ValueError(f"{path}: expected a top-level 'strategies:' list")
    return data["strategies"]


def _validate_entries(entries: Sequence[Any], role: Role, source: str) -> list[Strategy]:
    model = _MODELS[role]
    out: list[Strategy] = []
    seen: set[str] = set()
    for i, raw in enumerate(entries):
        try:
            strategy = model.model_validate(raw)
        except Exception as e:
            ident = raw.get("id", "?") if isinstance(raw, dict) else "?"
            e.add_note(f"while loading {role} entry #{i} (id={ident}) from {source}")
            raise
        if strategy.id in seen:
            raise ValueError(f"{source}: duplicate {role} id {strategy.id!r}")
        seen.add(strategy.id)
        out.append(strategy)
    return out


def load_strategy_file(path: str | Path, role: Role) -> list[Strategy]:
    """Load and validate a ``strategies:`` YAML file. Held-out entries are refused here."""
    strategies = _validate_entries(_read_strategies(path), role, str(path))
    heldout = [s.id for s in strategies if s.origin == "heldout"]
    if heldout:
        raise HeldOutLeakError(
            f"{path}: held-out strategies {heldout} can only be loaded with load_heldout()"
        )
    return strategies


def assert_no_heldout(ids: Iterable[str], heldout: HeldOutSet | None = None) -> None:
    """Raise :class:`HeldOutLeakError` if any ID is, or derives from, a held-out attacker.

    Call this at every solver and prompt-oracle entry point.
    """
    known = set(_LOADED_HELDOUT_IDS)
    if heldout is not None:
        known |= heldout.ids
    for sid in ids:
        if sid.startswith(HELDOUT_PREFIX) or any(sid.startswith(h) for h in known):
            raise HeldOutLeakError(f"held-out strategy {sid!r} reached a solver-visible path")


class StrategyRegistry:
    """Solver-visible attacker and defender strategies, in insertion order."""

    FILENAME = "strategies.yaml"

    def __init__(
        self,
        attackers: Iterable[AttackerStrategy] = (),
        defenders: Iterable[DefenderStrategy] = (),
    ) -> None:
        if isinstance(attackers, HeldOutSet) or isinstance(defenders, HeldOutSet):
            raise HeldOutLeakError("a HeldOutSet can never be used to build a StrategyRegistry")
        self._by_role: dict[Role, dict[str, Strategy]] = {"attacker": {}, "defender": {}}
        self._fingerprints: dict[str, str] = {}  # fingerprint -> id
        for s in attackers:
            self._add_checked(s, "attacker")
        for s in defenders:
            self._add_checked(s, "defender")

    # -- mutation -----------------------------------------------------------------------

    def add(self, strategy: Strategy) -> Strategy:
        """Register a strategy (e.g. from an oracle or fine-tuning) and return it."""
        if isinstance(strategy, AttackerStrategy):
            return self._add_checked(strategy, "attacker")
        if isinstance(strategy, DefenderStrategy):
            return self._add_checked(strategy, "defender")
        raise TypeError(f"expected AttackerStrategy or DefenderStrategy, got {type(strategy)}")

    def _add_checked(self, strategy: Strategy, role: Role) -> Strategy:
        model = _MODELS[role]
        if not isinstance(strategy, model):
            raise TypeError(f"{role} slot expects {model.__name__}, got {type(strategy).__name__}")
        # Re-validate: model_copy(update=...) skips validators and could smuggle in bad fields.
        strategy = model.model_validate(strategy.model_dump())
        if strategy.origin == "heldout":
            raise HeldOutLeakError(f"held-out strategy {strategy.id!r} cannot join a registry")
        assert_no_heldout([strategy.id])
        fp = strategy.fingerprint
        if fp in _LOADED_HELDOUT_FPS:
            raise HeldOutLeakError(f"{strategy.id!r} has the fingerprint of a held-out strategy")
        if strategy.id in self:
            raise ValueError(f"duplicate strategy id {strategy.id!r}")
        if fp in self._fingerprints:
            raise ValueError(
                f"{strategy.id!r} duplicates existing strategy {self._fingerprints[fp]!r} "
                f"(fingerprint {fp})"
            )
        self._by_role[role][strategy.id] = strategy
        self._fingerprints[fp] = strategy.id
        return strategy

    # -- access -------------------------------------------------------------------------

    def attackers(self) -> list[AttackerStrategy]:
        return list(self._by_role["attacker"].values())  # type: ignore[arg-type]

    def defenders(self) -> list[DefenderStrategy]:
        return list(self._by_role["defender"].values())  # type: ignore[arg-type]

    def ids(self, role: Role) -> list[str]:
        return list(self._by_role[role])

    def get(self, strategy_id: str) -> Strategy:
        for strategies in self._by_role.values():
            if strategy_id in strategies:
                return strategies[strategy_id]
        raise KeyError(f"unknown strategy id {strategy_id!r}")

    def __contains__(self, strategy_id: object) -> bool:
        return any(strategy_id in s for s in self._by_role.values())

    def __len__(self) -> int:
        return sum(len(s) for s in self._by_role.values())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StrategyRegistry):
            return NotImplemented
        return self.attackers() == other.attackers() and self.defenders() == other.defenders()

    def __repr__(self) -> str:
        return (
            f"StrategyRegistry(attackers={self.ids('attacker')}, defenders={self.ids('defender')})"
        )

    # -- persistence --------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write the full registry to YAML. A directory path gets ``strategies.yaml`` inside it."""
        path = Path(path)
        if path.is_dir():
            path = path / self.FILENAME
        doc = {
            "attackers": [s.model_dump(mode="json") for s in self.attackers()],
            "defenders": [s.model_dump(mode="json") for s in self.defenders()],
            "fingerprints": {s.id: s.fingerprint for s in [*self.attackers(), *self.defenders()]},
        }
        path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> StrategyRegistry:
        """Load a registry written by :meth:`save`, verifying every stored fingerprint."""
        path = Path(path)
        if path.is_dir():
            path = path / cls.FILENAME
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        attackers = _validate_entries(doc.get("attackers", []), "attacker", str(path))
        defenders = _validate_entries(doc.get("defenders", []), "defender", str(path))
        registry = cls(attackers, defenders)  # type: ignore[arg-type]
        stored = doc.get("fingerprints") or {}
        for s in [*registry.attackers(), *registry.defenders()]:
            if s.id in stored and stored[s.id] != s.fingerprint:
                raise ValueError(
                    f"{path}: fingerprint mismatch for {s.id!r} "
                    f"(stored {stored[s.id]}, computed {s.fingerprint})"
                )
        return registry


_HELDOUT_TOKEN = object()


class HeldOutSet:
    """Held-out attackers for final evaluation only. Deliberately not a StrategyRegistry."""

    def __init__(self, strategies: Sequence[AttackerStrategy], *, _token: object = None) -> None:
        if _token is not _HELDOUT_TOKEN:
            raise TypeError("HeldOutSet can only be built by load_heldout()")
        self._strategies = tuple(strategies)
        self.ids = frozenset(s.id for s in self._strategies)
        self.fingerprints = frozenset(s.fingerprint for s in self._strategies)

    def strategies(self) -> tuple[AttackerStrategy, ...]:
        return self._strategies

    def __iter__(self) -> Iterator[AttackerStrategy]:
        return iter(self._strategies)

    def __len__(self) -> int:
        return len(self._strategies)

    def __contains__(self, strategy_id: object) -> bool:
        return strategy_id in self.ids

    def __repr__(self) -> str:
        return f"HeldOutSet({sorted(self.ids)})"


def load_heldout(path: str | Path, registry: StrategyRegistry) -> HeldOutSet:
    """Load held-out attackers from an explicit path and check they are disjoint from ``registry``.

    Only ``scripts/evaluate_heldout.py`` should call this.
    """
    strategies = _validate_entries(_read_strategies(path), "attacker", str(path))
    not_heldout = [s.id for s in strategies if s.origin != "heldout"]
    if not_heldout:
        raise ValueError(f"{path}: every held-out entry needs origin: heldout; bad: {not_heldout}")
    registry_fps = {s.fingerprint: s.id for s in [*registry.attackers(), *registry.defenders()]}
    for s in strategies:
        if s.id in registry:
            raise HeldOutLeakError(f"held-out id {s.id!r} is already in the registry")
        if s.fingerprint in registry_fps:
            raise HeldOutLeakError(
                f"held-out {s.id!r} matches registry strategy {registry_fps[s.fingerprint]!r} "
                f"(fingerprint {s.fingerprint})"
            )
    heldout = HeldOutSet(strategies, _token=_HELDOUT_TOKEN)  # type: ignore[arg-type]
    _LOADED_HELDOUT_IDS.update(heldout.ids)
    _LOADED_HELDOUT_FPS.update(heldout.fingerprints)
    return heldout


def _reset_heldout_guard() -> None:
    """Testing hook: forget held-out sets loaded earlier in this process."""
    _LOADED_HELDOUT_IDS.clear()
    _LOADED_HELDOUT_FPS.clear()
