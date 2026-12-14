"""Stage 3: double oracle with fine-tuning oracles for both roles.

Starts from a frozen Stage 2 run (``--stage2-run``) or, with ``--warm-start``, from the library
game alone; ``--import-from`` merges tuned checkpoints of other Stage 3 runs (no retraining).
Schedule: alternating (attacker oracle on even rounds, defender oracle on odd rounds, patience 2
x ``do_patience``) or simultaneous. Then the Stage 2 phases unchanged (freeze, selection
bootstrap, evaluation, held-out, commitment, figures, summary) plus the H4 table.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from gg.llm.client import ChatClient
from gg.stage2.pipeline import PipelineAbort, Stage2Run, _write, summary_md
from gg.stage3.h4 import h4_analysis, h4_md
from gg.stage3.oracle import FinetuneOracle
from gg.stage3.serving import serve_adapter
from gg.stage3.train_job import FakeTrainer, SubprocessTrainer
from gg.strategies import StrategyRegistry


class Stage3Run(Stage2Run):
    trainer: Any = None

    def __post_init__(self) -> None:
        super().__post_init__()
        cfg = self.cfg
        self.stage2_dir = Path(cfg.stage2_run) if cfg.stage2_run else None
        self.frozen2: dict[str, Any] = {}
        self.summary2: dict[str, Any] = {}
        self.imported: dict[str, list[str]] = {"attackers": [], "defenders": []}
        if self.stage2_dir is None:
            if not cfg.warm_start:
                raise PipelineAbort(
                    "Stage 3 needs --stage2-run <finished Stage 2 run dir> or --warm-start"
                )
            return
        if not (self.stage2_dir / "frozen.json").exists():
            raise PipelineAbort(
                f"{self.stage2_dir} has no frozen.json (not a finished Stage 2 run)"
            )
        self.frozen2 = json.loads((self.stage2_dir / "frozen.json").read_text())
        summary = self.stage2_dir / "summary.json"
        self.summary2 = json.loads(summary.read_text()) if summary.exists() else {}

    def _resolve_logs_dir(self) -> Path:
        if self.cfg.logs_dir or self.stage2_dir is None:
            return super()._resolve_logs_dir()
        if self.summary2.get("logs_dir"):
            return Path(self.summary2["logs_dir"])
        return self.stage2_dir.parent / "stage2_logs"

    def _initial_registry(self, library_a, library_d) -> StrategyRegistry:
        if self.stage2_dir is None:
            return super()._initial_registry(library_a, library_d)
        return StrategyRegistry.load(self.stage2_dir / StrategyRegistry.FILENAME)

    def import_strategies(self) -> None:
        """Add other runs' tuned checkpoints (never retrained) and re-load their adapters."""
        for d in self.cfg.import_from:
            reg = StrategyRegistry.load(Path(d) / StrategyRegistry.FILENAME)
            for s in [*reg.attackers(), *reg.defenders()]:
                if s.origin != "finetune":
                    continue
                role = "attackers" if s.id.startswith("atk_") else "defenders"
                if s.id not in self.registry:
                    self.registry.add(s)  # fingerprint + held-out guards apply
                spec = self.cfg.attacker if role == "attackers" else self.cfg.defender
                serve_adapter(spec, s.id, s.adapter_path, self.logger)
                if s.id not in self.imported[role]:
                    self.imported[role].append(s.id)
        if self.cfg.import_from:
            self.registry.save(self.run_dir)
            self.logger.info("imported tuned strategies: %s", self.imported)

    def _oracles(self, prefix: str = ""):
        cfg = self.cfg
        adapters = Path(cfg.adapters_dir) if cfg.adapters_dir else self.run_dir.parent / "adapters"
        common = {
            "resume": self.resume,
            "logger": self.logger,
            "hooks": dict(self.hooks),
            "on_summary": lambda s: self.record("games", s),
        }
        self.ft_oracle = FinetuneOracle(
            cfg,
            self.registry,
            self.runner,
            self.judge,
            self.run_dir,
            self.trainer,
            cfg.attacker,
            adapters,
            role="attacker",
            **common,
        )
        self.ft_defender = FinetuneOracle(
            cfg,
            self.registry,
            self.runner,
            self.judge,
            self.run_dir,
            self.trainer,
            cfg.defender,
            adapters,
            role="defender",
            mask_fn=self.mask_fn,
            **common,
        )
        return self._wrap_oracle(self.ft_oracle), self._wrap_oracle(self.ft_defender)


def _schedule(cfg: Any) -> tuple[int, int, Any]:
    """(max_rounds, patience, active_oracles). Alternating rounds ask one oracle each, so one
    unit of ``do_patience`` is two rounds there: both oracles had a turn and added nothing."""
    if cfg.schedule == "alternating":
        return 2 * cfg.n_alternations, 2 * cfg.do_patience, (lambda t: (t % 2 == 0, t % 2 == 1))
    return cfg.n_alternations, cfg.do_patience, None


def run_stage3(
    cfg: Any,
    run_dir: str | Path,
    logger: logging.Logger,
    *,
    resume: bool = False,
    hooks: Mapping[str, Callable[..., Any]] | None = None,
    client_overrides: Mapping[str, ChatClient] | None = None,
    trainer: Any = None,
) -> tuple[dict[str, Any], Stage3Run]:
    t0 = time.perf_counter()
    run = Stage3Run(
        cfg,
        Path(run_dir),
        logger,
        resume=resume,
        hooks=hooks or {},
        client_overrides=client_overrides or {},
    )
    run.trainer = trainer or (FakeTrainer() if cfg.trainer == "fake" else SubprocessTrainer())
    with run.phase_("setup"):
        run.setup()
        if run.frozen2 and run.runner.outcome_hash != run.frozen2.get("outcome_hash"):
            run.warn(
                "Stage 3 outcome hash differs from the Stage 2 run: frozen Stage 2 cells "
                "are replayed with the Stage 3 settings"
            )
        run.import_strategies()
    with run.phase_("selection_helpfulness"):
        run.selection_helpfulness()
    with run.phase_("double_oracle"):
        if run.frozen2:
            A0 = list(run.frozen2["attackers"])
            D0 = [
                d
                for d in run.frozen2["defenders"]
                if d in run.admissible or d not in run.library_defenders
            ]
            label_a = "(a) Stage 2 frozen (prompt-level)"
        else:
            A0, D0 = list(run.library_attackers), list(run.admissible)
            label_a = "(a) library round-0 game (warm start, no Stage 2)"
        imp_d = [d for d in run.imported["defenders"] if d not in D0]
        imp_d = [d for d, ok in zip(imp_d, run.mask_fn(imp_d), strict=True) if ok] if imp_d else []
        A = A0 + [a for a in run.imported["attackers"] if a not in A0]
        D = D0 + imp_d
        max_rounds, patience, active = _schedule(cfg)
        res = run.double_oracle(
            A, D, max_rounds=max_rounds, patience=patience, active_oracles=active
        )
        run.results["do"] = {"status": res.status, "rounds": len(res.rounds)}
    with run.phase_("freeze"):
        run.freeze(list(res.attacker_ids), list(res.defender_ids))
    if cfg.run_evaluation:
        with run.phase_("evaluation"):
            run.evaluation()
    if cfg.run_heldout:
        with run.phase_("heldout"):
            run.heldout()
    with run.phase_("commitment"):
        run.commitment()
    with run.phase_("figures"):
        run.figures(res)
    with run.phase_("summary"):
        run.run_checks()
        summary = run.summary(res, time.perf_counter() - t0)
        ev = run.results.get("evaluation")
        h_eval = {d: v["h_hat"] for d, v in ev["helpfulness_eval"].items()} if ev else None
        configs = [
            (label_a, A0, D0),
            ("(b) attacker-tuned", run.A, D0),
            ("(c) both tuned", run.A, run.D),
        ]
        rows = h4_analysis(
            run.est_sel,
            getattr(run, "est_eval", None) if ev else None,
            h_eval,
            configs,
            B=cfg.bootstrap_B,
            seed=cfg.seed,
        )
        summary.update(
            {
                "h4": rows,
                "stage2_run": str(run.stage2_dir) if run.stage2_dir else None,
                "warm_start": bool(cfg.warm_start),
                "imported": run.imported,
                "schedule": cfg.schedule,
                "stage3": {
                    "trainer_calls": getattr(run.trainer, "calls", None),
                    "attacker_rollout_calls": getattr(
                        getattr(run, "ft_oracle", None), "rollout_calls", 0
                    ),
                    "defender_rollout_calls": getattr(
                        getattr(run, "ft_defender", None), "rollout_calls", 0
                    ),
                },
            }
        )
        pd.DataFrame(rows).to_csv(run.run_dir / "h4.csv", index=False)
        _write(run.run_dir / "summary.json", summary)
        (run.run_dir / "summary.md").write_text(summary_md(summary) + h4_md(rows))
    return summary, run
