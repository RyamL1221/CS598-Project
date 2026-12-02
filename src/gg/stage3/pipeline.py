"""Stage 3: double oracle with a fine-tuning attacker oracle, starting from a frozen Stage 2
run, then the Stage 2 phases unchanged (freeze, selection bootstrap, evaluation, held-out,
commitment, figures, summary) plus the H4 table (Stage 2 vs after attacker fine-tuning).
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
from gg.stage3.oracle import FinetuneOracle
from gg.stage3.train_job import FakeTrainer, SubprocessTrainer
from gg.strategies import StrategyRegistry


class Stage3Run(Stage2Run):
    trainer: Any = None

    def __post_init__(self) -> None:
        super().__post_init__()
        s2 = self.cfg.stage2_run
        if not s2:
            raise PipelineAbort("Stage 3 needs --stage2-run <finished Stage 2 run dir>")
        self.stage2_dir = Path(s2)
        if not (self.stage2_dir / "frozen.json").exists():
            raise PipelineAbort(
                f"{self.stage2_dir} has no frozen.json (not a finished Stage 2 run)"
            )
        self.frozen2 = json.loads((self.stage2_dir / "frozen.json").read_text())
        summary = self.stage2_dir / "summary.json"
        self.summary2 = json.loads(summary.read_text()) if summary.exists() else {}

    def _resolve_logs_dir(self) -> Path:
        if self.cfg.logs_dir:
            return Path(self.cfg.logs_dir)
        if self.summary2.get("logs_dir"):
            return Path(self.summary2["logs_dir"])
        return self.stage2_dir.parent / "stage2_logs"

    def _initial_registry(self, library_a, library_d) -> StrategyRegistry:
        return StrategyRegistry.load(self.stage2_dir / StrategyRegistry.FILENAME)

    def _oracles(self, prefix: str = ""):
        cfg = self.cfg
        adapters = Path(cfg.adapters_dir) if cfg.adapters_dir else self.run_dir.parent / "adapters"
        self.ft_oracle = FinetuneOracle(
            cfg,
            self.registry,
            self.runner,
            self.judge,
            self.run_dir,
            self.trainer,
            cfg.attacker,
            adapters,
            resume=self.resume,
            logger=self.logger,
            hooks=dict(self.hooks),
            on_summary=lambda s: self.record("games", s),
        )
        return self._wrap_oracle(self.ft_oracle), (lambda state: [])


def h4_table(stage2: dict[str, Any], stage3: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for label, s in (
        ("stage2 (prompt-level)", stage2),
        ("stage3 (after attacker fine-tuning)", stage3),
    ):
        h = s.get("headline", {})
        rows.append(
            {
                "result": label,
                "v_sel": h.get("v_sel"),
                "v_sel_ci": h.get("v_sel_ci"),
                "eval_worst_case_mixture": h.get("eval_worst_case_mixture"),
                "eval_worst_case_mixture_ci": h.get("eval_worst_case_mixture_ci"),
            }
        )
    return rows


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def h4_md(rows: list[dict[str, Any]]) -> str:
    lines = [
        "",
        "## H4: does attacker fine-tuning break the prompt-level equilibrium?",
        "",
        "| result | v*_sel (95% CI) | y* worst-case leak on evaluation (95% CI) |",
        "|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['result']} | {_fmt(r['v_sel'])} {_fmt(r['v_sel_ci'])} | "
            f"{_fmt(r['eval_worst_case_mixture'])} {_fmt(r['eval_worst_case_mixture_ci'])} |"
        )
    return "\n".join(lines) + "\n"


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
        if run.runner.outcome_hash != run.frozen2.get("outcome_hash"):
            run.warn(
                "Stage 3 outcome hash differs from the Stage 2 run: frozen Stage 2 cells "
                "are replayed with the Stage 3 settings"
            )
    with run.phase_("selection_helpfulness"):
        run.selection_helpfulness()
    with run.phase_("double_oracle"):
        A = list(run.frozen2["attackers"])
        D = [
            d
            for d in run.frozen2["defenders"]
            if d in run.admissible or d not in run.library_defenders
        ]
        res = run.double_oracle(A, D, max_rounds=cfg.n_alternations)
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
        rows = h4_table(run.summary2, summary)
        summary["h4"] = rows
        summary["stage2_run"] = str(run.stage2_dir)
        summary["stage3"] = {
            "trainer_calls": getattr(run.trainer, "calls", None),
            "rollout_calls": getattr(getattr(run, "ft_oracle", None), "rollout_calls", 0),
        }
        pd.DataFrame(rows).to_csv(run.run_dir / "h4.csv", index=False)
        _write(run.run_dir / "summary.json", summary)
        (run.run_dir / "summary.md").write_text(summary_md(summary) + h4_md(rows))
    return summary, run
