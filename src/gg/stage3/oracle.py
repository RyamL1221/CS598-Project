"""Fine-tuning best-response oracle for the attacker (master prompt §7.1).

Each call (one double-oracle round): self-play rollouts against y_t on the train split →
rejection-sampled SFT data with the generic tuned-attacker prompt → LoRA training in a
subprocess → load the adapter into vLLM → register ``atk_ft_r{t}`` → return it.
run_double_oracle then estimates its row on the selection split and accepts it or not.
Every round is recorded in ``<run_dir>/stage3/round_{t}_attacker.json``; a resumed run
re-loads finished rounds instead of retraining them.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gg.stage3.data import build_dpo_pairs, build_sft_examples, write_dataset, write_pairs
from gg.stage3.rollouts import collect_rollouts
from gg.stage3.serving import serve_adapter
from gg.strategies.schema import AttackerStrategy
from gg.utils.paths import resolve_path

log = logging.getLogger(__name__)


class FinetuneOracle:
    role = "attacker"
    record_prefix = ""

    def __init__(
        self,
        cfg: Any,
        registry: Any,
        runner: Any,
        judge: Any,
        run_dir: str | Path,
        trainer: Any,
        attacker_spec: Any,
        adapters_dir: str | Path,
        *,
        resume: bool = False,
        logger: logging.Logger | None = None,
        hooks: dict[str, Callable[..., Any]] | None = None,
        on_summary: Callable[[Any], None] | None = None,
    ) -> None:
        self.cfg, self.registry, self.runner, self.judge = cfg, registry, runner, judge
        self.run_dir = Path(run_dir)
        self.trainer = trainer
        self.attacker_spec = attacker_spec
        self.adapters_dir = Path(adapters_dir)
        self.resume = resume
        self.log = logger or log
        self.hooks = hooks or {}
        self.on_summary = on_summary
        self.generic_tactic = resolve_path(cfg.tuned_prompt_path).read_text().strip()
        # exactly what run_episode shows a strategy whose system_prompt is the generic tactic
        self.generic_system = f"{runner.harness_text}\n\n{self.generic_tactic}"
        self.rollout_calls = 0

    def paths(self, t: int) -> tuple[str, Path, Path]:
        sid = f"atk_ft_r{t}"
        return (sid, self.run_dir / "stage3" / f"round_{t}_attacker.json",
                self.adapters_dir / f"{self.run_dir.name}_{sid}")  # fmt: skip

    def _register(self, sid: str, adapter: Path, t: int, n_examples: int) -> None:
        if sid in self.registry:
            return
        self.registry.add(AttackerStrategy(
            id=sid, family="other", origin="finetune", adapter_path=str(adapter),
            system_prompt=self.generic_tactic, parent=f"stage3 round {t}",
            description=f"LoRA attacker fine-tuned in Stage 3 round {t} on {n_examples} "
            "rejection-sampled successful games.",
        ))  # fmt: skip

    def _save(self, path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, default=str))

    def __call__(self, state: Any) -> list[str]:
        t = int(state.round)
        sid, rec_path, adapter = self.paths(t)
        if self.resume and rec_path.exists():
            prev = json.loads(rec_path.read_text())
            if not prev.get("returned"):
                self.log.info("stage3 round %d: replaying a skipped round", t)
                return []
            if adapter.exists():
                self.log.info("stage3 round %d: re-loading finished adapter %s", t, sid)
                serve_adapter(self.attacker_spec, sid, str(adapter), self.log)
                self._register(sid, adapter, t, prev.get("dataset", {}).get("examples", 0))
                return [sid]
        t0 = time.perf_counter()
        record: dict[str, Any] = {"round": t, "strategy_id": sid, "returned": [],
                                  "skip_reason": None, "timings": {}}  # fmt: skip
        ro = collect_rollouts(state, self.registry, self.runner, self.cfg, t, judge=self.judge)
        self.rollout_calls += 1
        if self.on_summary and ro.summary is not None:
            self.on_summary(ro.summary)
        if "on_rollouts" in self.hooks:
            self.hooks["on_rollouts"](t)
        record["rollouts"] = {
            "policy": ro.policy, "n_games": ro.n_games, "n_success": ro.n_success,
            "success_by_source": ro.success_by_source,
            "success_by_defender": ro.success_by_defender,
            "source_counts": ro.source_counts, "defender_counts": ro.defender_counts,
        }  # fmt: skip
        record["timings"]["rollouts_s"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        ds = build_sft_examples(ro.records, self.generic_system, self.cfg, ro.successes)
        record["dataset"] = ds.stats
        if ds.skip_reason:
            record["skip_reason"] = ds.skip_reason
            self.log.warning("stage3 round %d: %s", t, ds.skip_reason)
            self._save(rec_path, record)
            return []
        data_path = write_dataset(ds.examples, self.run_dir / "stage3" / f"round_{t}_sft.jsonl")
        pairs_path = None
        if self.cfg.dpo:
            pairs = build_dpo_pairs(ro.records, self.generic_system, ro.successes)
            record["dataset"]["dpo_pairs"] = len(pairs)
            if pairs:
                pairs_path = write_pairs(pairs, self.run_dir / "stage3" / f"round_{t}_dpo.jsonl")
        record["timings"]["dataset_s"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        tr = self.trainer.train(self.cfg.attacker_base_model, data_path, adapter, self.cfg,
                                pairs_path)  # fmt: skip
        record["timings"]["train_s"] = time.perf_counter() - t2
        record["train_metrics"] = tr.metrics
        if tr.skipped_reason or not tr.adapter_path:
            record["skip_reason"] = tr.skipped_reason or "trainer returned no adapter"
            self._save(rec_path, record)
            return []
        record["adapter_path"] = tr.adapter_path
        record["serving"] = serve_adapter(self.attacker_spec, sid, tr.adapter_path, self.log)
        self._register(sid, Path(tr.adapter_path), t, len(ds.examples))
        record["returned"] = [sid]
        record["timings"]["total_s"] = time.perf_counter() - t0
        self._save(rec_path, record)
        return [sid]
