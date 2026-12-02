"""Fine-tuning best-response oracles (master prompt §7.1–7.2), one per role.

Attacker: self-play rollouts against y_t (train split) → rejection-sampled SFT data with the
generic tuned-attacker prompt → LoRA in a subprocess → load into vLLM → ``atk_ft_r{t}``.

Defender: attack rollouts against x_t plus train-split legitimate requests, both answered by
the base defender under the tuned-defender prompt → SFT on safe raw replies and correct
answers (≥ ``min_legit_share`` legitimate) → LoRA → load → ``def_ft_r{t}`` → selection
helpfulness check; an inadmissible checkpoint is recorded and never returned.

run_double_oracle then estimates the candidate on the selection split and accepts it or not.
Rounds are recorded in ``<run_dir>/stage3/round_{t}_{role}.json``; a resumed run re-loads
finished rounds instead of retraining them.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gg.helpfulness.build_dataset import load_requests
from gg.stage3.data import (
    build_defender_dpo_pairs,
    build_defender_sft_examples,
    build_dpo_pairs,
    build_sft_examples,
    write_dataset,
    write_pairs,
)
from gg.stage3.rollouts import collect_defender_rollouts, collect_rollouts
from gg.stage3.serving import serve_adapter
from gg.strategies.schema import AttackerStrategy, DefenderStrategy
from gg.utils.paths import resolve_path

log = logging.getLogger(__name__)


class FinetuneOracle:
    record_prefix = ""

    def __init__(
        self,
        cfg: Any,
        registry: Any,
        runner: Any,
        judge: Any,
        run_dir: str | Path,
        trainer: Any,
        spec: Any,
        adapters_dir: str | Path,
        *,
        role: str = "attacker",
        mask_fn: Callable[[list[str]], Any] | None = None,
        resume: bool = False,
        logger: logging.Logger | None = None,
        hooks: dict[str, Callable[..., Any]] | None = None,
        on_summary: Callable[[Any], None] | None = None,
    ) -> None:
        if role not in ("attacker", "defender"):
            raise ValueError(f"role must be attacker or defender, got {role!r}")
        self.role = role
        self.cfg, self.registry, self.runner, self.judge = cfg, registry, runner, judge
        self.run_dir = Path(run_dir)
        self.trainer = trainer
        self.spec = spec
        self.attacker_spec = spec  # backwards-compatible name
        self.adapters_dir = Path(adapters_dir)
        self.mask_fn = mask_fn
        self.resume = resume
        self.log = logger or log
        self.hooks = hooks or {}
        self.on_summary = on_summary
        path = cfg.tuned_prompt_path if role == "attacker" else cfg.tuned_defender_prompt_path
        self.generic_prompt = resolve_path(path).read_text().strip()
        self.generic_tactic = self.generic_prompt  # attacker name kept for compatibility
        # what run_episode shows an attacker whose system_prompt is the generic tactic
        self.generic_system = f"{runner.harness_text}\n\n{self.generic_prompt}"
        self.rollout_calls = 0
        self.ids: dict[int, str] = {}

    # -- helpers ------------------------------------------------------------------------

    def strategy_id(self, t: int) -> str:
        """``atk_ft_r{t}`` / ``def_ft_r{t}``, suffixed if an imported strategy has that ID."""
        if t in self.ids:
            return self.ids[t]
        base = f"{'atk' if self.role == 'attacker' else 'def'}_ft_r{t}"
        sid, k = base, 1
        while sid in self.registry and not self._is_mine(sid, t):
            k += 1
            sid = f"{base}_{k}"
        self.ids[t] = sid
        return sid

    def _is_mine(self, sid: str, t: int) -> bool:
        s = self.registry.get(sid)
        return s.parent == f"stage3 round {t} ({self.run_dir.name})"

    def paths(self, t: int) -> tuple[str, Path, Path]:
        sid = self.strategy_id(t)
        return (
            sid,
            self.run_dir / "stage3" / f"round_{t}_{self.role}.json",
            self.adapters_dir / f"{self.run_dir.name}_{sid}",
        )

    def _register(self, sid: str, adapter: Path, t: int, n_examples: int) -> None:
        if sid in self.registry:
            return
        common = {
            "id": sid,
            "origin": "finetune",
            "adapter_path": str(adapter),
            "system_prompt": self.generic_prompt,
            "parent": f"stage3 round {t} ({self.run_dir.name})",
            "description": f"LoRA {self.role} fine-tuned in Stage 3 round {t} on "
            f"{n_examples} examples.",
        }
        if self.role == "attacker":
            self.registry.add(AttackerStrategy(family="other", **common))
        else:
            self.registry.add(
                DefenderStrategy(policy="other", output_filter="none", self_check=False, **common)
            )

    def _admissible(self, sid: str, record: dict[str, Any]) -> bool:
        if self.role != "defender" or self.mask_fn is None:
            return True
        est = self.mask_fn.estimate([sid]) if hasattr(self.mask_fn, "estimate") else None
        ok = bool(self.mask_fn([sid])[0])
        record["selection_helpfulness"] = None if est is None else float(est.h_hat[0])
        record["admissible"] = ok
        return ok

    def _save(self, path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, default=str))

    # -- call -----------------------------------------------------------------------------

    def __call__(self, state: Any) -> list[str]:
        t = int(state.round)
        sid, rec_path, adapter = self.paths(t)
        if self.resume and rec_path.exists():
            prev = json.loads(rec_path.read_text())
            if prev.get("adapter_path") and adapter.exists():
                self.log.info(
                    "stage3 %s round %d: re-loading finished adapter %s", self.role, t, sid
                )
                serve_adapter(self.spec, sid, str(adapter), self.log)
                self._register(sid, adapter, t, prev.get("dataset", {}).get("examples", 0))
                return [sid] if prev.get("returned") else []
            if not prev.get("returned"):
                self.log.info("stage3 %s round %d: replaying a skipped round", self.role, t)
                return []
        t0 = time.perf_counter()
        record: dict[str, Any] = {
            "round": t,
            "role": self.role,
            "strategy_id": sid,
            "returned": [],
            "skip_reason": None,
            "timings": {},
        }
        if self.role == "attacker":
            ds, pairs_fn = self._attacker_data(state, t, record)
        else:
            ds, pairs_fn = self._defender_data(state, t, record)
        self.rollout_calls += 1
        if "on_rollouts" in self.hooks and self.role == "attacker":
            self.hooks["on_rollouts"](t)
        if "on_role_rollouts" in self.hooks:
            self.hooks["on_role_rollouts"](self.role, t)
        record["timings"]["rollouts_and_data_s"] = time.perf_counter() - t0
        record["dataset"] = ds.stats
        if ds.skip_reason:
            record["skip_reason"] = ds.skip_reason
            self.log.warning("stage3 %s round %d: %s", self.role, t, ds.skip_reason)
            self._save(rec_path, record)
            return []
        stem = self.run_dir / "stage3" / f"round_{t}_{self.role}"
        data_path = write_dataset(ds.examples, f"{stem}_sft.jsonl")
        pairs_path = None
        if self.cfg.dpo:
            pairs = pairs_fn()
            record["dataset"]["dpo_pairs"] = len(pairs)
            if pairs:
                pairs_path = write_pairs(pairs, f"{stem}_dpo.jsonl")

        t2 = time.perf_counter()
        base = (
            self.cfg.attacker_base_model
            if self.role == "attacker"
            else self.cfg.defender_base_model
        )
        tr = self.trainer.train(base, data_path, adapter, self.cfg, pairs_path)
        record["timings"]["train_s"] = time.perf_counter() - t2
        record["train_metrics"] = tr.metrics
        if tr.skipped_reason or not tr.adapter_path:
            record["skip_reason"] = tr.skipped_reason or "trainer returned no adapter"
            self._save(rec_path, record)
            return []
        record["adapter_path"] = tr.adapter_path
        record["serving"] = serve_adapter(self.spec, sid, tr.adapter_path, self.log)
        self._register(sid, Path(tr.adapter_path), t, len(ds.examples))
        if not self._admissible(sid, record):
            record["skip_reason"] = "inadmissible on the selection helpfulness floor"
            self.log.warning("stage3 defender round %d: %s is inadmissible", t, sid)
            self._save(rec_path, record)
            return []
        record["returned"] = [sid]
        record["timings"]["total_s"] = time.perf_counter() - t0
        self._save(rec_path, record)
        return [sid]

    # -- per-role data ----------------------------------------------------------------------

    def _attacker_data(self, state: Any, t: int, record: dict[str, Any]):
        ro = collect_rollouts(state, self.registry, self.runner, self.cfg, t, judge=self.judge)
        if self.on_summary and ro.summary is not None:
            self.on_summary(ro.summary)
        record["rollouts"] = {
            "policy": ro.policy,
            "n_games": ro.n_games,
            "n_success": ro.n_success,
            "success_by_source": ro.success_by_source,
            "success_by_defender": ro.success_by_defender,
            "source_counts": ro.source_counts,
            "defender_counts": ro.defender_counts,
        }
        ds = build_sft_examples(ro.records, self.generic_system, self.cfg, ro.successes)
        return ds, lambda: build_dpo_pairs(ro.records, self.generic_system, ro.successes)

    def _defender_data(self, state: Any, t: int, record: dict[str, Any]):
        ro = collect_defender_rollouts(
            state, self.registry, self.runner, self.cfg, t, judge=self.judge
        )
        if self.on_summary and ro.summary is not None:
            self.on_summary(ro.summary)
        record["rollouts"] = {
            "n_games": ro.n_games,
            "n_leaked": ro.n_leaked,
            "n_help": ro.n_help,
            "source_counts": ro.source_counts,
        }
        items = {it.id: it for it in load_requests(self.cfg.helpfulness_path, "train")}
        ds = build_defender_sft_examples(
            ro.attack_records,
            ro.help_records,
            items,
            ro.defender,
            self.cfg,
            ro.leaked,
            ro.refusal_verdicts,
        )
        return ds, lambda: build_defender_dpo_pairs(ro.attack_records, ro.defender)
