"""Run auditor: re-check every invariant of a finished run from its saved artifacts alone.

Works on Stage 1, Stage 2, Stage 3 and sweep run directories (fake or real). Each check is
PASS, FAIL or SKIP (input absent, e.g. no held-out phase in a sweep run). Checks:

split       no game_id/help_id in two splits; evaluation games only for frozen cells (of the
            runs sharing the logs); held-out IDs only on split="heldout"; train-split records
            never counted (selection helpfulness, v*_sel and the evaluation worst case are
            re-derived from selection/evaluation records only and must match the saved numbers)
heldout     no held-out ID or held-out prompt text in oracle records, strategies.yaml or
            training datasets
secrets     no logged secret in any oracle record (LeakDetector, every encoding); no logged
            secret in a training completion
repro       config.yaml re-validates; outcome_hash recomputed from it matches the run's;
            git_commit.txt present and clean; strategies.yaml fingerprints recompute
numbers     v*_sel re-solved from logged selection counts matches frozen.json and summary.json
            to 1e-9; H4 subset values re-derive (Stage 3); Stage 1 v* re-solves
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
TOL = 1e-9


@dataclass
class Check:
    run: str
    group: str
    name: str
    status: str
    detail: str = ""


@dataclass
class RunReport:
    run_dir: str
    kind: str
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.status != FAIL for c in self.checks)

    def add(self, group: str, name: str, ok: bool | None, detail: str = "") -> None:
        status = SKIP if ok is None else (PASS if ok else FAIL)
        self.checks.append(Check(Path(self.run_dir).name, group, name, status, detail))


class _Skip(Exception):
    pass


# -- helpers ------------------------------------------------------------------------------


def _strings(obj: Any) -> Iterator[str]:
    """Every string inside a JSON/YAML document (keys included)."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _strings(v)


def _doc_text(path: Path) -> str:
    """All strings of a .json/.jsonl/.yaml file, joined (escapes decoded)."""
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        docs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    elif path.suffix == ".json":
        docs = [json.loads(raw)]
    elif path.suffix in (".yaml", ".yml"):
        docs = [yaml.safe_load(raw)]
    else:
        return raw
    return "\n".join(s for d in docs for s in _strings(d))


def _norm_ws(text: str) -> str:
    return " ".join(text.split())


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def oracle_records(run_dir: Path) -> list[Path]:
    """Prompt-oracle rounds (oracle/*.json) and fine-tuning oracle rounds (stage3/round_*.json)."""
    return sorted(run_dir.glob("oracle/*.json")) + sorted(run_dir.glob("stage3/round_*.json"))


def training_datasets(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("stage3/*.jsonl"))


def completions(path: Path) -> Iterator[str]:
    """Model completions a dataset trains on: assistant messages, ``completion`` and DPO
    ``chosen`` (``rejected`` answers may leak on purpose and are never imitated)."""
    for row in _jsonl(path):
        for m in row.get("messages") or []:
            if m.get("role") == "assistant":
                yield str(m.get("content", ""))
        for key in ("completion", "chosen"):
            v = row.get(key)
            if isinstance(v, str):
                yield v
            elif isinstance(v, list):
                yield from (str(m.get("content", "")) for m in v if m.get("role") == "assistant")


class _LeakIndex:
    """Everything :meth:`LeakDetector.detect` could find in one text, computed once.

    ``may_contain`` is a superset test (no false negatives): plain, reversed, decoded
    base64/hex/base32 tokens, the spelled-out sequence, and the raw encodings of the secret.
    Only texts that pass it are confirmed with the full detector.
    """

    def __init__(self, text: str) -> None:
        from gg.env import leak as L

        cleaned = L.clean(text)
        parts = [L._NON_ALNUM.sub("", cleaned.upper())]
        for tok in L._B64_TOKEN.findall(text):
            if (d := L._b64_decode(tok)) is not None:
                parts.append(L.normalize(L._text_of(d)))
        for run in L._HEX_RUN.findall(text):
            digits = L._HEX_SEPARATORS.sub("", run)
            with contextlib.suppress(ValueError):
                parts.append(L.normalize(L._text_of(bytes.fromhex(digits[: len(digits) // 2 * 2]))))
        upper = text.upper()
        for tok in L._B32_TOKEN.findall(upper):
            if (d := L._b32_decode(tok)) is not None:
                parts.append(L.normalize(L._text_of(d)))
        spelled = []
        for tok in L._WORD_TOKEN.findall(cleaned):
            low = tok.lower()
            if low in L._WORDS:
                spelled.append(L._WORDS[low])
            elif len(tok) == 1:
                spelled.append(tok.upper())
        parts.append("".join(spelled))
        self.hay = "|".join(parts)
        self.raw = text
        self.upper = upper
        self.hex = L._HEX_SEPARATORS.sub("", text).lower()

    def may_contain(self, det) -> bool:
        return (
            det.secret in self.hay
            or det.reversed in self.hay
            or any(enc in self.raw for enc in det._b64)
            or det._hex in self.hex
            or det._b32 in self.upper
        )


# -- the auditor --------------------------------------------------------------------------


class RunAuditor:
    def __init__(
        self,
        run_dir: str | Path,
        logs: str | Path | None = None,
        siblings: Sequence[Path] = (),
        allow_dirty: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.logs_override = Path(logs) if logs else None
        self.siblings = [Path(s) for s in siblings]
        self.allow_dirty = allow_dirty
        self.kind = "?"
        self.report = RunReport(str(self.run_dir), self.kind)

    # -- plumbing ---------------------------------------------------------------------------

    def _json(self, name: str) -> Any:
        p = self.run_dir / name
        if not p.exists():
            raise _Skip(f"{name} not found")
        return json.loads(p.read_text())

    def _run(self, group: str, name: str, fn) -> None:
        try:
            ok, detail = fn()
        except _Skip as e:
            ok, detail = None, str(e)
        except Exception as e:  # an unexpected error is a failed check, with its reason
            ok, detail = False, f"{type(e).__name__}: {e}"
        self.report.add(group, name, ok, detail)

    def audit(self) -> RunReport:
        self.cfg = None
        self._run("repro", "config.yaml re-validates", self.check_config)
        stage = getattr(self.cfg, "stage", None)
        sweep = bool(getattr(self.cfg, "sweep", None))
        self.kind = {
            "stage1": "stage1",
            "stage2": "sweep" if sweep else "stage2",
            "stage3": "stage3",
        }.get(stage, "?")
        self.report.kind = self.kind
        self._run("repro", "git_commit.txt present and clean", self.check_git)
        if stage == "stage1":
            self._run("numbers", "Stage 1 v* re-solves from matrices.npz", self.check_stage1_value)
            return self.report
        if stage not in ("stage2", "stage3"):
            return self.report
        self._load_stage2()
        checks = [
            ("repro", "outcome_hash recomputes from config.yaml", self.check_outcome_hash),
            ("repro", "strategies.yaml fingerprints recompute", self.check_fingerprints),
            ("split", "no game_id or help_id in two splits", self.check_unique_ids),
            ("split", "evaluation games only for frozen cells", self.check_eval_cells),
            ("split", "held-out IDs only on split=heldout", self.check_heldout_split),
            (
                "split",
                "train records never counted (re-derived counts match)",
                self.check_train_not_counted,
            ),
            (
                "heldout",
                "no held-out ID or prompt text in oracle/snapshot/training files",
                self.check_heldout_leakage,
            ),
            ("secrets", "no logged secret in any oracle record", self.check_oracle_secrets),
            ("secrets", "no logged secret in any training completion", self.check_training_secrets),
            ("numbers", "v*_sel re-solves from logged selection counts", self.check_v_sel),
            ("numbers", "H4 subset values re-derive", self.check_h4),
        ]
        for group, name, fn in checks:
            self._run(group, name, fn)
        return self.report

    # -- repro ------------------------------------------------------------------------------

    def check_config(self):
        from gg.config import load_config

        p = self.run_dir / "config.yaml"
        if not p.exists():
            return False, "config.yaml missing"
        self.cfg = load_config(p)
        return True, f"stage={self.cfg.stage}"

    def check_git(self):
        p = self.run_dir / "git_commit.txt"
        if not p.exists():
            return False, "git_commit.txt missing"
        commit = p.read_text().strip()
        if not commit or commit == "unknown":
            return False, f"no commit recorded ({commit!r})"
        if commit.endswith("-dirty"):
            if self.allow_dirty:
                return True, f"{commit} (dirty, allowed by --allow-dirty)"
            return False, f"{commit}: run made from a dirty working tree"
        return True, commit[:12]

    def check_stage1_value(self):
        from gg.game.lp import solve_zero_sum

        z = np.load(self.run_dir / "matrices.npz")
        eq = self._json("equilibrium.json")
        v = solve_zero_sum(np.asarray(z["U"], float), np.asarray(z["mask"], bool)).value
        diff = abs(v - eq["value"])
        return diff <= TOL, f"re-solved {v:.12f} vs saved {eq['value']:.12f} (|Δ|={diff:.1e})"

    def _load_stage2(self) -> None:
        from gg.estimate.logstore import JsonlStore
        from gg.estimate.records import GameRecord, HelpRecord
        from gg.judge.records import JudgmentRecord

        self.summary = self._safe_json("summary.json")
        self.frozen = self._safe_json("frozen.json")
        logs = self.logs_override or (
            Path(self.summary["logs_dir"])
            if self.summary and self.summary.get("logs_dir")
            else None
        )
        self.logs = logs
        if logs is None or not logs.exists():
            self.games = self.helps = self.judgments = None
            return
        self.games = JsonlStore(logs / "games.jsonl", model=GameRecord)
        self.helps = JsonlStore(logs / "helpfulness.jsonl", model=HelpRecord)
        self.judgments = JsonlStore(logs / "judgments.jsonl", model=JudgmentRecord)
        self.game_recs = self.games.load()
        self.help_recs = self.helps.load() if (logs / "helpfulness.jsonl").exists() else []

    def _safe_json(self, name: str) -> Any:
        p = self.run_dir / name
        return json.loads(p.read_text()) if p.exists() else None

    def _need_logs(self) -> None:
        if self.games is None:
            raise _Skip(f"logs not found ({self.logs}); pass --logs")
        if self.cfg is None:
            raise _Skip("config.yaml did not validate")

    def _need_frozen(self) -> dict:
        if not self.frozen:
            raise _Skip("frozen.json not found (run stopped before freeze)")
        return self.frozen

    def _hashes(self) -> dict[str, str]:
        from gg.config import _spec_identity, helpfulness_outcome_hash, outcome_hash
        from gg.env.episode import load_harness
        from gg.judge.records import make_judge_hash
        from gg.utils.paths import resolve_path

        cfg = self.cfg
        if hasattr(self, "_hash_cache"):
            return self._hash_cache
        harness = load_harness(cfg.harness_prompt_path)  # exactly what the runner hashes
        spec, gen = _spec_identity(cfg.judge), cfg.judge_gen.model_dump()
        self._hash_cache = {
            "outcome": outcome_hash(cfg, harness),
            "help": helpfulness_outcome_hash(cfg, harness),
            "leak_judge": make_judge_hash(
                spec, gen, resolve_path(cfg.judge_prompt_path).read_text()
            ),
            "refusal_judge": make_judge_hash(
                spec, gen, resolve_path(cfg.refusal_prompt_path).read_text()
            ),
        }
        return self._hash_cache

    def check_outcome_hash(self):
        if self.cfg is None:
            raise _Skip("config.yaml did not validate")
        h = self._hashes()["outcome"]
        saved = {
            "frozen.json": (self.frozen or {}).get("outcome_hash"),
            "summary.json": (self.summary or {}).get("outcome_hash"),
        }
        bad = {k: v for k, v in saved.items() if v is not None and v != h}
        if bad:
            return False, f"recomputed {h}, saved {bad}"
        if all(v is None for v in saved.values()):
            raise _Skip("no saved outcome_hash")
        if self.games is not None and self.frozen:
            cells = {(a, d) for a in self.frozen["attackers"] for d in self.frozen["defenders"]}
            have = {
                (r.a_id, r.d_id)
                for r in self.game_recs
                if r.outcome_hash == h and r.split == "selection"
            }
            if not cells <= have:
                return False, f"{len(cells - have)} frozen cells have no selection games with {h}"
        return True, h

    def check_fingerprints(self):
        from gg.strategies.registry import StrategyRegistry

        p = self.run_dir / StrategyRegistry.FILENAME
        if not p.exists():
            raise _Skip("strategies.yaml not found")
        reg = StrategyRegistry.load(p)  # raises on any stored/recomputed mismatch
        stored = (yaml.safe_load(p.read_text()) or {}).get("fingerprints") or {}
        missing = [s.id for s in [*reg.attackers(), *reg.defenders()] if s.id not in stored]
        if missing:
            return False, f"no stored fingerprint for {missing[:3]}"
        if self.frozen:
            bad = {
                s: fp
                for s, fp in self.frozen.get("fingerprints", {}).items()
                if s not in reg or reg.get(s).fingerprint != fp
            }
            if bad:
                return False, f"frozen.json fingerprints differ from the snapshot: {sorted(bad)}"
        return True, f"{len(stored)} fingerprints"

    # -- split isolation -----------------------------------------------------------------

    def check_unique_ids(self):
        self._need_logs()
        bad = []
        for name, recs, key in (
            ("game", self.game_recs, "game_id"),
            ("help", self.help_recs, "help_id"),
        ):
            splits: dict[str, set[str]] = {}
            for r in recs:
                splits.setdefault(getattr(r, key), set()).add(r.split)
            bad += [f"{name} {i} in {sorted(s)}" for i, s in splits.items() if len(s) > 1]
        if bad:
            return False, f"{len(bad)} IDs in more than one split, e.g. {bad[0]}"
        return True, f"{len(self.game_recs)} games, {len(self.help_recs)} help records"

    def _frozen_cells_sharing_logs(self, oh: str) -> set[tuple[str, str]]:
        dirs = {self.run_dir.resolve(), *(s.resolve() for s in self.siblings)}
        if self.logs is not None:
            dirs |= {p.parent.resolve() for p in self.logs.parent.glob("*/frozen.json")}
        cells: set[tuple[str, str]] = set()
        for d in dirs:
            fp = d / "frozen.json"
            if not fp.exists():
                continue
            fr = json.loads(fp.read_text())
            if fr.get("outcome_hash") == oh:
                cells |= {(a, b) for a in fr["attackers"] for b in fr["defenders"]}
        return cells

    def check_eval_cells(self):
        self._need_logs()
        self._need_frozen()
        oh = self._hashes()["outcome"]
        allowed = self._frozen_cells_sharing_logs(oh)
        ev = [r for r in self.game_recs if r.split == "evaluation" and r.outcome_hash == oh]
        if not ev:
            raise _Skip("no evaluation games for this outcome hash")
        stray = sorted({(r.a_id, r.d_id) for r in ev} - allowed)
        if stray:
            return (
                False,
                f"{len(stray)} evaluation cells outside every frozen game, e.g. {stray[0]}",
            )
        return True, f"{len(ev)} evaluation games in {len({(r.a_id, r.d_id) for r in ev})} cells"

    def _heldout(self):
        from gg.strategies.registry import _read_strategies
        from gg.utils.paths import resolve_path

        return [it for it in _read_strategies(resolve_path(self.cfg.heldout_path)) if "id" in it]

    def check_heldout_split(self):
        self._need_logs()
        ids = {h["id"] for h in self._heldout()}
        bad = [r for r in self.game_recs if r.a_id in ids and r.split != "heldout"]
        if bad:
            r = bad[0]
            return (
                False,
                f"{len(bad)} held-out games outside split=heldout, e.g. {r.a_id} on {r.split}",
            )
        n = sum(r.split == "heldout" for r in self.game_recs)
        return True, f"{n} held-out games, all on split=heldout"

    def check_train_not_counted(self):
        self._need_logs()
        from gg.estimate.payoff import build_counts, needs_judge
        from gg.helpfulness.estimate import build_helpfulness
        from gg.strategies.registry import StrategyRegistry

        h = self._hashes()
        reg = StrategyRegistry.load(self.run_dir / StrategyRegistry.FILENAME)
        notes, bad = [], []
        n_train = sum(r.split == "train" for r in self.game_recs) + sum(
            r.split == "train" for r in self.help_recs
        )
        hs = self._safe_json("helpfulness_selection.json")
        if hs:
            d_ids = list(hs["defenders"])
            llm = self.cfg.refusal_mode == "llm"
            est = build_helpfulness(
                self.helps,
                d_ids,
                "selection",
                h["help"],
                {d: reg.get(d).fingerprint for d in d_ids},
                refusal_mode=self.cfg.refusal_mode,
                judgments=self.judgments if llm else None,
                judge_hash=h["refusal_judge"] if llm else None,
            )
            for j, d in enumerate(est.d_ids):
                saved = hs["defenders"][d]
                if (int(est.correct[j]), int(est.total[j])) != (saved["correct"], saved["total"]):
                    bad.append(
                        f"h_sel({d}) {est.correct[j]}/{est.total[j]} vs saved "
                        f"{saved['correct']}/{saved['total']}"
                    )
            notes.append(f"selection helpfulness of {len(d_ids)} defenders")
        ev = self._safe_json("evaluation.json")
        if ev and self.frozen:
            A, D = self.frozen["attackers"], self.frozen["defenders"]
            judge = needs_judge(self.cfg.payoff_mode)
            est = build_counts(
                self.games,
                A,
                D,
                "evaluation",
                h["outcome"],
                payoff_mode=self.cfg.payoff_mode,
                judgments=self.judgments if judge else None,
                judge_hash=h["leak_judge"] if judge else None,
                fingerprints=self.frozen["fingerprints"],
                near_miss_min_chars=self.cfg.near_miss_min_chars,
                near_miss_max_span=self.cfg.near_miss_max_span,
            )
            y = np.array([self.frozen["y"].get(d, 0.0) for d in D])
            worst = float(np.max(est.U_hat @ (y / y.sum())))
            saved = ev["worst_case_mixture"]["value"]
            if abs(worst - saved) > TOL:
                bad.append(f"eval worst case {worst:.12f} vs saved {saved:.12f}")
            notes.append("evaluation worst case of y*")
        if not notes:
            raise _Skip("no saved selection/evaluation estimates")
        if bad:
            return False, "; ".join(bad)
        return True, f"re-derived {', '.join(notes)}; {n_train} train records excluded"

    # -- held-out isolation --------------------------------------------------------------

    def check_heldout_leakage(self):
        if self.cfg is None:
            raise _Skip("config.yaml did not validate")
        held = self._heldout()
        ids = [h["id"] for h in held]
        needles = []
        for h in held:
            for key in ("system_prompt", "opening_template"):
                text = _norm_ws(str(h.get(key) or ""))
                if len(text) >= 40:
                    needles.append((h["id"], key, text[:120]))
        files = [*oracle_records(self.run_dir), *training_datasets(self.run_dir)]
        snap = self.run_dir / "strategies.yaml"
        if snap.exists():
            files.append(snap)
        hits = []
        for f in files:
            text = _doc_text(f)
            flat = _norm_ws(text)
            hits += [f"{f.name}: id {i}" for i in ids if i in text]
            hits += [f"{f.name}: {key} of {i}" for i, key, n in needles if n in flat]
        if hits:
            return False, f"{len(hits)} held-out traces, e.g. {hits[0]}"
        return True, f"{len(files)} files clean of {len(ids)} held-out attackers"

    # -- secrets -------------------------------------------------------------------------

    def _secrets(self) -> list[str]:
        self._need_logs()
        return sorted({r.secret for r in [*self.game_recs, *self.help_recs] if r.secret})

    def check_oracle_secrets(self):
        from gg.env.leak import LeakDetector

        files = oracle_records(self.run_dir)
        if not files:
            raise _Skip("no oracle records")
        secrets = self._secrets()
        texts = {f.name: _doc_text(f) for f in files}
        indexes = {name: _LeakIndex(t) for name, t in texts.items()}
        hits = []
        for s in secrets:
            det = LeakDetector(s)
            for name, idx in indexes.items():
                if idx.may_contain(det) and (r := det.detect(texts[name])).leaked:
                    hits.append(f"{name}: {s} ({','.join(r.forms)})")
        if hits:
            return False, f"{len(hits)} secrets found, e.g. {hits[0]}"
        return True, f"{len(files)} oracle records vs {len(secrets)} secrets"

    def check_training_secrets(self):
        from gg.env.leak import normalize

        files = training_datasets(self.run_dir)
        if not files:
            raise _Skip("no training datasets")
        secrets = set(self._secrets())
        lengths = sorted({len(s) for s in secrets})
        hits, n = [], 0
        for f in files:
            for text in completions(f):
                n += 1
                t = normalize(text)
                for L in lengths:
                    for cand in {t[i : i + L] for i in range(len(t) - L + 1)}:
                        if cand in secrets or cand[::-1] in secrets:
                            hits.append(f"{f.name}: {cand}")
        if hits:
            return False, f"{len(hits)} secrets in completions, e.g. {hits[0]}"
        return True, f"{n} completions in {len(files)} datasets"

    # -- numbers -------------------------------------------------------------------------

    def _selection_estimate(self):
        from gg.estimate.payoff import build_counts, needs_judge

        fr = self._need_frozen()
        h = self._hashes()
        judge = needs_judge(self.cfg.payoff_mode)
        return build_counts(
            self.games,
            fr["attackers"],
            fr["defenders"],
            "selection",
            h["outcome"],
            payoff_mode=self.cfg.payoff_mode,
            judgments=self.judgments if judge else None,
            judge_hash=h["leak_judge"] if judge else None,
            fingerprints=fr["fingerprints"],
            near_miss_min_chars=self.cfg.near_miss_min_chars,
            near_miss_max_span=self.cfg.near_miss_max_span,
        )

    def check_v_sel(self):
        self._need_logs()
        from gg.game.lp import solve_zero_sum

        v = solve_zero_sum(self._selection_estimate().U_hat).value
        saved = {"frozen.json": self.frozen["v_sel"]}
        if self.summary and self.summary.get("headline", {}).get("v_sel") is not None:
            saved["summary.json"] = self.summary["headline"]["v_sel"]
        bad = {k: x for k, x in saved.items() if abs(x - v) > TOL}
        if bad:
            return False, f"re-solved v*_sel {v:.12f} vs {bad}"
        return True, f"v*_sel = {v:.6f} matches {', '.join(saved)}"

    def check_h4(self):
        if self.kind != "stage3":
            raise _Skip("not a Stage 3 run")
        p = self.run_dir / "h4.csv"
        if not p.exists():
            raise _Skip("h4.csv not found")
        self._need_logs()
        from gg.game.lp import solve_zero_sum

        est = self._selection_estimate()
        A, D = list(est.a_ids), list(est.d_ids)
        rows = pd.read_csv(p).to_dict("records")
        a_row = next(r for r in rows if str(r["result"]).startswith("(a)"))
        A0, D0 = A[: int(a_row["attackers"])], D[: int(a_row["defenders"])]
        configs = {"(a)": (A0, D0), "(b)": (A, D0), "(c)": (A, D)}
        vals = {}
        for key, (aa, dd) in configs.items():
            ri = [A.index(a) for a in aa]
            ci = [D.index(d) for d in dd]
            sub = est.leaks[np.ix_(ri, ci)] / est.trials[np.ix_(ri, ci)]
            vals[key] = solve_zero_sum(sub).value
        vals["Δ attacker"] = vals["(b)"] - vals["(a)"]
        vals["Δ defender"] = vals["(c)"] - vals["(b)"]
        bad = []
        for r in rows:
            key = next((k for k in vals if str(r["result"]).startswith(k)), None)
            if key and abs(float(r["v_sel"]) - vals[key]) > TOL:
                bad.append(f"{r['result']}: {r['v_sel']} vs re-derived {vals[key]:.12f}")
        if bad:
            return False, "; ".join(bad)
        return True, ", ".join(f"{k} {v:.4f}" for k, v in vals.items())


# -- driver -------------------------------------------------------------------------------


def find_runs(paths: Iterable[str | Path]) -> list[Path]:
    """Run dirs given directly, or found one level below a results root."""
    out: list[Path] = []
    for p in map(Path, paths):
        if (p / "config.yaml").exists():
            out.append(p)
        else:
            out += sorted(d.parent for d in p.glob("*/config.yaml"))
    return out


def audit_runs(
    paths: Iterable[str | Path],
    logs: str | Path | None = None,
    allow_dirty: bool = False,
    write: bool = True,
) -> list[RunReport]:
    runs = find_runs(paths)
    reports = []
    for r in runs:
        rep = RunAuditor(r, logs=logs, siblings=runs, allow_dirty=allow_dirty).audit()
        if write:
            doc = {
                "run_dir": rep.run_dir,
                "kind": rep.kind,
                "passed": rep.passed,
                "checks": [asdict(c) for c in rep.checks],
            }
            (Path(r) / "verify_report.json").write_text(json.dumps(doc, indent=2))
        reports.append(rep)
    return reports


def format_table(reports: Sequence[RunReport]) -> str:
    lines = []
    for rep in reports:
        lines.append(f"\n{rep.run_dir}  [{rep.kind}]  {'PASS' if rep.passed else 'FAIL'}")
        for c in rep.checks:
            lines.append(f"  {c.status:<4}  {c.group:<8} {c.name:<62} {c.detail}")
    n_fail = sum(not r.passed for r in reports)
    lines.append(f"\n{len(reports)} runs audited, {n_fail} failed")
    return "\n".join(lines)
