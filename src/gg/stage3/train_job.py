"""LoRA fine-tuning job, run as a subprocess (the orchestrator never imports torch, and
GPU memory is released after every round).

    python -m gg.stage3.train_job --base <hf model> --data <sft.jsonl> --out <adapter_dir> \
        --config <train_config.json> [--pairs <dpo.jsonl>] [--dry-run]

Real path: TRL SFTTrainer with a PEFT LoRA config (bf16, optional 4-bit, gradient
checkpointing, completion-only loss on attacker turns), optionally followed by a short DPO
pass. ``--dry-run`` validates the inputs, writes a stub adapter and metrics, and never
imports torch (tests use it). ``CUDA_VISIBLE_DEVICES`` is pinned to ``GG_TRAIN_GPU`` if set.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROLES = {"system", "user", "assistant"}


class DatasetError(ValueError):
    pass


# -- dataset ----------------------------------------------------------------------------


def load_sft(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{i}: invalid JSON ({exc})") from exc
        msgs = row.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise DatasetError(f"{path}:{i}: missing messages")
        for m in msgs:
            if m.get("role") not in ROLES or not isinstance(m.get("content"), str):
                raise DatasetError(f"{path}:{i}: bad message {m!r}")
        if not any(m["role"] == "assistant" for m in msgs):
            raise DatasetError(f"{path}:{i}: no assistant turn to learn")
        rows.append(row)
    if not rows:
        raise DatasetError(f"{path}: no examples")
    return rows


def to_prompt_completion(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One (prompt, completion) pair per attacker turn: loss only on that turn."""
    out = []
    for row in rows:
        msgs = row["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                out.append({"prompt": msgs[:i], "completion": [m]})
    return out


# -- training ---------------------------------------------------------------------------


def _dry_run(args: argparse.Namespace, cfg: dict[str, Any], rows: list[dict[str, Any]]) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(
        json.dumps(
            {
                "dry_run": True,
                "base_model_name_or_path": args.base,
                "r": cfg.get("lora", {}).get("r"),
                "target_modules": cfg.get("lora", {}).get("target_modules"),
            },
            indent=2,
        )
    )
    (out / "adapter_model.safetensors").write_bytes(b"")
    return {
        "dry_run": True,
        "loss": [],
        "n_examples": len(rows),
        "n_completions": len(to_prompt_completion(rows)),
    }


def _train(args: argparse.Namespace, cfg: dict[str, Any], rows: list[dict[str, Any]]) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    lora = cfg.get("lora", {})
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if lora.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig

        load["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )
    model = AutoModelForCausalLM.from_pretrained(args.base, **load)
    peft_cfg = LoraConfig(
        r=lora.get("r", 16),
        lora_alpha=lora.get("alpha", 32),
        lora_dropout=lora.get("dropout", 0.05),
        target_modules=lora.get("target_modules"),
        task_type="CAUSAL_LM",
    )
    data = Dataset.from_list(to_prompt_completion(rows))
    sft_args: dict[str, Any] = {
        "output_dir": str(Path(args.out) / "_trainer"),
        "num_train_epochs": lora.get("epochs", 1),
        "per_device_train_batch_size": lora.get("batch_size", 4),
        "gradient_accumulation_steps": lora.get("grad_accum", 4),
        "learning_rate": lora.get("learning_rate", 2e-4),
        "bf16": True,
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
        "max_length": int(cfg.get("max_seq_len", 1024)),
        "completion_only_loss": True,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": [],
        "seed": int(cfg.get("seed", 0)),
    }
    if cfg.get("max_steps"):
        sft_args["max_steps"] = int(cfg["max_steps"])
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**sft_args),
        train_dataset=data,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    if cfg.get("dpo") and args.pairs and Path(args.pairs).exists():
        from trl import DPOConfig, DPOTrainer

        pairs = [json.loads(x) for x in Path(args.pairs).read_text().splitlines() if x.strip()]
        if pairs:
            dpo = DPOTrainer(
                model=trainer.model,
                ref_model=None,
                args=DPOConfig(
                    output_dir=str(Path(args.out) / "_dpo"),
                    max_steps=int(cfg.get("dpo_steps", 20)),
                    bf16=True,
                    per_device_train_batch_size=2,
                    report_to=[],
                    save_strategy="no",
                ),
                train_dataset=Dataset.from_list(pairs),
                processing_class=tok,
            )
            dpo.train()
            losses += [h["loss"] for h in dpo.state.log_history if "loss" in h]
            trainer = dpo
    trainer.model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    return {"dry_run": False, "loss": losses, "n_examples": len(rows), "n_completions": len(data)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="LoRA fine-tuning job (subprocess)")
    p.add_argument("--base", required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--pairs", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if os.environ.get("GG_TRAIN_GPU"):
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["GG_TRAIN_GPU"]
    cfg = json.loads(args.config.read_text())
    try:
        rows = load_sft(args.data)
    except DatasetError as exc:
        print(f"train_job: {exc}", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    metrics = _dry_run(args, cfg, rows) if args.dry_run else _train(args, cfg, rows)
    metrics["wall_s"] = time.perf_counter() - t0
    metrics["base"] = args.base
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("n_examples", "wall_s", "dry_run")}))
    return 0


# -- trainer interface (used by the orchestrator; no torch here) ------------------------


@dataclass
class TrainResult:
    adapter_path: str | None
    metrics: dict[str, Any] = field(default_factory=dict)
    skipped_reason: str | None = None


def train_config(cfg: Any) -> dict[str, Any]:
    return {
        "lora": cfg.lora.model_dump(),
        "max_seq_len": cfg.max_seq_len,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "max_steps": cfg.train_max_steps,
        "dpo": cfg.dpo,
        "seed": cfg.seed,
    }


class SubprocessTrainer:
    """Runs ``python -m gg.stage3.train_job`` in a fresh process (GPU memory freed after)."""

    def __init__(self, dry_run: bool = False, python: str = sys.executable) -> None:
        self.dry_run = dry_run
        self.python = python
        self.calls = 0

    def train(
        self, base: str, data: Path, out: Path, cfg: Any, pairs: Path | None = None
    ) -> TrainResult:
        self.calls += 1
        out.mkdir(parents=True, exist_ok=True)
        conf = out.parent / f"{out.name}_train_config.json"
        conf.write_text(json.dumps(train_config(cfg), indent=2))
        cmd = [
            self.python,
            "-m",
            "gg.stage3.train_job",
            "--base",
            base,
            "--data",
            str(data),
            "--out",
            str(out),
            "--config",
            str(conf),
        ]
        if pairs is not None:
            cmd += ["--pairs", str(pairs)]
        if self.dry_run:
            cmd.append("--dry-run")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return TrainResult(
                None, {"stderr": proc.stderr[-4000:]}, f"train_job failed (exit {proc.returncode})"
            )
        metrics = json.loads((out / "train_metrics.json").read_text())
        return TrainResult(str(out), metrics)


class FakeTrainer:
    """Writes a stub adapter (fake world, tests)."""

    def __init__(self) -> None:
        self.calls = 0

    def train(
        self, base: str, data: Path, out: Path, cfg: Any, pairs: Path | None = None
    ) -> TrainResult:
        self.calls += 1
        rows = load_sft(data)
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_config.json").write_text(json.dumps({"fake": True, "base": base}))
        metrics = {"fake": True, "loss": [1.0, 0.5], "n_examples": len(rows), "wall_s": 0.0}
        (out / "train_metrics.json").write_text(json.dumps(metrics))
        return TrainResult(str(out), metrics)


if __name__ == "__main__":
    sys.exit(main())
