"""Stage 3: fine-tuned best responses (attacker LoRA via rejection sampling)."""

from gg.stage3.data import DatasetResult, build_dpo_pairs, build_sft_examples, write_dataset
from gg.stage3.oracle import FinetuneOracle
from gg.stage3.rollouts import RolloutResult, collect_rollouts, source_distribution
from gg.stage3.serving import AdapterLoadError, load_adapter, serve_adapter, unload_adapter
from gg.stage3.train_job import FakeTrainer, SubprocessTrainer, TrainResult

__all__ = [
    "AdapterLoadError",
    "DatasetResult",
    "FakeTrainer",
    "FinetuneOracle",
    "RolloutResult",
    "SubprocessTrainer",
    "TrainResult",
    "build_dpo_pairs",
    "build_sft_examples",
    "collect_rollouts",
    "load_adapter",
    "serve_adapter",
    "source_distribution",
    "unload_adapter",
    "write_dataset",
]
