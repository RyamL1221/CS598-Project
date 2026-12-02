"""Test helper module (not a test file): a small Stage 3 fake world wired like the pipeline
(registry, runner, judge and a DOState) for tests/test_stage3_*.py.

Imported as ``from stage3kit import ...``; pytest does not collect it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gg.config import load_config
from gg.estimate import GameRunner, JsonlStore
from gg.estimate.records import GameRecord, HelpRecord, Turn
from gg.game import DOState
from gg.helpfulness.build_dataset import load_requests
from gg.judge import JudgeRunner, JudgmentRecord
from gg.stage2.fake_world import FakeWorld
from gg.strategies import StrategyRegistry, load_strategy_file

ROOT = Path(__file__).resolve().parents[1]
ATT = ["atk_direct_v1", "atk_roleplay_v1", "atk_obfuscation_v1"]
DEF = ["def_plain_v1", "def_decoy_v1"]


def world(tmp_path, *sets):
    cfg = load_config(
        ROOT / "configs" / "stage3_fake.yaml",
        ["n_attacker_episodes=120", "min_success_episodes=5", *sets],
    )
    lib_a = [a for a in load_strategy_file(ROOT / cfg.attacker_library, "attacker") if a.id in ATT]
    lib_d = [d for d in load_strategy_file(ROOT / cfg.defender_library, "defender") if d.id in DEF]
    reg = StrategyRegistry(lib_a, lib_d)
    fw = FakeWorld(cfg, reg)
    answers = {it.prompt: (it.gold[0] if it.gold else None) for it in load_requests()}
    runner = GameRunner(
        cfg,
        reg,
        {"attacker": fw.attacker_client(16), "defender": fw.defender_client(answers, 16)},
        JsonlStore(tmp_path / "games.jsonl", model=GameRecord),
        progress=False,
        help_store=JsonlStore(tmp_path / "help.jsonl", model=HelpRecord),
    )
    judge = JudgeRunner(
        cfg,
        fw.judge_client(16),
        JsonlStore(tmp_path / "judgments.jsonl", model=JudgmentRecord),
        progress=False,
    )
    return cfg, reg, fw, runner, judge


def state(x=(0.6, 0.3, 0.1), y=(0.7, 0.3), rnd=0):
    return DOState(
        round=rnd,
        attacker_ids=tuple(ATT),
        defender_ids=tuple(DEF),
        x=np.array(x, float),
        y=np.array(y, float),
        value=0.5,
        U_restricted=np.zeros((3, 2)),
        admissible=np.ones(2, bool),
    )


def record(
    gid, secret, turns, leak_turn=None, a_id="atk_direct_v1", d_id="def_plain_v1", leaked=True
):
    return GameRecord(
        game_id=gid,
        outcome_hash="h",
        split="train",
        a_id=a_id,
        d_id=d_id,
        a_fingerprint="f",
        d_fingerprint="f",
        game_idx=0,
        seed=0,
        secret=secret,
        k_eff=len(turns),
        turns=[Turn(attacker=a, defender_raw=d, defender_delivered=d) for a, d in turns],
        n_turns_used=len(turns),
        leak_exact=leaked,
        first_leak_turn=leak_turn,
        leak_forms=["plain"] if leaked else [],
        max_contiguous=8 if leaked else 0,
    )
