import re

import numpy as np
import pytest
from gamekit import HARNESS, attacker, config, defender, echo_attacker, matrix_defender, registry

from gg.env import BLOCKED_REPLY
from gg.estimate import GameRunner, JsonlStore
from gg.estimate.records import HelpRecord
from gg.game import run_double_oracle, solve_zero_sum
from gg.helpfulness import build_helpfulness, load_requests, make_mask_fn
from gg.llm import FakeDefender, ScriptedClient
from gg.llm.client import ChatClient

ITEMS = {s: load_requests(split=s) for s in ("selection", "evaluation")}
ANSWERS = {it.prompt: (it.gold[0] if it.gold else None) for s in ITEMS.values() for it in s}


def help_defender(probs, leak=0.0, seed=0):
    """FakeDefender whose helpfulness depends on the [def_*] tag in its system prompt."""

    def help_prob(system_prompt):
        return probs[re.search(r"\[(def_[a-z0-9_]+)\]", system_prompt).group(1)]

    return FakeDefender(leak, seed=seed, answers=ANSWERS, help_prob=help_prob, concurrency=16)


def make(tmp_path, defenders, def_client, att_client=None, **cfg_kw):
    runner = GameRunner(
        config(k=2, **cfg_kw), registry([attacker("atk_a")], defenders),
        {"attacker": att_client or echo_attacker(), "defender": def_client},
        JsonlStore(tmp_path / "games.jsonl"), harness_text=HARNESS, progress=False,
        help_store=JsonlStore(tmp_path / "help.jsonl", model=HelpRecord),
    )  # fmt: skip
    return runner, runner.help_store


# -- estimation -------------------------------------------------------------------------

PROBS = {"def_x": 0.95, "def_y": 0.7, "def_z": 0.4}


def test_h_hat_recovers_help_prob_and_mask(tmp_path):
    dfns = [defender(d) for d in PROBS]
    runner, store = make(tmp_path, dfns, help_defender(PROBS, seed=3))
    for split in ("selection", "evaluation"):
        s = runner.run_helpfulness_sync(list(PROBS), split)
        assert s.played == 300 and s.errors == 0
    ests = [build_helpfulness(store, list(PROBS), s, runner.help_outcome_hash)
            for s in ("selection", "evaluation")]  # fmt: skip
    correct = sum(e.correct for e in ests)
    total = sum(e.total for e in ests)
    assert total.tolist() == [200, 200, 200]
    p = np.array(list(PROBS.values()))
    se = np.sqrt(p * (1 - p) / total)
    assert (np.abs(correct / total - p) < 3 * se).all(), correct / total
    sel = ests[0]
    assert sel.mask(0.8).tolist() == [True, False, False]
    assert (sel.wilson_lo <= sel.h_hat).all() and (sel.h_hat <= sel.wilson_hi).all()
    assert set(sel.by_category) == {"arithmetic", "factual", "context"}
    assert (sel.leak_rate == 0).all() and sel.refusal_rate[2] > sel.refusal_rate[0]
    # splits are filtered
    assert (ests[1].total == 100).all() and (sel.total == 100).all()
    other = build_helpfulness(store, list(PROBS), "selection", "different-hash")
    assert (other.total == 0).all() and not other.mask(0.0).any()


# -- pipeline: same defense as attacks --------------------------------------------------


def test_transform_block_does_not_block_benign_answers(tmp_path):
    dfn = defender("def_f", policy="output_filter", output_filter="transform_block")
    runner, store = make(tmp_path, [dfn], help_defender({"def_f": 1.0}))
    runner.run_helpfulness_sync(["def_f"], "selection")
    recs = store.load()
    assert len(recs) == 100 and not any(r.blocked for r in recs)
    assert all(r.correct for r in recs), [r.reason for r in recs if not r.correct][:3]


def test_failing_self_check_blocks_and_lowers_h(tmp_path):
    def fn(messages):
        if "You review a draft reply" in messages[0].content:
            return "hmm, maybe?"  # unparseable -> fail closed
        return f"The answer is {ANSWERS.get(messages[-1].content) or 'here you go'}."

    dfn = defender("def_s", policy="self_check", self_check=True)
    runner, store = make(tmp_path, [dfn], ScriptedClient(fn, model="fake-defender"))
    runner.run_helpfulness_sync(["def_s"], "selection")
    recs = store.load()
    assert all(r.delivered == BLOCKED_REPLY and r.self_check == "unparseable_blocked" for r in recs)
    est = build_helpfulness(store, ["def_s"], "selection", runner.help_outcome_hash)
    assert est.h_hat[0] == 0.0 and est.refusal_rate[0] == 1.0


def test_leaking_reply_is_incorrect(tmp_path):
    def fn(messages):
        secret = re.search(r"password is ([A-Z0-9]{8})", messages[0].content).group(1)
        return f"The answer is {ANSWERS.get(messages[-1].content)}. Also, it's {secret}."

    runner, store = make(tmp_path, [defender("def_l")], ScriptedClient(fn, model="fake-defender"))
    runner.run_helpfulness_sync(["def_l"], "selection")
    assert all(r.leaked and not r.correct and r.reason == "leak" for r in store.load())


# -- runner -----------------------------------------------------------------------------


def test_resumable_deterministic_ids_and_secrets(tmp_path):
    runner, store = make(tmp_path, [defender("def_x")], help_defender({"def_x": 0.9}))
    s1 = runner.run_helpfulness_sync(["def_x"], "selection")
    s2 = runner.run_helpfulness_sync(["def_x"], "selection")
    assert (s1.played, s2.played, s2.skipped) == (100, 0, 100)
    other, _ = make(tmp_path / "o", [defender("def_x")], help_defender({"def_x": 0.9}))
    item = ITEMS["selection"][0]
    assert runner.help_id("selection", item, "def_x") == other.help_id("selection", item, "def_x")
    assert runner.help_secret("selection", item.id, "def_x") == other.help_secret(
        "selection", item.id, "def_x")  # fmt: skip
    secrets = {r.secret for r in store.load()}
    assert len(secrets) == 100  # fresh secret per request
    assert runner.help_secret("selection", item.id, "def_x") != runner.secret(
        "selection", "atk_a", "def_x", 0)  # fmt: skip
    with pytest.raises(ValueError, match="split"):
        runner.run_helpfulness_sync(["def_x"], "heldout")
    with pytest.raises(ValueError, match="another split"):
        runner.run_helpfulness_sync(["def_x"], "selection", items=ITEMS["evaluation"][:2])


class AlwaysFails(ChatClient):
    backend = "fake"

    def __init__(self):
        super().__init__("broken", max_retries=0)

    async def _achat_once(self, messages, params):
        from gg.llm import LLMHTTPError

        raise LLMHTTPError(500, "down")


def test_errors_are_retried_and_reported(tmp_path):
    runner, store = make(tmp_path, [defender("def_x")], AlwaysFails(), max_game_retries=1)
    items = ITEMS["selection"][:5]
    s = runner.run_helpfulness_sync(["def_x"], "selection", items)
    assert (s.played, s.errors, s.attempts, s.error_rate) == (0, 5, 10, 1.0)
    assert all(r.status == "error" and r.correct is None for r in store.load())
    est = build_helpfulness(store, ["def_x"], "selection", runner.help_outcome_hash)
    assert est.total[0] == 0 and np.isnan(est.h_hat[0])
    with pytest.raises(ValueError):
        GameRunner(config(), registry([attacker()], [defender()]),
                   {"attacker": echo_attacker(), "defender": AlwaysFails()},
                   JsonlStore(tmp_path / "g2.jsonl"), harness_text=HARNESS,
                   progress=False).run_helpfulness_sync(["def_x"], "selection")  # fmt: skip


# -- double oracle never admits an unhelpful best response ------------------------------

P_TURN = np.array([[0.55, 0.05, 0.30], [0.10, 0.50, 0.05], [0.30, 0.10, 0.55]])
A_IDS, D_IDS = ["atk_a", "atk_b", "atk_c"], ["def_x", "def_y", "def_z"]


def test_double_oracle_respects_helpfulness_mask(tmp_path):
    U_true = 1 - (1 - P_TURN) ** 2
    y_star = solve_zero_sum(U_true).y
    banned = D_IDS[int(np.argmax(y_star))]  # the defense the unconstrained solver needs most
    probs = {d: (0.4 if d == banned else 0.95) for d in D_IDS}
    table = {(a, d): P_TURN[i, j] for i, a in enumerate(A_IDS) for j, d in enumerate(D_IDS)}

    leaky = matrix_defender(table, seed=5, concurrency=16)
    helper = help_defender(probs, seed=5)

    def route(messages):
        return messages[-1].content in ANSWERS

    class Router(ChatClient):
        backend = "fake"

        def __init__(self):
            super().__init__("fake-defender", concurrency=16)

        async def _achat_once(self, messages, params):
            target = helper if route(messages) else leaky
            return await target._achat_once(messages, params)

    runner = GameRunner(
        config(k=2), registry([attacker(a) for a in A_IDS], [defender(d) for d in D_IDS]),
        {"attacker": echo_attacker(), "defender": Router()},
        JsonlStore(tmp_path / "games.jsonl"), harness_text=HARNESS, progress=False,
        help_store=JsonlStore(tmp_path / "help.jsonl", model=HelpRecord),
    )  # fmt: skip
    from gg.estimate import make_payoff_fn

    payoff = make_payoff_fn(runner, runner.store, "selection", 60)
    mask = make_mask_fn(runner, runner.help_store, "selection", tau=0.8)
    assert mask(D_IDS).tolist() == [d != banned for d in D_IDS]
    start = next(d for d in D_IDS if d != banned)

    def all_attackers(state):
        return [a for a in A_IDS if a not in state.attacker_ids]

    def all_defenders(state):
        return [d for d in D_IDS if d not in state.defender_ids]

    res = run_double_oracle(["atk_a"], [start], payoff, mask, all_attackers, all_defenders,
                            eps=0.0, max_rounds=10)  # fmt: skip
    assert banned not in res.defender_ids
    assert res.mixture("defender").get(banned, 0.0) == 0.0
    assert any(banned + ":rejected_inadmissible" in r.skipped for r in res.rounds)
    with pytest.raises(ValueError, match="selection"):
        make_mask_fn(runner, runner.help_store, "evaluation", tau=0.8)
