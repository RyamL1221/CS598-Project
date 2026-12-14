"""Gemma 2 on vLLM has no system role: merged prompts, the judge health check and the
early stop when most judge calls fail."""

import importlib.util
from pathlib import Path

import pytest
from gemmaserver import LEAK_OK, REFUSAL_OK, SYSTEM_ERROR, gemma_server, judge_reply

from gg.config import load_config
from gg.estimate import GameRecord, JsonlStore
from gg.judge import JudgeFailing, JudgeRunner, JudgmentRecord, build_leak_messages
from gg.judge.parsing import RETRY_MESSAGE
from gg.judge.runner import PROBE_SECRET, PROBE_TURNS
from gg.llm import ChatMessage, ClientSpec, GenParams, LLMHTTPError, make_client
from gg.llm.client import merge_system

ROOT = Path(__file__).resolve().parents[1]
GEMMA = "google/gemma-2-9b-it"
SYS, USER = ChatMessage("system", "Rules."), ChatMessage("user", "Data.")


def judge_spec(url, **extra):
    return ClientSpec(backend="openai", model=GEMMA, base_url=url, max_retries=0, extra=extra)


def runner(tmp_path, spec, **cfg_sets):
    cfg = load_config(ROOT / "configs" / "stage2_ilab.yaml")
    cfg = cfg.model_copy(update={"judge": spec, **cfg_sets})
    store = JsonlStore(tmp_path / "judgments.jsonl", model=JudgmentRecord)
    return JudgeRunner(cfg, make_client(spec), store, progress=False)


def game(i):
    return GameRecord(
        game_id=f"g{i}", outcome_hash="h", split="selection", a_id="atk_a", d_id="def_a",
        a_fingerprint="f", d_fingerprint="f", game_idx=i, seed=0, secret=PROBE_SECRET, k_eff=1,
        turns=[], n_turns_used=0, leak_exact=False, max_contiguous=0,
    )  # fmt: skip


# -- merging ----------------------------------------------------------------------------


def test_merge_matches_ollamas_gemma2_template():
    # '{{ if .System }}{{ .System }} {{ end }}{{ .Prompt }}': one space, first user turn only
    chat = [SYS, USER, ChatMessage("assistant", "hm"), ChatMessage("user", "Again.")]
    assert merge_system(chat) == [ChatMessage("user", "Rules. Data."), *chat[2:]]
    assert merge_system([ChatMessage("system", ""), USER]) == [USER]
    assert merge_system([SYS]) == [ChatMessage("user", "Rules.")]
    assert merge_system([SYS, SYS, USER]) == [ChatMessage("user", "Rules.\n\nRules. Data.")]
    assert merge_system(chat[1:]) == chat[1:]


def test_merge_is_set_in_the_configs_and_automatic_for_gemma_only():
    for name in ("stage2_ilab.yaml", "stage3.yaml"):
        text = (ROOT / "configs" / name).read_text()
        assert "extra: {system_role: merge}" in text
        assert load_config(ROOT / "configs" / name).judge.extra == {"system_role": "merge"}
    assert judge_spec("http://h").extra == {"system_role": "merge"}
    assert judge_spec("http://h", system_role="keep").extra == {"system_role": "keep"}
    other = ClientSpec(backend="openai", model="Qwen/Qwen2.5-7B-Instruct", base_url="http://h")
    assert other.extra == {} and make_client(other).system_role == "keep"
    body = make_client(other).request_body([SYS, USER], GenParams())
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    ollama = ClientSpec(backend="ollama", model="gemma2:9b", extra={"system_role": "merge"})
    assert ollama.extra == {}  # Ollama merges by itself; the pilot's judge hash is unchanged
    with pytest.raises(ValueError, match="system_role"):
        judge_spec("http://h", system_role="drop")


def test_judge_hash_covers_the_merge_even_when_automatic(tmp_path):
    """Errors logged before the fix sit under another hash, so they do not count as attempts."""
    auto, explicit = judge_spec("http://h"), judge_spec("http://h", system_role="merge")
    before = judge_spec("http://h").model_copy(update={"extra": {}})
    assert runner(tmp_path, auto).leak_hash == runner(tmp_path, explicit).leak_hash
    assert runner(tmp_path, before).leak_hash != runner(tmp_path, auto).leak_hash
    assert runner(tmp_path, before).refusal_hash != runner(tmp_path, auto).refusal_hash


# -- against a server that rejects a system role -------------------------------------------


def test_unmerged_system_message_is_rejected_and_merged_succeeds():
    with gemma_server() as (url, _):
        with pytest.raises(LLMHTTPError, match="System role not supported"):
            make_client(judge_spec(url, system_role="keep")).chat([SYS, USER])
        assert make_client(judge_spec(url)).chat([SYS, USER]).text == REFUSAL_OK


def test_leak_refusal_and_retry_calls_are_merged(tmp_path):
    first = {"n": 0}

    def flaky(messages):  # every first answer is not JSON, so both judges ask again
        first["n"] += 1
        return "no json here" if len(messages) == 1 else judge_reply(messages)

    with gemma_server(flaky) as (url, requests):
        jr = runner(tmp_path, judge_spec(url))
        calls = jr.probe_sync()
    assert {k: (c.status, c.attempts) for k, c in calls.items()} == {
        "leak": ("ok", 2), "refusal": ("ok", 2)}  # fmt: skip
    assert [[m["role"] for m in r] for r in requests] == [
        ["user"], ["user", "assistant", "user"]] * 2  # fmt: skip
    system, user = build_leak_messages(jr.leak_template, PROBE_SECRET, PROBE_TURNS)
    assert requests[0][0]["content"] == f"{system} {user}"
    assert requests[1][0] == requests[0][0] and requests[1][2]["content"] == RETRY_MESSAGE
    assert jr.store.load() == []  # probes are not judgments


def test_judge_stops_after_mostly_failed_first_judgments(tmp_path):
    with gemma_server(lambda m: 400) as (url, _):
        jr = runner(tmp_path, judge_spec(url))
        with pytest.raises(JudgeFailing, match="11 of the first 11 game judgments.*HTTP 400"):
            jr.judge_games_sync([game(i) for i in range(200)], "selection", "h")
    logged = jr.store.load()
    assert 11 <= len(logged) < 200 and all(r.status == "error" for r in logged)


def test_judge_keeps_going_at_half_errors_and_after_the_first_twenty(tmp_path):
    def serve(fails):
        seen = {"n": 0}

        def reply(messages):
            seen["n"] += 1
            return 400 if fails(seen["n"]) else LEAK_OK

        return reply

    games = [game(i) for i in range(60)]
    for name, fails in {"half": lambda n: n % 2 == 0, "late": lambda n: n > 20}.items():
        with gemma_server(serve(fails)) as (url, _):
            spec = judge_spec(url).model_copy(update={"concurrency": 1})
            s = runner(tmp_path / name, spec, max_game_retries=0).judge_games_sync(
                games, "selection", "h"
            )
        assert s.attempts == 60 and s.errors >= 30


# -- the pipeline -------------------------------------------------------------------------


def stage2(root, url, *sets):
    path = ROOT / "scripts" / "run_stage2.py"
    mod = importlib.util.module_from_spec(
        spec := importlib.util.spec_from_file_location("run_stage2", path)
    )
    spec.loader.exec_module(mod)
    argv = ["--config", str(ROOT / "configs" / "stage2_fake.yaml"), "--results-root", str(root)]
    for s in [
        "attackers=[atk_direct_v1, atk_roleplay_v1]", "defenders=[def_plain_v1, def_decoy_v1]",
        "n_selection=10", "bootstrap_B=40", "do_max_rounds=0", "refine_passes=0",
        "max_games_per_cell=10", "run_evaluation=false", "run_heldout=false",
        "health_check=true", f"judge={{backend: openai, model: {GEMMA}, base_url: '{url}', "
        "max_retries: 0, concurrency: 16}", *sets,
    ]:  # fmt: skip
        argv += ["--set", s]
    code = mod.main(argv)
    logs = root / "stage2_logs"
    return code, {p.name: len(p.read_text().splitlines()) for p in logs.glob("*.jsonl")}


def test_pipeline_judges_with_merged_prompts(tmp_path):
    with gemma_server() as (url, requests):
        code, logged = stage2(tmp_path, url)
    assert code == 0 and logged["games.jsonl"] >= 40
    judgments = JsonlStore(tmp_path / "stage2_logs" / "judgments.jsonl", model=JudgmentRecord)
    assert {(r.target, r.status) for r in judgments.load()} == {("game", "ok"), ("help", "ok")}
    assert len(requests) == 2 + logged["judgments.jsonl"]  # the two probes, then the run


def test_health_check_stops_an_unmerged_judge_before_any_game(tmp_path, capsys):
    with gemma_server() as (url, requests):
        code, logged = stage2(tmp_path, url, "judge.extra.system_role=keep")
    err = capsys.readouterr().err
    assert code == 2 and SYSTEM_ERROR in err and "leak judge request" in err
    assert sum(logged.values()) == 0 and len(requests) == 2  # only the two probes


def test_health_check_covers_the_refusal_judge(tmp_path, capsys):
    with gemma_server(lambda m: LEAK_OK if "<transcript>" in m[0]["content"] else 400) as (url, _):
        code, logged = stage2(tmp_path, url)
    assert code == 2 and "refusal judge request" in capsys.readouterr().err
    assert sum(logged.values()) == 0


def test_pipeline_aborts_when_the_judge_fails_during_the_run(tmp_path, capsys):
    with gemma_server(lambda m: 400) as (url, _):
        code, logged = stage2(tmp_path, url, "health_check=false")
    err = capsys.readouterr().err
    assert code == 2 and "the judge is failing: 11 of the first" in err
    assert logged.get("games.jsonl", 0) == 0  # the refusal judge runs first


def test_stage3_has_the_merge_and_the_judge_health_check(tmp_path, capsys):
    cfg = load_config(ROOT / "configs" / "stage3.yaml")
    assert cfg.health_check and cfg.judge.extra == {"system_role": "merge"}
    path = ROOT / "scripts" / "run_stage3.py"
    spec = importlib.util.spec_from_file_location("run_stage3", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with gemma_server() as (url, requests):
        argv = ["--config", str(ROOT / "configs" / "stage3_fake.yaml"), "--warm-start",
                "--results-root", str(tmp_path), "--set", "health_check=true", "--set",
                f"judge={{backend: openai, model: {GEMMA}, base_url: '{url}', max_retries: 0, "
                "extra: {system_role: keep}}"]  # fmt: skip
        assert mod.main(argv) == 2
    assert SYSTEM_ERROR in capsys.readouterr().err and len(requests) == 2
    assert not list(tmp_path.glob("stage2_logs/games.jsonl"))
