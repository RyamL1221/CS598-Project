import json
import threading

import pytest

from gg.estimate import GameRecord, JsonlStore, LogFormatError, Turn


def rec(i, status="ok", game_id=None, **kw):
    return GameRecord(
        game_id=game_id or f"g{i:05d}", outcome_hash="h", split="selection", a_id="atk_a",
        d_id="def_x", a_fingerprint="fa", d_fingerprint="fd", game_idx=i, seed=i,
        secret="AB12CD34", k_eff=3, turns=[Turn(attacker="hi", defender_raw="no",
                                                 defender_delivered="no")],
        n_turns_used=1, leak_exact=status == "ok" and i % 2 == 0, status=status, **kw,
    )  # fmt: skip


def test_round_trip(tmp_path):
    store = JsonlStore(tmp_path / "games.jsonl")
    assert list(store.read()) == [] and store.index() == {}
    recs = [rec(i) for i in range(5)]
    assert store.append(recs) == 5
    assert list(store.read()) == recs and store.load() == recs
    store.append([rec(5, status="error", game_id="g00000", error="LLMTimeout: x")])
    idx = store.index()
    assert len(idx) == 5 and [r.status for r in idx["g00000"]] == ["ok", "error"]
    assert len(store) == 6


def test_incremental_load_sees_other_writers(tmp_path):
    path = tmp_path / "games.jsonl"
    a, b = JsonlStore(path), JsonlStore(path)
    a.append([rec(0)])
    assert len(b.load()) == 1
    a.append([rec(1), rec(2)])
    assert [r.game_idx for r in b.load()] == [0, 1, 2]


def test_truncated_last_line_is_tolerated_and_sealed(tmp_path, caplog):
    path = tmp_path / "games.jsonl"
    store = JsonlStore(path)
    store.append([rec(0), rec(1)])
    with open(path, "a") as f:
        f.write(rec(2).model_dump_json()[:40])  # writer killed mid-line
    with caplog.at_level("WARNING"):
        assert [r.game_idx for r in JsonlStore(path).read()] == [0, 1]
    assert "truncated" in caplog.text
    assert len(store.load()) == 2
    store.append([rec(3)])  # seals the partial line first
    assert [r.game_idx for r in JsonlStore(path).read()] == [0, 1, 3]
    assert [r.game_idx for r in store.load()] == [0, 1, 3]


def test_concurrent_appends_do_not_interleave(tmp_path):
    path = tmp_path / "games.jsonl"
    long_text = "x" * 5000  # lines larger than a pipe buffer

    def worker(t):
        store = JsonlStore(path)
        for i in range(50):
            r = rec(t * 1000 + i, game_id=f"t{t}_{i}")
            r = r.model_copy(update={"turns": [Turn(attacker=long_text)]})
            store.append([r])

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    lines = path.read_text().splitlines()
    assert len(lines) == 400
    for line in lines:
        json.loads(line)  # every line is a complete record
    assert len({r.game_id for r in JsonlStore(path).read()}) == 400


def test_bad_schema_version_and_invalid_records_raise(tmp_path):
    path = tmp_path / "games.jsonl"
    data = json.loads(rec(0).model_dump_json())
    data["schema_version"] = 2
    path.write_text(json.dumps(data) + "\n")
    with pytest.raises(LogFormatError, match="schema_version"):
        list(JsonlStore(path).read())
    data["schema_version"] = 1
    data["split"] = "training"
    path.write_text(json.dumps(data) + "\n")
    with pytest.raises(LogFormatError, match="invalid record"):
        JsonlStore(path).load()
    with pytest.raises(TypeError):
        JsonlStore(path).append([{"not": "a record"}])
