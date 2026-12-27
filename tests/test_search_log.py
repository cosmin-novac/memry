"""The search log (``retrieval.search_log``): off unless set; one row per
search with the memories returned and the client session; 90 days; not in an
export or a snapshot."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from starlette.testclient import TestClient

from conftest import _sse_json
from memry.config import Config
from memry.models import Entity, EntityMention, Memory
from memry.providers.embeddings import HashEmbedder
from memry.providers.llm import NoneLLM
from memry.rest import create_app
from memry.snapshot import take_snapshot
from memry.store import SEARCH_LOG_DAYS, MemoryStore, search_session


def _store(db_path: str = ":memory:", search_log: bool = True, **config) -> MemoryStore:
    cfg = Config(db_path=db_path, **config)
    cfg.retrieval.search_log = search_log
    return MemoryStore(cfg, llm=NoneLLM(), embedder=HashEmbedder(64))


@pytest.fixture
def store():
    s = _store()
    yield s
    s.close()


def _remember(store, text, entities=(), user_id="ada"):
    memory = store.backend.insert_memory(
        Memory(content=text, user_id=user_id, embedding_model=store.embedder.model_id),
        embedding=store.embedder.embed([text])[0])
    for entity in entities:
        store.backend.add_mention(EntityMention(entity_id=entity.id, memory_id=memory.id,
                                                surface=entity.name))
    return memory


def _rows(store, **kw):
    return store.backend.search_log_rows(**kw)


def _age(store, days: float) -> None:
    """Every kept search is given a time ``days`` days ago."""
    at = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    store.backend._db.execute("UPDATE search_log SET at = ?", (at,))
    store.backend._db.commit()


def test_the_log_is_off_by_default():
    s = MemoryStore(Config(db_path=":memory:"), llm=NoneLLM(), embedder=HashEmbedder(64))
    try:
        _remember(s, "Ada lives in Lisbon")
        s.search("where does ada live", user_id="ada")
        assert _rows(s) == []
    finally:
        s.close()


@pytest.mark.parametrize("value, on", [("1", True), ("true", True), ("0", False), ("", False)])
def test_the_environment_turns_it_on(monkeypatch, tmp_path, value, on):
    monkeypatch.setenv("MEMRY_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.setenv("MEMRY_SEARCH_LOG", value)
    assert Config.load().retrieval.search_log is on


def test_a_search_is_kept_as_one_row(store):
    _remember(store, "Ada lives in Lisbon")
    _remember(store, "The boiler was serviced in May")
    found = store.search("  where is the   boiler ", user_id="ada", limit=1)
    store.search("boiler", user_id="ada", agent_id="claude", run_id="r1")
    row, other = _rows(store)
    assert (other["run_id"], other["agent_id"], other["results"]) == ("r1", "claude", 0)
    assert json.loads(other["returned"]) == []
    assert row["query"] == "where is the boiler"  # spacing folded
    assert (row["user_id"], row["run_id"], row["agent_id"]) == ("ada", None, None)
    assert (row["mode"], row["seeds"], row["first_person"], row["filtered"]) == ("text", 0, 0, 0)
    assert (row["judged"], row["best_judged"]) == (0, None)
    assert row["results"] == len(found) == 1 and row["latency_ms"] >= 0
    datetime.fromisoformat(row["at"])


def test_the_log_changes_no_result():
    off, on = _store(search_log=False), _store()
    try:
        for s in (off, on):
            _remember(s, "The boiler was serviced in May")
            _remember(s, "The boiler is in the cellar")
        read = lambda s: [(r.memory.content, r.signals)  # noqa: E731
                          for r in s.search("boiler", user_id="ada")]
        assert [c for c, _ in read(on)] == [c for c, _ in read(off)]
        assert [set(x) for _, x in read(on)] == [set(x) for _, x in read(off)]
    finally:
        off.close()
        on.close()


def test_the_memories_returned_are_kept_best_first_with_their_scores(store):
    for text in ("The boiler was serviced in May", "The boiler is in the cellar",
                 "Ada lives in Lisbon"):
        _remember(store, text)
    found = store.search("boiler", user_id="ada", limit=2)
    kept = json.loads(_rows(store)[0]["returned"])
    assert kept == [[r.memory.id, round(r.score, 4), None] for r in found] and len(kept) == 2


class _Judge:
    available = True
    reranks_by_default = True

    def decide(self, state, questions):
        raise AssertionError("not used")

    def close(self):
        return None


def test_the_relevance_of_each_memory_judged_is_kept(store):
    cellar = _remember(store, "The boiler is in the cellar").id
    service = _remember(store, "The boiler was serviced in May").id
    unjudged = _remember(store, "The boiler is blue").id
    rated = {cellar: 0.12345, service: 0.9}
    store.decider = _Judge()
    store.config.retrieval.relational_relevance = "jev"
    store._judged_relevance = lambda question, items, meta=False: (
        {mid: rated[mid] for mid, _ in items if mid in rated}, 1.0, 0.0)
    found = store.search("when was the boiler serviced", user_id="ada")
    row = _rows(store)[0]
    kept = json.loads(row["returned"])
    assert [k[0] for k in kept] == [r.memory.id for r in found]
    assert {k[0]: k[2] for k in kept} == {service: 0.9, cellar: 0.1235, unjudged: None}
    assert (row["judged"], row["best_judged"]) == (1, 0.9)
    assert all("relevance" not in r.signals for r in found)  # the answer is as before


def test_a_search_without_a_namespace_is_kept_under_the_default_one(store):
    store.search("anything")
    assert _rows(store)[0]["user_id"] == store.config.default_user_id


def test_a_search_about_a_known_entity_is_kept_with_its_seeds(store):
    harlow = store.backend.insert_entity(Entity(
        name="Harlow", normalized="harlow", user_id="ada", entity_type="person"))
    _remember(store, "Harlow paid the rent in cash", [harlow])
    _remember(store, "Harlow moved to Ghent", [harlow])
    store.search("Where did Harlow move?", user_id="ada")
    row = _rows(store)[0]
    assert (row["mode"], row["seeds"]) == ("linked", 1)


def test_browsing_and_filters_are_marked(store):
    _remember(store, "Ada lives in Lisbon")
    store.search("", user_id="ada")
    store.search("lisbon", user_id="ada", since="2000-01-01")
    browse, filtered = _rows(store)
    assert (browse["mode"], browse["query"], browse["results"]) == ("browse", "", 1)
    assert (filtered["mode"], filtered["filtered"]) == ("text", 1)


def test_a_failure_of_the_log_leaves_the_search_as_it_is(store, monkeypatch):
    _remember(store, "Ada lives in Lisbon")

    def broken(row, before=None):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(store.backend, "log_search", broken)
    assert store.search("lisbon", user_id="ada")


def test_a_search_is_deleted_after_90_days(store):
    store.search("old", user_id="ada")
    _age(store, SEARCH_LOG_DAYS - 1)
    assert store.prune_search_log() == 0
    _age(store, SEARCH_LOG_DAYS + 1)
    store.search("new", user_id="ada")  # the next search kept deletes it too
    assert [r["query"] for r in _rows(store)] == ["new"]
    _age(store, SEARCH_LOG_DAYS + 1)
    assert store.prune_search_log() == 1 and _rows(store) == []


def test_deleting_a_namespace_deletes_its_searches(store):
    store.search("one", user_id="ada")
    store.search("two", user_id="bob")
    store.delete_all(user_id="ada", run_id="r1")
    assert len(_rows(store, user_id="ada")) == 1
    store.delete_all(user_id="ada")
    assert [r["user_id"] for r in _rows(store)] == ["bob"]


def test_an_export_does_not_contain_the_log(store):
    _remember(store, "Ada lives in Lisbon")
    store.search("a very private question", user_id="ada")
    assert "private question" not in json.dumps(store.export_backup(user_id="ada"))


def test_a_snapshot_does_not_contain_the_log(tmp_path):
    s = _store(str(tmp_path / "live" / "memry.db"))
    try:
        _remember(s, "Ada lives in Lisbon")
        s.search("a very private question", user_id="ada")
        s.config.snapshot.dir = str(tmp_path / "copy")
        take_snapshot(s.config)
        assert len(_rows(s)) == 1
    finally:
        s.close()
    copy = tmp_path / "copy" / "memry.db"
    assert b"private question" not in copy.read_bytes()
    assert b"Ada lives in Lisbon" in copy.read_bytes()


def test_a_store_from_before_the_log_gets_the_table(tmp_path):
    path = str(tmp_path / "old.db")
    _store(path).close()
    db = sqlite3.connect(path)
    db.execute("DROP TABLE search_log")
    db.commit()
    db.close()
    s = _store(path)
    try:
        s.search("lisbon", user_id="ada")
        assert len(_rows(s)) == 1
    finally:
        s.close()


def test_the_session_is_kept_only_inside_a_search_session_block(store):
    store.search("lisbon", user_id="ada")
    with search_session("s1"):
        store.search("porto", user_id="ada")
    store.search("porto", user_id="ada")
    assert [r["session"] for r in _rows(store)] == [None, "s1", None]


def _mcp_session(client, key: str):
    headers = {"accept": "application/json, text/event-stream",
               "content-type": "application/json", "Authorization": f"Bearer {key}"}
    init = client.post("/mcp/", headers=headers, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "test", "version": "0"}}})
    assert init.status_code == 200, init.text
    headers["mcp-session-id"] = init.headers["mcp-session-id"]
    client.post("/mcp/", headers=headers,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    calls = iter(range(2, 1000))

    def call(tool: str, arguments: dict) -> str:
        called = client.post("/mcp/", headers=headers, json={
            "jsonrpc": "2.0", "id": next(calls), "method": "tools/call",
            "params": {"name": tool, "arguments": arguments}})
        assert called.status_code == 200, called.text
        return _sse_json(called.text)["result"]["content"][0]["text"]

    return headers["mcp-session-id"], call


def test_searches_over_mcp_http_carry_a_hash_of_their_session_id():
    store = _store(api_key="admin-key")
    try:
        _remember(store, "Ada lives in Lisbon", user_id="default")
        with TestClient(create_app(store), base_url="http://127.0.0.1:8787") as client:
            first_id, first = _mcp_session(client, "admin-key")
            first("search_memories", {"query": "lisbon"})
            first("get_memory_context", {"query": "where does ada live"})
            second_id, second = _mcp_session(client, "admin-key")
            second("search_memories", {"query": "lisbon"})
        rows = _rows(store)
        hashed = lambda sid: hashlib.sha256(sid.encode()).hexdigest()[:16]  # noqa: E731
        assert [r["session"] for r in rows] == [hashed(first_id)] * 2 + [hashed(second_id)]
        assert first_id not in json.dumps(rows)  # only the hash is kept
        assert len(json.loads(rows[0]["returned"])) == 1
    finally:
        store.close()


def test_a_tool_call_without_http_keeps_no_session():
    import asyncio

    from memry.mcp_server import create_server
    store = _store()
    try:
        _remember(store, "Ada lives in Lisbon", user_id="default")
        asyncio.run(create_server(store).call_tool("search_memories", {"query": "lisbon"}))
        row = _rows(store)[0]
        assert row["session"] is None and len(json.loads(row["returned"])) == 1
    finally:
        store.close()
