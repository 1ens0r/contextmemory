"""Tests for the flagship & plug-and-play overhaul."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import httpx

from contextmemory import MemoryClient
from contextmemory.config import journal_path
from contextmemory.core import WORLD, MemoryStore
from contextmemory.engine.embedder import (
    OllamaEmbedder,
    OpenAICompatEmbedder,
    auto_embedder,
    detect_ollama_embed_model,
)
from contextmemory.engine.memory import MemoryEngine
from contextmemory.eval.protocol import Session, Turn
from contextmemory.integrations import (
    handle_tool_call,
    mcp_config_snippet,
    memory_context,
    openai_tools,
)


def test_500_cell_bm25_and_dense_no_cutoff() -> None:
    store = MemoryStore("py-scale")
    target = 0
    for i in range(500):
        text = (
            "User keeps a cobalt telescope in the attic."
            if i == 450
            else f"Ordinary filler log line number {i}."
        )
        cid = store.reconcile(
            __import__("contextmemory.core", fromlist=["CellInput"]).CellInput(
                text=text, subject=f"item_{i}", predicate="note",
                observed_at=1_700_000_000_000 + i * 1000,
                valid_from=1_700_000_000_000 + i * 1000,
            )
        )
        vec = [1.0, 0.0, 0.0, 0.0] if i == 450 else [0.0, 1.0, 0.0, 0.0]
        if i == 450:
            target = cid
        store.add_embedding(cid, vec)

    plan = store.compile("cobalt telescope attic", 1_700_000_999_000)
    bm25_hits = store.search(plan)
    assert bm25_hits and bm25_hits[0].cell_id == target

    vplan = store.compile("astronomy stargazing", 1_700_000_999_000)
    vec_hits = store.search(vplan, [0.99, 0.01, 0.0, 0.0])
    assert vec_hits and vec_hits[0].cell_id == target


def test_canonical_predicate_evolution_and_timeline() -> None:
    client = MemoryClient("evo-py", journal_path=None)
    t1 = datetime(2024, 1, 10, tzinfo=UTC)
    t2 = datetime(2024, 6, 1, tzinfo=UTC)
    t3 = datetime(2024, 7, 1, tzinfo=UTC)
    t4 = datetime(2024, 9, 1, tzinfo=UTC)

    client.add("User works at Acme Corp.", subject="the user",
               predicate="workplace", object="Acme Corp", ts=t1)
    client.add("User now works at Globex.", subject="user",
               predicate="employer", object="Globex", ts=t3)

    proj = client.projection("user", "company")
    assert proj is not None and proj.version_count == 2

    chain = client.timeline("user", "employer")
    assert len(chain) == 2
    assert "Globex" in chain[0].text
    assert "Acme" in chain[1].text

    # Point-in-time query before Globex returns Acme.
    pit = client.recall("Where does the user work?", question_date=t2)
    assert pit.hits and "Acme" in pit.hits[0].text

    # Current query after Globex returns Globex.
    cur = client.recall("Where does the user work?", question_date=t4)
    assert cur.hits and "Globex" in cur.hits[0].text


def test_ollama_embedder_native_and_fallback() -> None:
    calls: list[str] = []

    def handler_native(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0]]})

    emb = OllamaEmbedder("http://localhost:11434", "bge-base")
    emb._client = httpx.Client(  # noqa: SLF001
        transport=httpx.MockTransport(handler_native), base_url="http://localhost:11434"
    )
    vecs = emb.embed(["a", "b"])
    assert vecs == [[1.0, 0.0], [0.0, 1.0]]
    assert emb.dim == 2
    assert calls == ["/api/embed"]

    def handler_legacy(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/embed":
            return httpx.Response(404)
        return httpx.Response(200, json={"embedding": [0.5, 0.5, 0.0]})

    emb2 = OllamaEmbedder("http://localhost:11434", "legacy-embed")
    emb2._client = httpx.Client(  # noqa: SLF001
        transport=httpx.MockTransport(handler_legacy), base_url="http://localhost:11434"
    )
    vecs2 = emb2.embed(["hello"])
    assert vecs2 == [[0.5, 0.5, 0.0]]
    assert emb2.dim == 3


def test_openai_compat_embedder_sorts_by_index() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/embeddings"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    emb = OpenAICompatEmbedder("https://api.example.com/v1", "sk-test", "text-embed")
    emb._client = httpx.Client(  # noqa: SLF001
        transport=httpx.MockTransport(handler), base_url="https://api.example.com"
    )
    assert emb.embed(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert emb.dim == 2


def test_auto_embedder_detects_and_returns_none_offline(monkeypatch) -> None:
    class _Resp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict:
            return self._payload

    monkeypatch.setattr(
        httpx, "get",
        lambda url, timeout=1.0: _Resp(
            200, {"models": [{"name": "qwen2.5:7b"}, {"name": "bge-base-en-v1.5"}]}
        ),
    )
    assert detect_ollama_embed_model("http://localhost:11434") == "bge-base-en-v1.5"
    emb = auto_embedder("http://localhost:11434")
    assert isinstance(emb, OllamaEmbedder)

    def _down(url, timeout=1.0):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "get", _down)
    assert auto_embedder("http://localhost:11434") is None


def test_add_and_forget_persist_across_reload(tmp_path) -> None:
    jpath = tmp_path / "durable.cm.bin"
    c1 = MemoryClient("dur", journal_path=str(jpath))
    cid = c1.add("Secret passphrase is amber-otter.", subject="user",
                 predicate="secret", object="amber-otter")
    assert jpath.exists()

    c2 = MemoryClient("dur", journal_path=str(jpath))
    assert any(
        "amber-otter" in h.text for h in c2.recall("passphrase amber otter").hits
    )

    assert c2.forget(cid) is True
    c3 = MemoryClient("dur", journal_path=str(jpath))
    assert c3.recall("passphrase amber otter").hits == []


def test_corrupt_journal_is_backed_up_not_wiped(tmp_path) -> None:
    jpath = tmp_path / "bad.cm.bin"
    jpath.write_bytes(b"not-a-valid-cm-journal" * 4)
    eng = MemoryEngine("bad", journal_path=jpath)
    assert eng.load_error is not None
    backups = list(tmp_path.glob("bad.cm.bin.corrupt.*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"not-a-valid-cm-journal" * 4


def test_container_path_no_collision() -> None:
    p_clean = journal_path("brain")
    assert p_clean.name == "brain.cm.bin"
    p_slash = journal_path("user/1")
    p_under = journal_path("user_1")
    assert p_slash != p_under
    assert p_under.name == "user_1.cm.bin"


def test_remember_async_and_flush() -> None:
    class _StubExtractor:
        def extract(self, session: Session):
            from contextmemory.core import CellInput, to_ms

            return [
                CellInput(
                    text="User plays cello on weekends.",
                    subject="user",
                    predicate="hobby",
                    object="cello",
                    observed_at=to_ms(session.timestamp),
                    valid_from=to_ms(session.timestamp),
                )
            ]

    with MemoryClient("async-test", extractor=_StubExtractor(),
                      journal_path=None) as client:
        eid = client.remember_async(
            Session(
                session_id="a1",
                timestamp=datetime(2024, 5, 1, tzinfo=UTC),
                turns=[Turn(role="user", content="I play cello on weekends.")],
            )
        )
        assert eid > 0
        client.flush(timeout=5.0)
        hits = client.recall("What is the user's hobby?").hits
        assert any("cello" in h.text for h in hits)


def test_connect_offline() -> None:
    with MemoryClient.connect("offline-conn", offline=True,
                              journal_path=None) as client:
        client.add("User lives in Tokyo.", subject="user",
                   predicate="location", object="Tokyo")
        assert any("Tokyo" in h.text for h in client.recall("Where do I live?").hits)


def test_integrations_helpers() -> None:
    tools = openai_tools()
    names = {t["function"]["name"] for t in tools}
    assert {"memory", "recall", "profile", "timeline", "forget"} == names

    client = MemoryClient("int-test", journal_path=None)
    assert "stored" in handle_tool_call(
        client, "memory",
        {"content": "User uses Neovim.", "subject": "user",
         "predicate": "editor", "object": "Neovim"},
    )
    assert "Neovim" in handle_tool_call(client, "recall", {"query": "editor Neovim"})
    ctx = memory_context(client, "editor Neovim")
    assert ctx.startswith("<memory>") and "Neovim" in ctx
    assert "user/editor" in handle_tool_call(
        client, "timeline", {"subject": "user", "predicate": "editor"}
    )
    snippet = mcp_config_snippet("work", project_path=Path("/tmp/cm"))
    assert "mcpServers" in snippet and "contextmemory" in snippet["mcpServers"]


def test_http_flagship_routes_and_auth() -> None:
    from contextmemory.server import app as srvapp

    srvapp.configure_server(offline=True, api_key="secret-token")
    server = srvapp.start_server(18769)
    assert server is not None
    try:
        base = "http://127.0.0.1:18769"

        def req(method: str, path: str, body: dict | None = None,
                token: str | None = "secret-token") -> tuple[int, dict]:
            headers = {}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            data = None
            if body is not None:
                headers["Content-Type"] = "application/json"
                data = json.dumps(body).encode()
            r = urllib.request.Request(base + path, data=data, headers=headers,
                                       method=method)
            try:
                with urllib.request.urlopen(r, timeout=10) as resp:
                    return resp.status, json.loads(resp.read().decode())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read().decode())

        # Health + OpenAPI are public.
        st, spec = req("GET", "/v1/openapi.json", token=None)
        assert st == 200 and spec["openapi"] == "3.1.0"

        # Protected routes require Bearer token.
        st, _ = req("GET", "/v1/graph?space_id=http-flag", token=None)
        assert st == 401

        # Structured add + real edge in graph + timeline + forget via path route.
        st, _ = req("POST", "/v1/memories", {
            "space_id": "http-flag",
            "content": "User lives in Paris.",
            "subject": "user", "predicate": "location",
            "object": "Paris", "kind": WORLD,
        })
        assert st == 200
        st, _ = req("POST", "/v1/memories", {
            "space_id": "http-flag",
            "content": "User moved to Lyon.",
            "subject": "user", "predicate": "location",
            "object": "Lyon", "kind": WORLD,
        })
        assert st == 200

        st, graph = req("GET", "/v1/graph?space_id=http-flag")
        assert st == 200 and graph["edge_count"] >= 1
        assert any(e["derived"] is False for e in graph["edges"])

        st, tl = req(
            "GET", "/v1/timeline?space_id=http-flag&subject=user&predicate=location"
        )
        assert st == 200 and len(tl["versions"]) == 2

        st, ask = req(
            "POST", "/v1/ask",
            {"space_id": "http-flag", "query": "Where do I live?"},
        )
        assert st == 200 and ask["mode"] == "retrieval_only" and "Lyon" in ask["answer"]

        mid = ask["hits"][0]["id"]
        st, fresp = req("POST", f"/v1/memories/{mid}/forget", {"space_id": "http-flag"})
        assert st == 200 and fresp["forgot"] == int(mid)
    finally:
        srvapp.configure_server(offline=True, api_key="")
        server.shutdown()


def test_doctor_and_setup_auto(capsys, monkeypatch) -> None:
    from contextmemory.cli import _cmd_doctor
    from contextmemory.setup import run_setup

    monkeypatch.setattr(
        "contextmemory.setup._probe_ollama", lambda url, timeout=2.0: []
    )
    assert run_setup(auto=True) == 0
    out = capsys.readouterr().out
    assert "mcpServers" in out

    assert _cmd_doctor(argparse.Namespace(mcp_config=True)) == 0
    dout = capsys.readouterr().out
    assert "C++ ETMC core" in dout and "READY" in dout


def test_dual_granularity_spans_recover_missed_details_without_stale_leak() -> None:
    from contextmemory.core import CellInput, to_ms

    class _DroppingExtractor:
        """Simulates an LLM extractor that drops casual asides & assistant tables."""

        def extract(self, session: Session) -> list[CellInput]:
            ts = to_ms(session.timestamp)
            if "Boston" in session.turns[0].content:
                return [
                    CellInput(
                        text="User lives in Boston.",
                        subject="user",
                        predicate="location",
                        object="Boston",
                        observed_at=ts,
                        valid_from=ts,
                    )
                ]
            return [
                CellInput(
                    text="User lives in Chicago.",
                    subject="user",
                    predicate="location",
                    object="Chicago",
                    observed_at=ts,
                    valid_from=ts,
                )
            ]

    eng = MemoryEngine("dual-gran", extractor=_DroppingExtractor())
    eng.ingest(
        Session(
            session_id="s1",
            timestamp=datetime(2023, 5, 20, tzinfo=UTC),
            turns=[
                Turn(
                    role="user",
                    content=(
                        "I live in Boston. Also I got my guitar services "
                        "from the music shop on Main St."
                    ),
                ),
                Turn(
                    role="assistant",
                    content=(
                        "SIAC_GEE implements the 6S algorithm. "
                        "Admon Sunday shift is 8 am - 4 pm."
                    ),
                ),
            ],
        )
    )
    eng.ingest(
        Session(
            session_id="s2",
            timestamp=datetime(2023, 6, 10, tzinfo=UTC),
            turns=[Turn(role="user", content="I moved to Chicago.")],
        )
    )

    qdate = datetime(2023, 6, 15, tzinfo=UTC)
    r_guitar = eng.recall("Where did I get my guitar serviced?", qdate)
    assert any("Main St" in sp.text for sp in r_guitar.spans)

    r_siac = eng.recall("Which algorithm is implemented in SIAC_GEE?", qdate)
    assert any("6S" in sp.text for sp in r_siac.spans)

    # Current location must NOT leak superseded Boston span.
    r_loc = eng.recall("Where do I currently live?", qdate)
    assert any("Chicago" in h.text for h in r_loc.hits)
    assert all("Boston" not in sp.text for sp in r_loc.spans)


def test_date_backfill_and_precomputed_calendar_deltas() -> None:
    import json as _json

    from contextmemory.core import to_ms
    from contextmemory.engine.extractor import parse_cells
    from contextmemory.engine.memory import format_evidence

    ref = datetime(2022, 11, 18, 5, 47)
    payload = _json.dumps({
        "cells": [{
            "text": "The user attended a friends and family sale at Nordstrom.",
            "subject": "user",
            "predicate": "event",
            "object": "Nordstrom sale",
            "event_date": "",
            "evidence_span": (
                "Yesterday, I attended a friends and family sale at Nordstrom."
            ),
        }]
    })
    cells = parse_cells(payload, to_ms(ref), ref)
    assert len(cells) == 1
    eng = MemoryEngine("delta-test")
    eng.store.reconcile(cells[0])
    qdate = datetime(2022, 12, 1, 11, 48)
    rep = eng.recall("How many weeks ago did I attend the Nordstrom sale?", qdate)
    formatted = format_evidence(rep.pack, spans=rep.spans, question_date=qdate)
    assert "2022-11-17" in formatted
    assert "14 days (2 weeks ago)" in formatted


def test_locomo_date_parser_and_hybrid_rag_baseline() -> None:
    from benchmarks.run_official import parse_locomo_datetime
    from contextmemory.eval import HybridRagSystem
    from contextmemory.eval.latency import NullReader

    dt = parse_locomo_datetime("1:56 pm on 8 May, 2023", 1)
    assert (dt.year, dt.month, dt.day, dt.hour, dt.minute) == (2023, 5, 8, 13, 56)

    rag = HybridRagSystem(NullReader())
    rag.ingest(
        Session(
            session_id="r1",
            timestamp=datetime(2024, 1, 1),
            turns=[
                Turn(
                    role="user",
                    content="My favorite rice is Japanese short-grain rice.",
                )
            ],
        )
    )
    assert rag._engine.store.cell_count == 1  # noqa: SLF001

    from contextmemory.eval.dimensions import is_abstention

    assert is_abstention(
        "The provided evidence does not contain any information about a pet."
    )
    assert is_abstention(
        "I do not have enough information to answer the question."
    )


def test_entity_swap_abstention_guard() -> None:
    from contextmemory.eval.dimensions import is_abstention
    from contextmemory.eval.latency import NullReader

    class _CountingReader(NullReader):
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages, temperature=0.0, max_tokens=None,
                     json_mode=False) -> str:
            self.calls += 1
            return "courage"

    client = MemoryClient("swap-guard", journal_path=None)
    client.add(
        "Alice's emerald locket from her grandmother symbolizes courage.",
        subject="alice",
        predicate="possession",
        object="emerald locket",
        entities=["Alice"],
    )
    client.add(
        "Bob enjoys road cycling on weekends.",
        subject="bob",
        predicate="hobby",
        object="cycling",
        entities=["Bob"],
    )
    reader = _CountingReader()
    # Entity-swap trap: Bob never owned a locket -> must abstain cleanly
    # without even calling the reader to confabulate from Alice's cell.
    ans, _ = client.ask("What does Bob's emerald locket symbolize?", reader)
    assert is_abstention(ans)
    assert reader.calls == 0
