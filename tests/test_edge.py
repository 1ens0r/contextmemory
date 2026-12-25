"""Tests for ETMC v4 Edge AI CPU-only features.

Covers:
* ``EdgeExtractor`` zero-LLM deterministic bi-temporal compilation:
  atomic multi-attribute extraction, canonical evolution + SleepGate,
  event-date backfill, multi-speaker attribution, assistant structured-line
  extraction vs generic essay skipping.
* ``MemoryClient.connect(..., mode="edge")`` + incremental journal persistence.
* ``EdgeMemorySystem`` eval harness adapter.
* Unit-aligned calendar deltas for small edge readers.
* C++ SQ8 SIMD introspection properties.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from contextmemory import EdgeExtractor, MemoryClient
from contextmemory.engine.memory import MemoryEngine, _fmt_delta
from contextmemory.eval.protocol import Session, Turn
from contextmemory.eval.systems import EdgeMemorySystem


class _EchoReader:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, messages, temperature=0.0, **kwargs) -> str:
        text = messages[-1]["content"]
        self.prompts.append(text)
        return "echo"


def test_edge_extractor_atomic_slots_and_evolution() -> None:
    ext = EdgeExtractor()
    eng = MemoryEngine(container_tag="edge-evo", extractor=ext)

    s1 = Session(
        session_id="s1",
        timestamp=datetime(2024, 1, 10),
        turns=[
            Turn(role="user", content="My name is Sarah. I live in Boston."),
            Turn(role="user", content="I work at Acme Corp as a Staff Engineer."),
            Turn(
                role="assistant",
                content="Certainly! Here are some tips to settle in.",
            ),
        ],
    )
    eng.ingest(s1)
    assert eng.store.projection("user", "name") is not None
    assert eng.store.projection("user", "location") is not None
    assert eng.store.projection("user", "employer") is not None

    # Update location in s2: name MUST survive untouched and Boston span MUST
    # be suppressed by SleepGate on current-location recall.
    s2 = Session(
        session_id="s2",
        timestamp=datetime(2024, 3, 15),
        turns=[Turn(role="user", content="I moved to Chicago yesterday.")],
    )
    eng.ingest(s2)

    proj_loc = eng.projection("user", "location")
    assert proj_loc is not None and proj_loc.version_count == 2
    rep_loc = eng.recall("Where do I currently live?", datetime(2024, 3, 20))
    assert any("Chicago" in h.cell.text for h in rep_loc.pack.items)
    assert all("Boston" not in sp.text for sp in rep_loc.spans)

    rep_name = eng.recall("What is my name?", datetime(2024, 3, 20))
    assert any("Sarah" in h.cell.text for h in rep_name.pack.items)

    # Historical timeline keeps both versions.
    tl = eng.timeline("user", "location")
    assert len(tl) == 2


def test_edge_extractor_personal_best_and_service_slots() -> None:
    ext = EdgeExtractor()
    s1 = Session(
        session_id="s1",
        timestamp=datetime(2024, 4, 1),
        turns=[
            Turn(
                role="user",
                content="My personal best in the 5K run is 27:12.",
            ),
            Turn(
                role="user",
                content="I got my guitar serviced at Tone Workshop.",
            ),
        ],
    )
    cells = ext.extract(s1)
    preds = {(c.predicate, c.object) for c in cells}
    assert ("personal_best", "27:12") in preds
    assert ("service", "Tone Workshop") in preds
    assert all(c.source_ref == "s1" for c in cells)


def test_edge_extractor_date_backfill_and_assistant_structured() -> None:
    ext = EdgeExtractor()
    s = Session(
        session_id="s-tech",
        timestamp=datetime(2024, 5, 10),
        turns=[
            Turn(role="user", content="I had a tire leak on 5/3."),
            Turn(
                role="assistant",
                content=(
                    "Sure, here is a helpful overview.\n"
                    "The X90 engine is implemented in Rust.\n"
                    "| Day | Shift |\n"
                    "| Sunday | Day Shift (8am-4pm) |"
                ),
            ),
        ],
    )
    cells = ext.extract(s)
    user_cell = [c for c in cells if "tire leak" in c.text]
    assert len(user_cell) == 1
    from datetime import UTC

    assert datetime.fromtimestamp(user_cell[0].valid_from / 1000, tz=UTC).date() == (
        datetime(2024, 5, 3).date()
    )
    asst_texts = [c.text for c in cells if c.subject == "assistant"]
    assert any("X90 engine is implemented in Rust" in t for t in asst_texts)
    assert any("Day Shift" in t for t in asst_texts)
    assert all("helpful overview" not in t for t in asst_texts)


def test_edge_extractor_multispeaker_and_abstention_guard() -> None:
    ext = EdgeExtractor()
    eng = MemoryEngine(container_tag="edge-ms", extractor=ext)
    s = Session(
        session_id="ms1",
        timestamp=datetime(2023, 5, 8),
        turns=[
            Turn(
                role="user",
                content="Alice: My grandmother gave me a silver locket in Sweden.",
            ),
            Turn(
                role="assistant",
                content="Bob: I love road cycling on Sunday mornings.",
            ),
        ],
    )
    eng.ingest(s)
    reader = _EchoReader()
    # Bob has NO locket -> deterministic abstention without calling reader.
    ans, _ = eng.answer(
        "What does Bob's silver locket symbolize?", datetime(2023, 5, 9), reader
    )
    low = ans.lower()
    assert (
        "do not have enough information" in low
        or "don't have enough information" in low
    )
    assert len(reader.prompts) == 0


def test_edge_mode_client_and_incremental_persistence(tmp_path: Path) -> None:
    jp = tmp_path / "edge.cm.bin"
    with MemoryClient.connect(
        "edge-test", mode="edge", offline=True, journal_path=str(jp)
    ) as c1:
        assert isinstance(c1.engine._extractor, EdgeExtractor)
        c1.session(
            Session(
                session_id="e1",
                timestamp=datetime(2024, 6, 1),
                turns=[Turn(role="user", content="I live in Kyoto.")],
            )
        )
        c1.session(
            Session(
                session_id="e2",
                timestamp=datetime(2024, 6, 2),
                turns=[Turn(role="user", content="My favorite tea is matcha.")],
            )
        )
        assert jp.exists()
        assert c1.engine.store.simd_backend
        assert c1.engine.store.memory_bytes > 0

    with MemoryClient.connect(
        "edge-test", mode="edge", offline=True, journal_path=str(jp)
    ) as c2:
        rep = c2.recall("favorite tea")
        assert any("matcha" in h.cell.text for h in rep.pack.items)
        rep2 = c2.recall("Where do I live?")
        assert any("Kyoto" in h.cell.text for h in rep2.pack.items)


def test_edge_memory_system_and_calendar_deltas() -> None:
    reader = _EchoReader()
    sys_obj = EdgeMemorySystem(reader, container_tag="sys-edge")
    sys_obj.ingest(
        Session(
            session_id="s1",
            timestamp=datetime(2024, 1, 1),
            turns=[Turn(role="user", content="I graduated with a degree in Physics.")],
        )
    )
    assert sys_obj.answer("What is my degree?", datetime(2024, 1, 15)) == "echo"
    assert "Physics" in reader.prompts[0]

    # Unit-aligned deltas for small edge readers.
    d0 = datetime(2024, 1, 15)
    assert _fmt_delta(int(datetime(2024, 1, 15).timestamp() * 1000), d0) in (
        "same day", "1 day ago"
    )
    assert _fmt_delta(int(datetime(2024, 1, 14).timestamp() * 1000), d0) in (
        "1 day ago", "2 days ago"
    )
    ms_13 = int(
        (datetime(2024, 1, 2) - datetime(1970, 1, 1)).total_seconds() * 1000
    )
    assert _fmt_delta(ms_13, datetime(2024, 1, 15)) == "13 days (~2 weeks ago)"
    ms_60 = int(
        (datetime(2023, 11, 16) - datetime(1970, 1, 1)).total_seconds() * 1000
    )
    assert (
        _fmt_delta(ms_60, datetime(2024, 1, 15))
        == "60 days (~9 weeks, ~2 months ago)"
    )


def test_edge_extractor_ignores_third_party_moves() -> None:
    ext = EdgeExtractor()
    eng = MemoryEngine(container_tag="edge-3p", extractor=ext)
    eng.ingest(
        Session(
            session_id="s1",
            timestamp=datetime(2024, 1, 1),
            turns=[Turn(role="user", content="I moved to Chicago.")],
        )
    )
    eng.ingest(
        Session(
            session_id="s2",
            timestamp=datetime(2024, 1, 5),
            turns=[
                Turn(role="user", content="The office moved to a new building."),
                Turn(role="user", content="My neighbor got a job at Initech."),
            ],
        )
    )
    proj_loc = eng.projection("user", "location")
    assert proj_loc is not None and proj_loc.version_count == 1
    rep_loc = eng.recall("Where do I currently live?", datetime(2024, 1, 10))
    assert any("Chicago" in h.cell.text for h in rep_loc.pack.items)
    assert eng.projection("user", "employer") is None


def test_strip_thinking_handles_think_and_thought_tags() -> None:
    from contextmemory.engine.ollama import strip_thinking

    assert strip_thinking("<think>scratchpad</think>Final answer.") == "Final answer."
    assert (
        strip_thinking("<thought>step 1\nstep 2</thought>\nTwo weeks ago.")
        == "Two weeks ago."
    )
    assert strip_thinking("</think>Answer") == "Answer"


def test_ollama_empty_content_fallback_retry() -> None:
    from contextmemory.engine.ollama import OllamaChatClient

    class _FakeResp:
        def __init__(self, body: dict) -> None:
            self._body = body

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return self._body

    calls: list[dict] = []

    class _FakeClient:
        def post(self, url: str, json: dict):
            calls.append(json)
            if len(calls) == 1:
                return _FakeResp(
                    {
                        "message": {
                            "content": "",
                            "thinking": "exhausted budget thinking...",
                        }
                    }
                )
            return _FakeResp({"message": {"content": "Recovered answer."}})

    cli = OllamaChatClient("http://localhost:11434", "gemma4:e2b")
    cli._client = _FakeClient()  # type: ignore[assignment]
    out = cli.complete(
        [{"role": "user", "content": "How many items?"}],
        temperature=0.0,
        think=True,
        max_tokens=256,
    )
    assert out == "Recovered answer."
    assert len(calls) == 2
    assert calls[0]["think"] is True
    assert calls[0]["options"]["num_predict"] == 1024
    assert calls[1]["think"] is False


def test_adaptive_thinking_and_edge_model_preference(monkeypatch) -> None:
    import httpx

    from contextmemory.api import _detect_ollama_chat_model

    class _ThinkingReader:
        supports_thinking = True

        def __init__(self, think_enabled: bool = False) -> None:
            self.think_enabled = think_enabled
            self.think_flags: list[bool] = []

        def complete(self, messages, temperature=0.0, think=False, **kwargs) -> str:
            self.think_flags.append(bool(think))
            return "ok"

    eng = MemoryEngine(container_tag="adaptive-think", extractor=EdgeExtractor())
    eng.ingest(
        Session(
            session_id="s1",
            timestamp=datetime(2024, 1, 1),
            turns=[
                Turn(role="user", content="I live in Berlin."),
                Turn(role="user", content="I bought a lamp and a chair."),
            ],
        )
    )
    # Default CPU fast mode (think_enabled=False) stays non-thinking.
    fast_reader = _ThinkingReader(think_enabled=False)
    eng.answer("Where do I currently live?", datetime(2024, 1, 2), fast_reader)
    eng.answer(
        "How many lamp and chair items were bought?",
        datetime(2024, 1, 2),
        fast_reader,
    )
    assert fast_reader.think_flags == [False, False]

    # Opt-in adaptive thinking routes hard queries to think=True only.
    think_reader = _ThinkingReader(think_enabled=True)
    eng.answer("Where do I currently live?", datetime(2024, 1, 2), think_reader)
    eng.answer(
        "How many lamp and chair items were bought?",
        datetime(2024, 1, 2),
        think_reader,
    )
    assert think_reader.think_flags == [False, True]

    class _TagResp:
        status_code = 200

        def json(self) -> dict:
            return {
                "models": [
                    {"name": "qwen2.5:1.5b"},
                    {"name": "gemma4:e2b"},
                    {"name": "qwen3.5:2b"},
                ]
            }

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _TagResp())
    assert _detect_ollama_chat_model("http://localhost:11434", edge=True) == (
        "gemma4:e2b"
    )


def test_etmc_v5_coreference_relative_dates_facets_and_reflective() -> None:
    from contextmemory.engine.extractor import resolve_relative_dates
    from contextmemory.engine.memory import _decompose_query_facets, format_evidence

    # 1. Deterministic relative-date resolution.
    ref = datetime(2023, 5, 8)  # Monday
    notes = resolve_relative_dates(
        "I went yesterday, painted a sunrise last year, and plan to camp next month.",
        ref,
    )
    joined = " | ".join(notes)
    assert "yesterday=2023-05-07" in joined
    assert "last year=2022" in joined
    assert "next month=June 2023" in joined

    # 2. Intra-turn coreference preservation (pronoun sentence stays with antecedent).
    ext = EdgeExtractor()
    sess = Session(
        session_id="s-heirloom",
        timestamp=datetime(2023, 5, 20),
        turns=[
            Turn(
                role="user",
                content=(
                    "I'm trying to get my grandmother's vintage diamond necklace "
                    "insured, but I'm not sure where to start. "
                    "I inherited it recently, along with an antique music box."
                ),
            )
        ],
    )
    cells = ext.extract(sess)
    assert any(
        "diamond necklace" in c.text and "music box" in c.text for c in cells
    )

    # 3. Multi-facet query decomposition for comparison questions.
    facets = _decompose_query_facets(
        "Which trip did I take first, the one to Europe with family or the "
        "solo trip to Thailand?"
    )
    assert len(facets) == 2
    assert "Europe" in facets[0] and "Thailand" in facets[1]

    # 4. Inline resolved dates in format_evidence + O(1) get_cell + reflect=True.
    eng = MemoryEngine(container_tag="v5-reflect", extractor=EdgeExtractor())
    eng.ingest(
        Session(
            session_id="s1",
            timestamp=datetime(2023, 5, 8),
            turns=[
                Turn(
                    role="user",
                    content="Alice: I went to a support group yesterday.",
                ),
                Turn(role="user", content="Alice: I painted a lake sunrise last year."),
            ],
        )
    )
    rep = eng.recall("When did Alice go to the support group?", datetime(2023, 5, 10))
    ev = format_evidence(rep.pack, spans=rep.spans, question_date=datetime(2023, 5, 10))
    assert "yesterday=2023-05-07" in ev
    assert rep.pack.items
    c0 = eng.store.get_cell(rep.pack.items[0].cell.cell_id)
    assert c0 is not None and c0.cell_id == rep.pack.items[0].cell.cell_id

    # 5. Multi-valued facts never overwrite each other across sessions.
    for i in range(4):
        eng.ingest(
            Session(
                session_id=f"pref-{i}",
                timestamp=datetime(2023, 6, i + 1),
                turns=[
                    Turn(
                        role="user",
                        content=f"I really love baking dessert variety number {i}.",
                    )
                ],
            )
        )
    active = eng.store.list_cells(limit=100, include_inactive=False)
    assert sum("dessert variety" in c.text for c in active) == 4


def test_etmc_v5_phatic_filtering_media_attachment_and_slot_atomicity() -> None:
    ext = EdgeExtractor()
    sess = Session(
        session_id="s-dialogue",
        timestamp=datetime(2023, 8, 12),
        turns=[
            Turn(role="user", content="Melanie: Hey, Caroline!"),
            Turn(
                role="assistant",
                content="Caroline: Long time no talk! Yeah, it's true!",
            ),
            Turn(
                role="user",
                content=(
                    "Melanie: Nature is amazing, here is a painting I finished "
                    "yesterday. [shared photo: a painting of a sunset over a lake]"
                ),
            ),
            Turn(
                role="assistant",
                content=(
                    "Caroline: My name is Caroline. I live in Portland. "
                    "I work at Stripe."
                ),
            ),
        ],
    )
    cells = ext.extract(sess)
    # Phatic greetings / acknowledgments are not promoted to MemoryCells.
    assert not any("Hey, Caroline" in c.text for c in cells)
    assert not any("Long time no talk" in c.text for c in cells)
    # Media caption stays attached to its accompanying painting sentence.
    assert any(
        "painting I finished yesterday" in c.text and "sunset over a lake" in c.text
        for c in cells
    )
    # Functional slots remain strictly atomic (never coalesced into one cell).
    preds = {c.predicate: c.object for c in cells if c.subject == "caroline"}
    assert preds.get("name") == "Caroline"
    assert preds.get("location") == "Portland"
    assert preds.get("employer") == "Stripe"

