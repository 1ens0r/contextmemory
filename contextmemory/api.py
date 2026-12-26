"""Public API of the ContextMemory memory layer.

Plug-and-play quickstart::

    from contextmemory import MemoryClient

    with MemoryClient.connect("my-agent") as brain:
        brain.add("I live in Seattle.", subject="user", predicate="location",
                  object="Seattle")
        report = brain.recall("Where do I live?")

``MemoryClient.connect()`` loads ``AppConfig`` and env vars, auto-detects a
local Ollama chat + embedding model (or an OpenAI-compatible endpoint), and
falls back cleanly to deterministic offline mode when no model server is
reachable.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import httpx

from .config import AppConfig
from .core import (
    WORLD,
    CellInput,
    EvidencePack,
    MemoryStore,
    Profile,
    SearchHit,
    StateProjection,
    to_ms,
)
from .engine.edge_extractor import EdgeExtractor
from .engine.embedder import Embedder, auto_embedder
from .engine.extractor import Extractor, LLMExtractor, NullExtractor
from .engine.memory import (
    DEFAULT_TOKEN_BUDGET,
    DEFAULT_TOP_K,
    IngestReport,
    MemoryEngine,
    RecallReport,
)
from .eval.protocol import OpenAICompatClient, ReaderClient, Session

#: Sentinel for "resolve the default journal path". ``None`` means in-memory
#: (no persistence); any str/Path means that journal file.
_DEFAULT_JOURNAL: object = object()


def _detect_ollama_chat_model(
    base_url: str, timeout: float = 1.0, *, edge: bool = False
) -> str | None:
    """Return the best installed non-embedding chat model on Ollama."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    try:
        resp = httpx.get(f"{root}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return None
        models = [
            str(m.get("name") or m.get("model") or "")
            for m in (resp.json().get("models") or [])
        ]
    except (httpx.HTTPError, OSError, ValueError):
        return None
    skip = ("bge", "nomic-embed", "mxbai-embed", "all-minilm", "embed", "e5-")
    chat = [m for m in models if m and not any(s in m.lower() for s in skip)]
    if not chat:
        return None
    prefs = (
        (
            "gemma4:e2b",
            "qwen3.5:2b",
            "gemma4:e4b",
            "qwen3.5:4b",
            "qwen2.5:1.5b",
            "gemma3:4b",
            "qwen3:4b",
            "gemma3:1b",
        )
        if edge
        else ("qwen2.5:7b", "qwen3:4b", "gemma3:4b", "qwen2.5:1.5b")
    )
    for pref in prefs:
        if pref in chat:
            return pref
    return chat[0]


def _make_reader(
    base_url: str,
    api_key: str,
    model: str,
    *,
    timeout: float = 180.0,
) -> ReaderClient:
    from .engine.ollama import OllamaChatClient

    root = base_url.rstrip("/")
    probe = root[: -len("/v1")] if root.endswith("/v1") else root
    try:
        resp = httpx.get(f"{probe}/api/tags", timeout=1.0)
        if resp.status_code == 200:
            return OllamaChatClient(probe, model, api_key=api_key or None,
                                    timeout=timeout)
    except (httpx.HTTPError, OSError):
        pass
    return OpenAICompatClient(root, api_key or "EMPTY", model, timeout=timeout)


class MemoryClient:
    """The public memory layer API for one container tag.

    Memory is persisted to a per-container journal automatically, so a fresh
    client in a later process recalls what earlier sessions stored - the
    "context follows you" guarantee. Pass ``journal_path=None`` to keep a
    client in-memory only.
    """

    def __init__(
        self,
        container_tag: str = "",
        *,
        extractor: Extractor | None = None,
        embedder: Embedder | None = None,
        journal_path: str | None | object = _DEFAULT_JOURNAL,
    ) -> None:
        if journal_path is _DEFAULT_JOURNAL:
            from .config import journal_path as _jp

            journal_path = str(_jp(container_tag))
        elif journal_path is not None:
            journal_path = str(journal_path)  # type: ignore[arg-type]
        self._engine = MemoryEngine(
            container_tag=container_tag,
            extractor=extractor or NullExtractor(),
            embedder=embedder,
            journal_path=journal_path,  # type: ignore[arg-type]
        )
        self._reader: ReaderClient | None = None

    @classmethod
    def connect(
        cls,
        container_tag: str | None = None,
        *,
        mode: str | None = None,
        model: str | None = None,
        extract_model: str | None = None,
        embed_model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        offline: bool = False,
        journal_path: str | None | object = _DEFAULT_JOURNAL,
    ) -> MemoryClient:
        """One-line plug-and-play constructor.

        Loads :class:`AppConfig` and env vars (``CONTEXTMEMORY_MODE``,
        ``CONTEXTMEMORY_MODEL``, ``CONTEXTMEMORY_EXTRACT_MODEL``,
        ``CONTEXTMEMORY_EMBED_MODEL``, ``CONTEXTMEMORY_BASE_URL``,
        ``CONTEXTMEMORY_API_KEY``, ``OPENAI_API_KEY``), auto-wires extraction
        + real semantic embeddings when reachable, and falls back gracefully
        to offline deterministic mode otherwise.

        Modes:
        * ``"auto"`` (default): LLM extraction when a model server is reachable.
        * ``"edge"``: zero-LLM deterministic ``EdgeExtractor`` (microsecond
          CPU ingest + bi-temporal projections + SleepGate) paired with local
          embeddings and an optional lightweight reader model.
        * ``"offline"``: zero network calls, lexical-only deterministic mode.
        """
        cfg = AppConfig.load()
        tag = container_tag if container_tag is not None else (cfg.container or "brain")
        eff_mode = (
            mode
            or os.environ.get("CONTEXTMEMORY_MODE")
            or ("offline" if offline else (cfg.mode or "auto"))
        ).strip().lower()
        if offline or eff_mode == "offline":
            return cls(tag, extractor=EdgeExtractor(), journal_path=journal_path)

        url = (
            base_url
            or os.environ.get("CONTEXTMEMORY_BASE_URL")
            or cfg.base_url
            or "http://localhost:11434"
        ).rstrip("/")
        key = (
            api_key
            or os.environ.get("CONTEXTMEMORY_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or cfg.api_key
            or ""
        )
        chat_model = (
            model
            or os.environ.get("CONTEXTMEMORY_MODEL")
            or cfg.model
            or ""
        )
        x_model = (
            extract_model
            or os.environ.get("CONTEXTMEMORY_EXTRACT_MODEL")
            or cfg.extract_model
            or chat_model
        )
        e_model = (
            embed_model
            or os.environ.get("CONTEXTMEMORY_EMBED_MODEL")
            or cfg.embed_model
            or ""
        )

        # Probe local Ollama when configured or on localhost.
        probe = url[: -len("/v1")] if url.endswith("/v1") else url
        ollama_up = False
        try:
            resp = httpx.get(f"{probe}/api/tags", timeout=1.0)
            ollama_up = resp.status_code == 200
        except (httpx.HTTPError, OSError):
            ollama_up = False

        is_edge = eff_mode == "edge"
        if ollama_up and not chat_model:
            chat_model = _detect_ollama_chat_model(probe, edge=is_edge) or ""
        if ollama_up and not x_model:
            x_model = chat_model

        extractor: Extractor | None = EdgeExtractor() if is_edge else None
        reader: ReaderClient | None = None
        is_remote = "localhost" not in probe and "127.0.0.1" not in probe
        if chat_model and (ollama_up or key or is_remote):
            reader = _make_reader(url, key, chat_model)
            if not is_edge:
                x_reader = (
                    reader if x_model == chat_model or not x_model
                    else _make_reader(url, key, x_model)
                )
                extractor = LLMExtractor(x_reader)

        embedder = auto_embedder(url, key, e_model)
        client = cls(
            tag,
            extractor=extractor,
            embedder=embedder,
            journal_path=journal_path,
        )
        client._reader = reader
        return client

    def __enter__(self) -> MemoryClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def container_tag(self) -> str:
        return self._engine.store.container_tag

    @property
    def reader(self) -> ReaderClient | None:
        return self._reader

    def set_extractor(self, extractor: Extractor | None) -> None:
        """Swap the write-path extractor without losing stored memory."""
        self._engine.set_extractor(extractor)

    @property
    def engine(self) -> MemoryEngine:
        return self._engine

    # --- write path --------------------------------------------------------

    def add(
        self,
        content: str,
        *,
        subject: str = "",
        predicate: str = "",
        object: str = "",
        kind: int = WORLD,
        ts: int | datetime = 0,
        ref: str = "",
        tags: list[str] | None = None,
        entities: list[str] | None = None,
    ) -> int:
        """Store a single cell directly (embeds, links, and persists)."""
        ts_ms = _ts_ms(ts)
        return self._engine.add(
            content,
            subject=subject,
            predicate=predicate,
            object=object,
            kind=kind,
            observed_at=ts_ms,
            valid_from=ts_ms,
            source_ref=ref,
            tags=tags,
            entities=entities,
        )

    def session(self, session: Session) -> IngestReport:
        """Ingest a whole conversation through the extraction pipeline."""
        return self._engine.ingest(session)

    def remember_async(self, session: Session) -> int:
        """Capture immediately in <1ms; extract + embed in the background."""
        return self._engine.ingest_async(session)

    def forget(self, cell_id: int) -> bool:
        """Forget a cell from active retrieval and persist durably."""
        return self._engine.forget(cell_id)

    def flush(self, timeout: float | None = None) -> None:
        """Wait for pending background extraction jobs to complete."""
        self._engine.flush(timeout=timeout)

    def close(self) -> None:
        """Flush background jobs and release resources."""
        self._engine.close()

    # --- read path ---------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        question_date: datetime | None = None,
        top_k: int = DEFAULT_TOP_K,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
    ) -> list[SearchHit]:
        report = self._engine.recall(
            query,
            question_date,
            token_budget=token_budget,
            top_k=top_k,
        )
        return report.hits

    def recall(
        self,
        query: str,
        *,
        question_date: datetime | None = None,
        top_k: int = DEFAULT_TOP_K,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
    ) -> RecallReport:
        return self._engine.recall(
            query,
            question_date,
            token_budget=token_budget,
            top_k=top_k,
        )

    def ask(
        self,
        query: str,
        reader: ReaderClient | None = None,
        *,
        question_date: datetime | None = None,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        reflect: bool = False,
    ) -> tuple[str, RecallReport]:
        """Recall evidence, pack it, and generate an answer with a reader."""
        active_reader = reader or self._reader
        if active_reader is None:
            raise ValueError(
                "No reader model configured; pass a ReaderClient or use "
                "MemoryClient.connect() with an active Ollama/OpenAI endpoint."
            )
        return self._engine.answer(
            query,
            question_date,
            active_reader,
            token_budget=token_budget,
            reflect=reflect,
        )

    def profile(self, question_date: datetime | None = None) -> Profile:
        return self._engine.profile(question_date)

    def projection(self, subject: str, predicate: str) -> StateProjection | None:
        return self._engine.projection(subject, predicate)

    def timeline(self, subject: str, predicate: str) -> list[SearchHit]:
        return self._engine.timeline(subject, predicate)

    # --- persistence -------------------------------------------------------

    def save(self, path: str) -> None:
        self._engine.save(path)

    def load(self, path: str) -> None:
        self._engine.load(path)


def _ts_ms(ts: int | datetime) -> int:
    if isinstance(ts, datetime):
        return to_ms(ts)
    return ts


__all__ = [
    "CellInput",
    "EdgeExtractor",
    "EvidencePack",
    "IngestReport",
    "LLMExtractor",
    "MemoryClient",
    "MemoryStore",
    "NullExtractor",
    "Profile",
    "RecallReport",
    "SearchHit",
    "Session",
    "StateProjection",
    "from_reader_client",
]


def from_reader_client(
    client: ReaderClient,
    container_tag: str = "",
    *,
    extractor: Extractor | None = None,
    embedder: Embedder | None = None,
) -> MemoryClient:
    """Build a client whose write path uses an LLM-backed extractor."""
    return MemoryClient(
        container_tag,
        extractor=extractor or LLMExtractor(client),
        embedder=embedder,
    )