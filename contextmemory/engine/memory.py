"""Memory engine — ETMC orchestration.

Write path: capture immutable episodes (cheap, no LLM), extract structured
cells (single LLM call per session, pluggable), reconcile deterministically in
the C++ core (dedup / version / project), embed. Read path: compile the query
into a bounded plan (no LLM), search, pack the minimum-sufficient evidence
under a token budget, and optionally generate an answer with a reader model.

Telemetry separates capture / extraction / reconcile / retrieval / packing /
answer so latency and token claims are measurable per stage.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from ..core import (
    EXTENDS,
    RELATED,
    WORLD,
    CellInput,
    EvidencePack,
    MemoryStore,
    Profile,
    QueryPlan,
    SearchHit,
    SpanHit,
    StateProjection,
    to_ms,
)
from ..eval.protocol import ReaderClient, Session
from .embedder import Embedder
from .extractor import Extractor, NullExtractor

DEFAULT_TOKEN_BUDGET = 512
DEFAULT_TOP_K = 8
_SIMILAR_EDGE_THRESHOLD = 0.78
_FINITE_UNTIL_MAX = 2**60
_LOG = logging.getLogger(__name__)


@contextlib.contextmanager
def _file_lock(journal_path: str) -> Iterator[None]:
    """Advisory cross-process lock around journal persistence."""
    lock_path = f"{journal_path}.lock"
    Path(lock_path).parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


_NAMED_TURN_PREFIX_RE = re.compile(r"^[A-Z][a-zA-Z0-9_-]{1,20}:\s")


def _format_transcript(session: Session) -> str:
    """Format turns while preserving named-speaker labels without role wrapping."""
    lines: list[str] = []
    for turn in session.turns:
        content = turn.content.strip()
        if not content:
            continue
        if _NAMED_TURN_PREFIX_RE.match(content):
            lines.append(content)
        else:
            lines.append(f"{turn.role}: {content}")
    return "\n".join(lines)


def _asof(question_date: datetime | None) -> int:
    """Question reference time in epoch ms; ``None`` means right now.

    A missing date must not mean the epoch (1970): "current state" queries
    would then evaluate validity windows at the beginning of time and miss
    every cell. The intuitive contract is "as of now".

    Uses naive ``datetime.now()`` to stay consistent with the write path,
    which timestamps sessions with ``datetime.now()`` and lets ``to_ms`` treat
    naive values as UTC. Mixing aware-UTC "now" with naive-UTC stored
    timestamps shifts the reference by the local UTC offset and can push it
    before a just-stored cell's validity window.
    """
    return to_ms(question_date) if question_date is not None else to_ms(
        datetime.now()
    )


@dataclass
class IngestReport:
    episode_id: int = 0
    cells: int = 0
    new_cells: int = 0
    dup_cells: int = 0
    capture_ms: float = 0.0
    extract_ms: float = 0.0
    reconcile_ms: float = 0.0
    embed_ms: float = 0.0
    extract_prompt_tokens: int = 0
    extract_output_tokens: int = 0


@dataclass
class RecallReport:
    plan: QueryPlan = None  # type: ignore[assignment]
    hits: list[SearchHit] = field(default_factory=list)
    pack: EvidencePack = None  # type: ignore[assignment]
    spans: list[SpanHit] = field(default_factory=list)
    compile_ms: float = 0.0
    search_ms: float = 0.0
    pack_ms: float = 0.0
    embed_ms: float = 0.0

    @property
    def tokens(self) -> int:
        base = self.pack.tokens if self.pack else 0
        span_toks = sum(len(s.text) // 4 + 8 for s in self.spans)
        return base + span_toks

    @property
    def sufficient(self) -> bool:
        return bool((self.pack and self.pack.sufficient) or self.spans)

    @property
    def time_mode_name(self) -> str:
        return _time_name(self.plan.time_mode) if self.plan else "none"


def _time_name(mode: int) -> str:
    return {0: "current", 1: "historical", 2: "interval", 3: "relative",
            4: "none"}.get(mode, "none")


class MemoryEngine:
    """Ties an extractor, embedder, and the C++ ETMC store into one system."""

    def __init__(
        self,
        container_tag: str = "",
        extractor: Extractor | None = None,
        embedder: Embedder | None = None,
        *,
        journal_path: str | Path | None = None,
    ) -> None:
        self._store = MemoryStore(container_tag)
        self._extractor: Extractor = extractor or NullExtractor()
        self._embedder = embedder
        self._cells_ingested = 0
        self._extract_failures = 0
        self._fallback_count = 0
        self._load_error: str | None = None
        # Dedup accounting across the engine lifetime, not per ingest() call:
        # a cell duplicating a prior session's cell is a dup, not new.
        self._seen_ids: set[int] = set()
        self._persist_failures = 0
        self._journal: str | None = str(journal_path) if journal_path else None
        self._executor: ThreadPoolExecutor | None = None
        self._pending: list[Future[None]] = []
        self._bg_lock = threading.Lock()
        if self._journal:
            self._load_journal_safely(self._journal)

    def _load_journal_safely(self, path: str) -> None:
        if not Path(path).exists():
            return
        try:
            with _file_lock(path):
                self._store.load(path)
            self._rebuild_seen_ids()
        except FileNotFoundError:
            return
        except (OSError, RuntimeError, ValueError) as exc:
            # Never silently wipe a corrupt journal on the next ingest().
            # Preserve the unreadable file as a timestamped backup and expose
            # load_error for observability.
            self._load_error = str(exc)
            backup = f"{path}.corrupt.{int(time.time())}"
            with contextlib.suppress(OSError):
                shutil.copy2(path, backup)
            _LOG.warning(
                "Journal %s failed to load (%s); backed up to %s",
                path, exc, backup,
            )

    def _rebuild_seen_ids(self) -> None:
        self._seen_ids = {
            c.cell_id
            for c in self._store.list_cells(limit=100_000, include_inactive=True)
        }

    def reload(self) -> bool:
        """Reload journal from disk to observe writes from other processes."""
        if not self._journal or not Path(self._journal).exists():
            return False
        try:
            with _file_lock(self._journal):
                self._store.load(self._journal)
            self._rebuild_seen_ids()
            return True
        except (OSError, RuntimeError, ValueError) as exc:
            self._load_error = str(exc)
            return False

    def persist(self) -> None:
        """Write the memory journal incrementally (no-op without a journal path).

        Uses O(delta) append-only WAL flush for append-heavy edge workloads and
        automatically falls back to full atomic rewrite when records mutate
        in-place (supersede/forget) or every 64 appends.
        """
        if self._journal:
            try:
                Path(self._journal).parent.mkdir(parents=True, exist_ok=True)
                with _file_lock(self._journal):
                    self._store.save_incremental(self._journal)
            except (OSError, RuntimeError, ValueError):
                self._persist_failures += 1

    def compact(self) -> None:
        """Perform a full atomic journal rewrite to reclaim superseded space."""
        if self._journal:
            try:
                Path(self._journal).parent.mkdir(parents=True, exist_ok=True)
                with _file_lock(self._journal):
                    self._store.save(self._journal)
            except (OSError, RuntimeError, ValueError):
                self._persist_failures += 1

    @property
    def store(self) -> MemoryStore:
        return self._store

    @property
    def embedder(self) -> Embedder | None:
        return self._embedder

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def set_extractor(self, extractor: Extractor | None) -> None:
        """Swap the write-path extractor, keeping the same store.

        Lets a live session adopt LLM extraction without losing the cells the
        deterministic path already wrote to this engine.
        """
        self._extractor = extractor or NullExtractor()

    @property
    def cells_ingested(self) -> int:
        return self._cells_ingested

    @property
    def extract_failures(self) -> int:
        return self._extract_failures

    @property
    def fallback_count(self) -> int:
        return self._fallback_count

    @property
    def persist_failures(self) -> int:
        return self._persist_failures

    # --- write path ---------------------------------------------------------

    def _embed_and_link(self, created: list[tuple[CellInput, int]]) -> float:
        """Embed newly created cells and link close semantic neighbors."""
        if self._embedder is None or not created:
            return 0.0
        t0 = time.perf_counter()
        try:
            vectors = self._embedder.embed([c.text for c, _ in created])
        except Exception:  # noqa: BLE001 - embedding outage must not drop cells
            _LOG.debug("Embedding failed; keeping lexical-only cells", exc_info=True)
            return (time.perf_counter() - t0) * 1000
        for (cell_in, cell_id), vec in zip(created, vectors, strict=True):
            # Query similar existing cells BEFORE adding this vector so it
            # never links to itself.
            try:
                neighbors = self._store.similar_cells(vec, top_k=3)
            except Exception:
                neighbors = []
            self._store.add_embedding(cell_id, vec)
            for other_id, sim in neighbors:
                if other_id == cell_id or sim < _SIMILAR_EDGE_THRESHOLD:
                    continue
                edge_type = EXTENDS if (
                    cell_in.subject
                    and self._same_subject(other_id, cell_in.subject)
                ) else RELATED
                with contextlib.suppress(Exception):
                    self._store.link(
                        edge_type, other_id, cell_id, cell_in.observed_at
                    )
        return (time.perf_counter() - t0) * 1000

    def _embed_episode_spans(self, episode_id: int) -> float:
        """Batch-embed verbatim EpisodeSpans when using a compressing extractor."""
        if (
            self._embedder is None
            or episode_id <= 0
            or isinstance(self._extractor, NullExtractor)
        ):
            return 0.0
        spans = self._store.episode_spans(episode_id)
        if not spans:
            return 0.0
        t0 = time.perf_counter()
        try:
            for i in range(0, len(spans), 32):
                batch = spans[i : i + 32]
                vecs = self._embedder.embed([s.text for s in batch])
                for sp, vec in zip(batch, vecs, strict=True):
                    self._store.add_span_embedding(sp.span_id, vec)
        except Exception:  # noqa: BLE001
            _LOG.debug("Span embedding failed; keeping BM25 spans", exc_info=True)
        return (time.perf_counter() - t0) * 1000

    def _same_subject(self, cell_id: int, subject: str) -> bool:
        target = subject.strip().lower()
        for c in self._store.list_cells(limit=100_000, include_inactive=False):
            if c.cell_id == cell_id:
                return c.subject.strip().lower() == target
        return False

    def add(
        self,
        text: str,
        *,
        subject: str = "",
        predicate: str = "",
        object: str = "",
        kind: int = WORLD,
        observed_at: int = 0,
        valid_from: int = 0,
        confidence: float = 1.0,
        salience: float = 0.5,
        source_ref: str = "",
        tags: list[str] | None = None,
        entities: list[str] | None = None,
    ) -> int:
        """Store a single cell directly, embedding, linking, and persisting."""
        cell = CellInput(
            text=text,
            subject=subject,
            predicate=predicate,
            object=object,
            kind=kind,
            observed_at=observed_at,
            valid_from=valid_from,
            confidence=confidence,
            salience=salience,
            source_ref=source_ref,
            tags=list(tags or []),
            entities=list(entities or []),
        )
        cell_id = self._store.reconcile(cell)
        if cell_id and cell_id not in self._seen_ids:
            self._seen_ids.add(cell_id)
            self._cells_ingested += 1
            self._embed_and_link([(cell, cell_id)])
        self.persist()
        return cell_id

    def forget(self, cell_id: int) -> bool:
        """Forget a cell and persist the change durably."""
        forgotten = self._store.forget(cell_id)
        if forgotten:
            self.persist()
        return forgotten

    def ingest(self, session: Session) -> IngestReport:
        report = IngestReport()

        transcript = _format_transcript(session)
        t0 = time.perf_counter()
        report.episode_id = self._store.capture_episode(
            transcript,
            observed_at=to_ms(session.timestamp),
            session_id=_stable_session_id(session.session_id),
        )
        report.capture_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        try:
            cells = self._extractor.extract(session)
        except Exception:  # noqa: BLE001 - extraction must never kill ingest
            self._extract_failures += 1
            cells = NullExtractor().extract(session)
        report.extract_ms = (time.perf_counter() - t0) * 1000
        report.extract_prompt_tokens = _estimate_tokens(transcript)
        report.extract_output_tokens = _estimate_tokens("".join(c.text for c in cells))

        t0 = time.perf_counter()
        created: list[tuple[CellInput, int]] = []
        for cell in cells:
            cell_id = self._store.reconcile(cell)
            if cell_id in self._seen_ids:
                report.dup_cells += 1
            else:
                self._seen_ids.add(cell_id)
                report.new_cells += 1
                created.append((cell, cell_id))
        report.reconcile_ms = (time.perf_counter() - t0) * 1000
        report.cells = len(cells)
        self._cells_ingested += report.new_cells

        report.embed_ms = (
            self._embed_and_link(created)
            + self._embed_episode_spans(report.episode_id)
        )

        with contextlib.suppress(OSError, RuntimeError, ValueError):
            self.persist()

        return report

    def ingest_async(self, session: Session) -> int:
        """Capture episode + immediate raw cells in <1ms; extract in background.

        Returns the captured episode id immediately. Call :meth:`flush` to
        wait for background extraction + embedding to complete.
        """
        transcript = _format_transcript(session)
        ts = to_ms(session.timestamp)
        episode_id = self._store.capture_episode(
            transcript,
            observed_at=ts,
            session_id=_stable_session_id(session.session_id),
        )
        raw_cells = NullExtractor().extract(session)
        placeholder_ids: list[int] = []
        for rc in raw_cells:
            cid = self._store.reconcile(rc)
            if cid:
                placeholder_ids.append(cid)
                if cid not in self._seen_ids:
                    self._seen_ids.add(cid)
                    self._cells_ingested += 1
        self.persist()

        if isinstance(self._extractor, NullExtractor):
            return episode_id

        def _compile_bg() -> None:
            try:
                extracted = self._extractor.extract(session)
            except Exception:  # noqa: BLE001
                self._extract_failures += 1
                return
            if not extracted:
                return
            created: list[tuple[CellInput, int]] = []
            for cell in extracted:
                cell_id = self._store.reconcile(cell)
                if cell_id and cell_id not in self._seen_ids:
                    self._seen_ids.add(cell_id)
                    self._cells_ingested += 1
                    created.append((cell, cell_id))
            # Retire raw placeholder cells once structured extraction succeeded.
            created_ids = {cid for _, cid in created}
            for pid in placeholder_ids:
                if pid not in created_ids:
                    self._store.forget(pid)
            self._embed_and_link(created)
            self._embed_episode_spans(episode_id)
            self.persist()

        with self._bg_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="cm-extract"
                )
            fut = self._executor.submit(_compile_bg)
            self._pending = [f for f in self._pending if not f.done()]
            self._pending.append(fut)
        return episode_id

    def flush(self, timeout: float | None = None) -> None:
        """Wait for all pending background extraction jobs to finish."""
        with self._bg_lock:
            pending = list(self._pending)
        deadline = time.monotonic() + timeout if timeout is not None else None
        for fut in pending:
            rem = None if deadline is None else max(0.0, deadline - time.monotonic())
            fut.result(timeout=rem)
        with self._bg_lock:
            self._pending = [f for f in self._pending if not f.done()]

    def close(self) -> None:
        """Flush pending background extraction jobs, compact journal, release."""
        with self._bg_lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        self.compact()

    # --- read path ----------------------------------------------------------

    def recall(
        self,
        question: str,
        question_date: datetime | None = None,
        *,
        token_budget: int | None = None,
        top_k: int | None = None,
        embed_query: bool = True,
    ) -> RecallReport:
        at = _asof(question_date)
        report = RecallReport()

        t0 = time.perf_counter()
        compiled = self._store.compile(question, at)
        plan = replace(
            compiled,
            candidate_cap=top_k if top_k is not None else compiled.candidate_cap,
            token_budget=(
                token_budget if token_budget is not None else compiled.token_budget
            ),
        )
        report.compile_ms = (time.perf_counter() - t0) * 1000
        report.plan = plan

        query_vec: list[float] | None = None
        if embed_query and self._embedder is not None:
            t0 = time.perf_counter()
            try:
                query_vec = self._embedder.embed([question])[0]
            except Exception:  # noqa: BLE001 - fall back to lexical gracefully
                _LOG.debug(
                    "Query embedding failed; using lexical search", exc_info=True
                )
                query_vec = None
            report.embed_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        report.hits = self._store.search(plan, query_vec)
        raw_spans: list[SpanHit] = []
        is_agg = plan.token_budget >= 1024
        if not isinstance(self._extractor, NullExtractor):
            span_k = 10 if is_agg else min(6, max(3, plan.candidate_cap // 3))
            raw_spans = self._store.search_spans(plan, query_vec, top_k=span_k)
        report.search_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        report.pack = self._store.pack(plan, report.hits)
        if raw_spans:
            report.spans = _select_complementary_spans(
                question,
                raw_spans,
                report.pack,
                max_tokens=640 if is_agg else max(260, plan.token_budget // 2),
                max_spans=8 if is_agg else 4,
            )
        report.pack_ms = (time.perf_counter() - t0) * 1000
        if report.pack.used_fallback:
            self._fallback_count += 1
        return report

    def answer(
        self,
        question: str,
        question_date: datetime | None,
        reader: ReaderClient,
        *,
        token_budget: int | None = None,
        think: bool | None = None,
    ) -> tuple[str, RecallReport]:
        report = self.recall(question, question_date, token_budget=token_budget)
        has_cells = bool(report.pack and report.pack.items)
        has_spans = bool(report.spans)
        if not has_cells and not has_spans:
            return _abstain(question), report
        # Entity-Attributed Grounding: when a direct single-entity query names
        # a non-user subject (e.g. "Bob"), require at least one cell or span to
        # match BOTH that subject AND a non-subject topic stem (or a direct
        # projection hit), rather than confabulating from another person's cell
        # paired with an unrelated cell about the queried person.
        subj = (report.plan.subject_hint or "").strip().lower() if report.plan else ""
        if (
            subj
            and subj != "user"
            and report.plan is not None
            and len(report.plan.entity_seeds) == 1
        ):
            subj_stems = _content_stems(subj)
            topic_stems = _content_stems(question) - subj_stems
            need_topic = bool(topic_stems)

            def _cell_grounded(it) -> bool:
                c = it.cell
                has_subj = (
                    subj in (c.subject or "").lower()
                    or subj in c.text.lower()
                )
                if not has_subj:
                    return False
                if c.projection_hit or not need_topic:
                    return True
                c_stems = _content_stems(
                    f"{c.text} {c.predicate} {c.object}"
                )
                return bool(topic_stems & c_stems)

            def _span_grounded(sp: SpanHit) -> bool:
                has_subj = subj in sp.role.lower() or subj in sp.text.lower()
                if not has_subj:
                    return False
                if not need_topic:
                    return True
                return bool(topic_stems & _content_stems(sp.text))

            cell_matches = any(
                _cell_grounded(it)
                for it in (report.pack.items if report.pack else [])
            )
            span_matches = any(_span_grounded(sp) for sp in report.spans)
            if not cell_matches and not span_matches:
                return _abstain(question), report
        context = format_evidence(
            report.pack,
            spans=report.spans,
            question_date=question_date,
        )
        grounded = bool((report.pack and report.pack.sufficient) or has_spans)
        if not grounded:
            context += (
                "\n\nIMPORTANT: Retrieved evidence may NOT support answering "
                "this question. Unless one of the memories explicitly and "
                "directly states the exact answer, respond that you do not "
                "have enough information."
            )
        lq = question.lower()
        extra_rules = ""
        if "how many" in lq or "number of" in lq:
            extra_rules += (
                "- For counting ('how many') questions, briefly name each "
                "distinct matching item found across the memories/excerpts "
                "and state the exact total number.\n"
            )
        if any(w in lq for w in ("recommend", "suggest", "tips", "advice", "ideas")):
            extra_rules += (
                "- Tailor recommendations or tips directly to the user's "
                "known preferences, tools, or past experiences in the "
                "memories.\n"
            )
        prompt = (
            "You are a helpful assistant with access to long-term memories "
            "and verbatim conversation excerpts. Answer the question using "
            "ONLY the provided evidence below.\n"
            "Rules:\n"
            "- Check WHO each memory or excerpt is about (subject / speaker). "
            "Never attribute a fact, plan, or realization about one person to "
            "a different person.\n"
            "- If the evidence does not explicitly answer the question for the "
            "specific person or topic asked, say clearly that you do not have "
            "enough information.\n"
            "- Use the pre-computed date deltas when answering 'how many "
            "days/weeks/months ago' or event-ordering questions. Answer in the "
            "exact time unit asked (days, weeks, or months). Never invent "
            "dates, durations, or details.\n"
            f"{extra_rules}"
            "- Answer concisely in one to three sentences. No preamble, no "
            "self-talk, no markdown.\n\n"
            f"<memories>\n{context}\n</memories>\n\n"
            f"Question (date: {question_date}): {question}"
        )
        msgs = [{"role": "user", "content": prompt}]
        if getattr(reader, "supports_thinking", False):
            is_counting = any(
                w in lq for w in ("how many", "number of", "total", "all the")
            )
            is_temporal = any(
                w in lq
                for w in (
                    "how many days",
                    "how many weeks",
                    "how many months",
                    "before",
                    "after",
                    "first",
                    "last",
                )
            )
            is_pref = any(
                w in lq for w in ("recommend", "suggest", "tips", "advice", "ideas")
            )
            is_multihop = bool(report.plan and report.plan.relation_mode == 1)
            n_evidence = len(report.pack.items if report.pack else []) + len(
                report.spans
            )
            needs_thinking = (
                is_counting or is_temporal or is_pref or is_multihop or n_evidence >= 4
            )
            # Default CPU mode stays fast (think=False) because ETMC already
            # compiles temporal state, calendar deltas, and evidence
            # deterministically in C++; enable adaptive thinking when opted in
            # via think=True or reader.think_enabled=True.
            use_think = (
                True
                if think is True
                else (
                    False
                    if think is False
                    else (
                        bool(getattr(reader, "think_enabled", False))
                        and needs_thinking
                    )
                )
            )
            answer = reader.complete(
                msgs,
                temperature=0.0,
                think=use_think,
                max_tokens=1024 if use_think else None,
            )
        else:
            answer = reader.complete(msgs, temperature=0.0)
        return answer, report

    def profile(self, question_date: datetime | None = None) -> Profile:
        at = _asof(question_date)
        return self._store.profile(at_time=at)

    def projection(self, subject: str, predicate: str) -> StateProjection | None:
        return self._store.projection(subject, predicate)

    def timeline(self, subject: str, predicate: str) -> list[SearchHit]:
        return self._store.timeline(subject, predicate)

    # --- persistence --------------------------------------------------------

    def save(self, path: str) -> None:
        self._store.save(path)

    def load(self, path: str) -> None:
        """Load a snapshot file into this engine.

        NOTE: this replaces in-memory state but does NOT rebind the journal:
        the next ingest persists the merged state back to the original
        journal path. Use ``save``/explicit paths for snapshots; the journal
        binding only changes by constructing a new engine.
        """
        self._store.load(path)
        self._rebuild_seen_ids()


_SPAN_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "what", "when",
    "where", "which", "who", "how", "why", "does", "did", "was", "were",
    "are", "have", "has", "had", "user", "about", "your", "you", "can",
    "could", "would", "should", "into", "before", "after", "there", "their",
}


def _content_stems(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{2,}", text.lower())
    out: set[str] = set()
    for w in words:
        if w in _SPAN_STOP:
            continue
        out.add(w[:5] if len(w) >= 6 else w)
    return out


def _select_complementary_spans(
    question: str,
    spans: list[SpanHit],
    pack: EvidencePack | None,
    *,
    max_tokens: int = 384,
    max_spans: int = 4,
) -> list[SpanHit]:
    """Select grounded verbatim spans that add detail beyond packed cells.

    Prioritizes distinct ``episode_id``s so multi-session aggregation queries
    surface evidence across sessions rather than crowding one conversation.
    """
    q_stems = _content_stems(question)
    cell_sets = [
        _content_stems(it.cell.text)
        for it in (pack.items if pack else [])
    ]
    # Softly reorder spans to prefer unseen episodes while preserving score order.
    ordered: list[SpanHit] = []
    remaining = list(spans)
    seen_eps: set[int] = set()
    while remaining:
        pick_idx = 0
        for idx, cand in enumerate(remaining):
            if cand.episode_id not in seen_eps:
                pick_idx = idx
                break
        chosen_sp = remaining.pop(pick_idx)
        seen_eps.add(chosen_sp.episode_id)
        ordered.append(chosen_sp)

    chosen: list[SpanHit] = []
    used_tokens = 0
    for sp in ordered:
        s_stems = _content_stems(sp.text)
        if not s_stems:
            continue
        # Grounding check: require stem overlap with the query OR strong
        # dual-channel (BM25 + dense) RRF agreement (>= 0.030).
        q_overlap = len(q_stems & s_stems)
        min_overlap = 2 if len(q_stems) >= 5 else (1 if q_stems else 0)
        if q_overlap < min_overlap and sp.score < 0.030:
            continue
        # Redundancy check: skip spans already covered by an atomic cell.
        redundant = False
        for cs in cell_sets:
            if (
                cs
                and len(cs & s_stems) / max(1, len(cs)) >= 0.85
                and len(s_stems) <= len(cs) + 4
            ):
                redundant = True
                break
        if redundant:
            continue
        est = len(sp.text) // 4 + 8
        if chosen and used_tokens + est > max_tokens:
            continue
        chosen.append(sp)
        cell_sets.append(s_stems)
        used_tokens += est
        if used_tokens >= max_tokens or len(chosen) >= max_spans:
            break
    return chosen


def _fmt_date(ms: int) -> str:
    if ms <= 0:
        return ""
    try:
        return datetime.fromtimestamp(ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")
    except (OSError, OverflowError, ValueError):
        return ""


def _fmt_delta(ms: int, question_date: datetime | None) -> str:
    if ms <= 0 or question_date is None:
        return ""
    try:
        ev_date = datetime.fromtimestamp(ms / 1000.0, tz=UTC).date()
        q_date = (
            question_date.astimezone(UTC).date()
            if question_date.tzinfo is not None
            else question_date.date()
        )
        days = (q_date - ev_date).days
    except (OSError, OverflowError, ValueError):
        return ""
    if days < 0:
        return ""
    if days == 0:
        return "same day"
    if days == 1:
        return "1 day ago"
    if days < 7:
        return f"{days} days ago"
    if days % 7 == 0:
        wks = days // 7
        unit = "week" if wks == 1 else "weeks"
        parts = f"{wks} {unit}"
    else:
        wks = max(1, round(days / 7))
        unit = "week" if wks == 1 else "weeks"
        parts = f"~{wks} {unit}"
    if days >= 45:
        mos = max(1, round(days / 30))
        munit = "month" if mos == 1 else "months"
        parts += f", ~{mos} {munit}"
    return f"{days} days ({parts} ago)"


def format_evidence(
    pack: EvidencePack | None,
    *,
    spans: list[SpanHit] | None = None,
    question_date: datetime | None = None,
) -> str:
    """Token-optimized evidence block with stable IDs, status, dates, and deltas."""
    lines: list[str] = []
    if pack and pack.items:
        for item in pack.items:
            c = item.cell
            status = _status_label(c.status)
            date_parts: list[str] = []
            vf = _fmt_date(c.valid_from)
            if vf:
                delta = _fmt_delta(c.valid_from, question_date)
                date_parts.append(f"{vf} ({delta})" if delta else vf)
            if 0 < c.valid_until < _FINITE_UNTIL_MAX:
                vu = _fmt_date(c.valid_until)
                if vu:
                    date_parts.append(f"until {vu}")
            header = f"M{c.cell_id} | {status} | {c.subject}/{c.predicate}"
            if date_parts:
                header += f" | {' '.join(date_parts)}"
            lines.append(f"[{header}]")
            lines.append(c.text)
    if spans:
        if lines:
            lines.append("")
        lines.append("[verbatim excerpts]")
        for sp in spans:
            sd = _fmt_date(sp.observed_at)
            delta = _fmt_delta(sp.observed_at, question_date)
            d_str = f"{sd} ({delta})" if (sd and delta) else sd
            hdr = f"E{sp.span_id} | {sp.role}"
            if d_str:
                hdr += f" | {d_str}"
            lines.append(f"[{hdr}]")
            lines.append(sp.text)
    return "\n".join(lines)


def _abstain(question: str) -> str:
    return (
        "I don't have enough information in memory to answer this question. "
        f"The memories I have do not cover: {question}"
    )


def _status_label(status: int) -> str:
    return {
        0: "current",
        1: "superseded",
        2: "expired",
        3: "forgotten",
        4: "disputed",
    }.get(status, "unknown")


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _stable_session_id(session_id: str) -> int:
    # deterministic session id for grouping episodes
    return sum(ord(ch) for ch in session_id) % (2**63)
