"""Memory engine - ETMC orchestration.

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
from .extractor import Extractor, NullExtractor, resolve_relative_dates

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
    """Question observation visibility horizon in epoch ms; ``None`` means now.

    When an explicit ``question_date`` is provided, round up to the end of
    that calendar day (``23:59:59.999``) so same-day sessions with timezone or
    clock offsets are never hidden as "in the future" while preserving exact
    day-level bi-temporal point-in-time queries (e.g. ``2024-06-01`` still
    strictly precedes ``2024-07-01``). Exact ``question_date`` is still used
    for calendar delta formatting in :func:`format_evidence`.
    """
    if question_date is None:
        return 0  # C++ Store::compile / profile use now_ms() directly (zero clock skew)
    eod = question_date.replace(hour=23, minute=59, second=59, microsecond=999000)
    return to_ms(eod)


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
        """Batch-embed high-signal verbatim EpisodeSpans.

        Every span (100% of user and assistant text) is always indexed in C++
        stemmed ``span_bm25_`` in microseconds. For dense embedding on CPU-only
        hosts, embed all user / named-speaker spans plus concise or structured
        assistant spans (tables, schedules, numeric/technical lines), skipping
        multi-paragraph generic assistant essay prose that wastes ~80% of CPU
        embed time and adds cosine noise on long-horizon haystacks.
        """
        if (
            self._embedder is None
            or episode_id <= 0
            or isinstance(self._extractor, NullExtractor)
        ):
            return 0.0
        spans = self._store.episode_spans(episode_id)
        if not spans:
            return 0.0
        selected: list[SpanHit] = []
        for sp in spans:
            rl = sp.role.lower()
            if (
                rl not in ("assistant", "system")
                or len(sp.text) <= 240
                or "|" in sp.text
                or "\t" in sp.text
            ):
                selected.append(sp)
        if not selected:
            return 0.0
        t0 = time.perf_counter()
        try:
            for i in range(0, len(selected), 32):
                batch = selected[i : i + 32]
                vecs = self._embedder.embed([s.text for s in batch])
                for sp, vec in zip(batch, vecs, strict=True):
                    self._store.add_span_embedding(sp.span_id, vec)
        except Exception:  # noqa: BLE001
            _LOG.debug("Span embedding failed; keeping BM25 spans", exc_info=True)
        return (time.perf_counter() - t0) * 1000

    def _same_subject(self, cell_id: int, subject: str) -> bool:
        target = subject.strip().lower()
        c = self._store.get_cell(cell_id)
        return c is not None and c.subject.strip().lower() == target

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
        extra_queries: list[str] | None = None,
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

        # Zero-LLM multi-facet decomposition for comparison / dual-event queries
        # ("Which happened first, X or Y?", "How many days between A and B?"),
        # plus any caller-supplied reflective follow-up queries.
        facets = _decompose_query_facets(question)
        if extra_queries:
            for eq in extra_queries:
                eqs = eq.strip()
                if eqs and eqs.lower() != question.lower() and eqs not in facets:
                    facets.append(eqs)
        facets = facets[:4]

        query_vec: list[float] | None = None
        facet_vecs: list[list[float] | None] = [None] * len(facets)
        if embed_query and self._embedder is not None:
            t0 = time.perf_counter()
            try:
                all_vecs = self._embedder.embed([question, *facets])
                query_vec = all_vecs[0]
                facet_vecs = list(all_vecs[1:])
            except Exception:  # noqa: BLE001 - fall back to lexical gracefully
                _LOG.debug(
                    "Query embedding failed; using lexical search", exc_info=True
                )
                query_vec = None
                facet_vecs = [None] * len(facets)
            report.embed_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        main_hits = self._store.search(plan, query_vec)
        is_agg = plan.token_budget >= 1024
        use_spans = not isinstance(self._extractor, NullExtractor)
        span_k = 14 if is_agg else min(8, max(4, plan.candidate_cap // 2))
        main_spans = (
            self._store.search_spans(plan, query_vec, top_k=span_k)
            if use_spans
            else []
        )

        if facets:
            facet_hits_lists: list[list[SearchHit]] = [main_hits]
            facet_span_lists: list[list[SpanHit]] = [main_spans]
            for fq, fvec in zip(facets, facet_vecs, strict=True):
                fplan = self._store.compile(fq, at)
                fplan = replace(
                    fplan,
                    candidate_cap=max(12, plan.candidate_cap // 2),
                    token_budget=plan.token_budget,
                    time_mode=plan.time_mode
                    if plan.time_mode in (0, 1)
                    else fplan.time_mode,
                    time_end=plan.time_end,
                )
                facet_hits_lists.append(self._store.search(fplan, fvec))
                if use_spans:
                    facet_span_lists.append(
                        self._store.search_spans(fplan, fvec, top_k=max(4, span_k // 2))
                    )
            report.hits = _merge_facet_hits(
                facet_hits_lists, limit=max(plan.candidate_cap, 24)
            )
            raw_spans = _merge_facet_spans(facet_span_lists, limit=max(span_k, 12))
        else:
            report.hits = main_hits
            raw_spans = main_spans
        report.search_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        report.pack = self._store.pack(plan, report.hits)
        if raw_spans:
            combined_q = " ".join([question, *facets]) if facets else question
            report.spans = _select_complementary_spans(
                combined_q,
                raw_spans,
                report.pack,
                max_tokens=1200 if is_agg else max(560, plan.token_budget // 2),
                max_spans=12 if is_agg else 6,
                prefer_diverse_episodes=is_agg,
            )
            # Bidirectional adjacent-span context stitching:
            # 1) If a top span begins with an anaphoric reference, include its
            #    immediate preceding span in the same episode.
            # 2) If a top span ends with a question or its immediate following
            #    span starts with a pronoun (dialogue Q->A adjacency pair),
            #    include that following span.
            max_stitched_total = 12 if is_agg else 8
            if report.spans and len(report.spans) < max_stitched_total:
                stitched: list[SpanHit] = []
                seen_sids = {sp.span_id for sp in report.spans}
                for sp in report.spans[:3]:
                    if len(report.spans) + len(stitched) >= max_stitched_total:
                        break
                    wants_prev = bool(_LEADING_PRONOUN_RE.search(sp.text))
                    wants_next = sp.text.rstrip().endswith("?")
                    nbs = self._store.neighbor_spans(sp.span_id, radius=1)
                    if wants_prev:
                        for nb in nbs:
                            if (
                                nb.span_id < sp.span_id
                                and nb.span_id not in seen_sids
                                and nb.role.lower() == sp.role.lower()
                            ):
                                stitched.append(nb)
                                seen_sids.add(nb.span_id)
                                break
                    for nb in nbs:
                        if (
                            nb.span_id > sp.span_id
                            and nb.span_id not in seen_sids
                            and (
                                wants_next
                                or _LEADING_PRONOUN_RE.search(nb.text)
                            )
                        ):
                            stitched.append(nb)
                            seen_sids.add(nb.span_id)
                            break
                if stitched:
                    report.spans = [*report.spans, *stitched]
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
        reflect: bool = False,
    ) -> tuple[str, RecallReport]:
        report = self.recall(question, question_date, token_budget=token_budget)

        # Optional 1-step reflective query expansion (Frontier mode; default
        # reflect=False keeps the read path 100% LLM-free & sub-millisecond).
        if reflect:
            lq_ref = question.lower()
            is_complex = (
                (report.plan is not None and (
                    report.plan.token_budget >= 896
                    or report.plan.relation_mode != 0
                ))
                or not report.sufficient
                or any(
                    w in lq_ref
                    for w in (
                        "how many", "recommend", "suggest", "tips", "advice",
                        "first", "before", "after", "between", "most", "least",
                        "compare", "all ", "every", "total", "longest",
                    )
                )
            )
            if is_complex:
                preview = format_evidence(
                    report.pack, spans=report.spans, question_date=question_date
                )
                extra_qs = _generate_reflective_queries(
                    question, preview, reader
                )
                if extra_qs:
                    report = self.recall(
                        question,
                        question_date,
                        token_budget=max(token_budget or 0, 1400),
                        extra_queries=extra_qs,
                    )

        has_cells = bool(report.pack and report.pack.items)
        has_spans = bool(report.spans)
        if not has_cells and not has_spans:
            return _abstain(question), report
        # Entity-Attributed Grounding: when a direct single-entity query names
        # a non-user subject (e.g. "Bob"), require at least one cell or span to
        # match BOTH that subject AND a non-subject topic stem (or strong dense
        # semantic agreement when embeddings are active, or inferential query),
        # rather than confabulating from another person's cell paired with an
        # unrelated cell about the queried person.
        subj = (report.plan.subject_hint or "").strip().lower() if report.plan else ""
        lq_g = question.lower()
        is_inferential = any(
            w in lq_g
            for w in (
                "likely", "would ", "might ", "could ", "political",
                "personality", "considered ", "pursue ",
            )
        )
        if (
            subj
            and subj != "user"
            and not is_inferential
            and report.plan is not None
            and len(report.plan.entity_seeds) == 1
        ):
            subj_stems = _content_stems(subj)
            topic_stems = _content_stems(question) - subj_stems
            need_topic = bool(topic_stems)
            has_dense = self._embedder is not None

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
                if topic_stems & c_stems:
                    return True
                return has_dense and c.score >= 0.055

            def _span_grounded(sp: SpanHit) -> bool:
                has_subj = subj in sp.role.lower() or subj in sp.text.lower()
                if not has_subj:
                    return False
                if not need_topic:
                    return True
                if topic_stems & _content_stems(sp.text):
                    return True
                return has_dense and sp.score >= 0.055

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
        lq = question.lower()
        is_rec = any(
            w in lq
            for w in (
                "recommend", "recommendations", "suggest", "suggestions",
                "tips", "advice", "ideas", "resources", "what should i",
                "what to ", "any good ",
            )
        )
        grounded = bool((report.pack and report.pack.sufficient) or has_spans)
        if not grounded and not is_rec:
            context += (
                "\n\nIMPORTANT: Retrieved evidence may NOT support answering "
                "this question. Unless one of the memories explicitly and "
                "directly states the exact answer, respond that you do not "
                "have enough information."
            )
        extra_rules = ""
        if any(
            w in lq
            for w in (
                "how many", "number of", "total", "the most", "the least",
                "highest", "lowest", "all the",
            )
        ):
            extra_rules += (
                "- For counting or aggregation questions, briefly list each "
                "distinct matching item/event with its date, deduplicate "
                "repeated mentions of the exact same item across sessions, "
                "and state the exact total or winner.\n"
            )
        if is_inferential:
            extra_rules += (
                "- For hypothetical or likelihood questions ('would X likely...'), "
                "make a concise grounded inference ('Likely yes' or 'Likely no' "
                "with brief reasoning from the person's stated values, goals, "
                "and background in memory) rather than refusing to infer.\n"
            )
        if is_rec:
            prompt = (
                "You are a helpful personalized assistant with access to the "
                "user's long-term memories and past conversation excerpts.\n"
                "Rules:\n"
                "- Use the user's known preferences, tools, past experiences, "
                "projects, and constraints from the memories below to give "
                "specific, tailored recommendations or tips.\n"
                "- Explicitly reference and build upon the user's specific "
                "preferences/background from the memories (e.g., their tools, "
                "favorite styles, past successes, or schedule constraints) "
                "and avoid generic or conflicting suggestions.\n"
                "- Only say you do not have enough information if the memories "
                "contain nothing relevant to the user's preferences or topic.\n"
                "- Answer concisely in 2 to 4 concrete sentences. No preamble "
                "or markdown headings.\n\n"
                f"<memories>\n{context}\n</memories>\n\n"
                f"Question (date: {question_date}): {question}"
            )
        else:
            prompt = (
                "You are a helpful assistant with access to long-term memories "
                "and verbatim conversation excerpts. Answer the question using "
                "ONLY the provided evidence below.\n"
                "Rules:\n"
                "- Check WHO each memory or excerpt is about (subject / speaker). "
                "Never attribute a fact, item, plan, or realization about one "
                "person to a different person - if it belongs to someone else or "
                "was never mentioned for the person asked, say clearly that you "
                "do not have enough information.\n"
                "- If multiple memories give different values for an evolving "
                "fact (e.g., location, job, personal best, shop), prefer the "
                "most recent [current] dated memory unless the question asks "
                "about the past.\n"
                "- If the evidence does not explicitly answer the question for the "
                "specific person or topic asked, say clearly that you do not have "
                "enough information.\n"
                "- For 'When...' questions, state the resolved concrete calendar "
                "date, month, or year (use the [resolved: ...] date hints rather "
                "than repeating 'yesterday' or 'last year'). For 'how many "
                "days/weeks/months' questions, use the pre-computed date deltas "
                "in the exact time unit asked. Never invent dates or details.\n"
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
            is_multihop = bool(report.plan and report.plan.relation_mode == 1)
            n_evidence = len(report.pack.items if report.pack else []) + len(
                report.spans
            )
            needs_thinking = (
                is_counting or is_temporal or is_rec or is_multihop or n_evidence >= 4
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


def _stem_word(w: str) -> str:
    if len(w) < 4 or not w.isalpha():
        return w
    s = w
    if len(s) >= 5 and s.endswith("ies"):
        s = s[:-3] + "i"
    elif len(s) >= 5 and (
        s.endswith(("ches", "shes", "xes", "zes", "sses"))
    ):
        s = s[:-2]
    elif len(s) >= 4 and s.endswith("s") and not s.endswith(("ss", "us", "is")):
        s = s[:-1]
    if len(s) >= 6 and s.endswith("ing"):
        s = s[:-3]
    elif len(s) >= 5 and s.endswith("ed"):
        s = s[:-2]
    if len(s) >= 6 and s.endswith("ly"):
        s = s[:-2]
    if len(s) >= 4 and s.endswith("e"):
        s = s[:-1]
    return s


def _content_stems(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{2,}", text.lower())
    out: set[str] = set()
    for w in words:
        if w in _SPAN_STOP:
            continue
        out.add(_stem_word(w))
    return out


_LEADING_PRONOUN_RE = re.compile(
    r"^(?:[A-Z][a-zA-Z0-9_-]{1,20}:\s+)?"
    r"(?:it|its|it's|that|that's|this|they|they're|them|their|he|she|him|her|"
    r"(?:i|we)\s+\w+(?:\s+\w+)?\s+(?:it|them|that|this))\b",
    re.IGNORECASE,
)

_COMPARISON_MARKERS = (
    "which ", "first", "before", "after", "between", "both", "compare",
    "difference", "earlier", "later", "more ", "less ", "faster", "slower",
    "longer", "shorter", "older", "newer",
)


def _decompose_query_facets(question: str) -> list[str]:
    """Deterministically decompose comparison / dual-event queries into facets.

    Examples:
    - "Which trip did I take first, the one to Europe with family or the solo
       trip to Thailand?" -> ["trip Europe with family", "solo trip to Thailand"]
    - "How many days passed between buying the laptop and the conference?"
       -> ["buying the laptop", "the conference"]
    """
    q = question.strip().rstrip("?!.")
    lq = q.lower()
    if not any(m in lq for m in _COMPARISON_MARKERS):
        return []

    facets: list[str] = []
    # Pattern 1: "between <A> and <B>"
    m_bet = re.search(r"\bbetween\s+(.{4,80}?)\s+and\s+(.{4,80})$", q, re.IGNORECASE)
    if m_bet:
        a, b = m_bet.group(1).strip(), m_bet.group(2).strip()
        if len(_content_stems(a)) >= 1 and len(_content_stems(b)) >= 1:
            return [a, b]

    # Pattern 2: "<prefix>, <A> or <B>" or "... <A> or <B>"
    m_or = re.search(
        r"(?:,|first|earlier|later|before|after|prefer)\s+(.{4,90}?)\s+or\s+(.{4,90})$",
        q,
        re.IGNORECASE,
    )
    if m_or:
        a, b = m_or.group(1).strip(" ,"), m_or.group(2).strip(" ,")
        if len(_content_stems(a)) >= 1 and len(_content_stems(b)) >= 1:
            # Carry the shared noun topic (e.g. "trip") if one side omitted it.
            prefix = q[: m_or.start()].strip()
            topic_words = [
                w for w in re.findall(r"[a-zA-Z0-9]+", prefix)
                if len(w) >= 4
                and w.lower() not in _SPAN_STOP
                and w.lower() not in (
                    "which", "first", "earlier", "later", "take", "happened"
                )
            ][:2]
            pfx = " ".join(topic_words)
            if pfx:
                if pfx.lower() not in a.lower():
                    a = f"{pfx} {a}"
                if pfx.lower() not in b.lower():
                    b = f"{pfx} {b}"
            facets = [a, b]
    return facets


def _merge_facet_hits(
    lists: list[list[SearchHit]], *, limit: int
) -> list[SearchHit]:
    """Round-robin merge across main + facet results preserving every facet."""
    seen: set[int] = set()
    merged: list[SearchHit] = []
    max_len = max((len(lst) for lst in lists), default=0)
    for idx in range(max_len):
        for lst in lists:
            if idx >= len(lst):
                continue
            h = lst[idx]
            if h.cell_id not in seen:
                seen.add(h.cell_id)
                merged.append(h)
                if len(merged) >= limit:
                    return merged
    return merged


def _merge_facet_spans(
    lists: list[list[SpanHit]], *, limit: int
) -> list[SpanHit]:
    seen: set[int] = set()
    merged: list[SpanHit] = []
    max_len = max((len(lst) for lst in lists), default=0)
    for idx in range(max_len):
        for lst in lists:
            if idx >= len(lst):
                continue
            sp = lst[idx]
            if sp.span_id not in seen:
                seen.add(sp.span_id)
                merged.append(sp)
                if len(merged) >= limit:
                    return merged
    return merged


def _generate_reflective_queries(
    question: str, current_evidence: str, reader: ReaderClient
) -> list[str]:
    """One-shot reflective query expansion for complex multi-session queries."""
    prompt = (
        "You are a memory retrieval planner. Given a user question and the "
        "initial retrieved memory snippet, output 2 to 3 short, targeted "
        "keyword search queries (one per line, no numbering or commentary) "
        "to find any MISSING facts, synonyms, related entities, or additional "
        "sessions needed to answer completely. If the evidence is already "
        "clearly complete, output NONE.\n\n"
        f"Question: {question}\n\n"
        f"Initial evidence:\n{current_evidence[:1800]}\n\n"
        "Follow-up search queries (or NONE):"
    )
    try:
        raw = reader.complete(
            [{"role": "user", "content": prompt}], temperature=0.0
        ).strip()
    except Exception:  # noqa: BLE001
        return []
    if not raw or raw.upper().startswith("NONE"):
        return []
    out: list[str] = []
    for line in raw.splitlines():
        s = re.sub(r"^[\s\-*0-9.)]+", "", line).strip().strip("\"'")
        if len(s) >= 4 and s.upper() != "NONE":
            out.append(s[:120])
        if len(out) >= 3:
            break
    return out


def _select_complementary_spans(
    question: str,
    spans: list[SpanHit],
    pack: EvidencePack | None,
    *,
    max_tokens: int = 384,
    max_spans: int = 4,
    prefer_diverse_episodes: bool = False,
) -> list[SpanHit]:
    """Select grounded verbatim spans that add detail beyond packed cells.

    For multi-session aggregation queries (``prefer_diverse_episodes=True``),
    softly interleave distinct ``episode_id``s after locking the top 2 highest-
    scoring spans. For single-session queries, preserve C++ MMR score order so
    consecutive high-scoring spans from the winning episode are never demoted
    below distractor sessions.
    """
    q_stems = _content_stems(question)
    cell_sets = [
        _content_stems(it.cell.text)
        for it in (pack.items if pack else [])
    ]
    if prefer_diverse_episodes and len(spans) > 2:
        ordered: list[SpanHit] = list(spans[:2])
        remaining = list(spans[2:])
        seen_eps: set[int] = {sp.episode_id for sp in ordered}
        while remaining:
            pick_idx = 0
            for idx, cand in enumerate(remaining):
                if cand.episode_id not in seen_eps:
                    pick_idx = idx
                    break
            chosen_sp = remaining.pop(pick_idx)
            seen_eps.add(chosen_sp.episode_id)
            ordered.append(chosen_sp)
    else:
        ordered = list(spans)

    chosen: list[SpanHit] = []
    used_tokens = 0
    for sp in ordered:
        s_stems = _content_stems(sp.text)
        if not s_stems:
            continue
        # Grounding check: allow stem overlap OR calibrated score-aware dense
        # semantic agreement (prevents discarding semantic paraphrases like
        # "bake" <-> "lemon poppyseed cake" or "evening" <-> "9:30 pm").
        q_overlap = len(q_stems & s_stems)
        min_overlap = 2 if len(q_stems) >= 6 else (1 if q_stems else 0)
        if q_overlap < min_overlap and sp.score < 0.025:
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


def _ms_to_dt(ms: int) -> datetime | None:
    if ms <= 0:
        return None
    try:
        return datetime.fromtimestamp(ms / 1000.0, tz=UTC).replace(tzinfo=None)
    except (OSError, OverflowError, ValueError):
        return None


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
    """Token-optimized evidence block with stable IDs, status, dates, deltas,
    and deterministically resolved relative dates."""
    lines: list[str] = []
    if pack and pack.items:
        for item in pack.items:
            c = item.cell
            status = _status_label(c.status)
            date_parts: list[str] = []
            vf = _fmt_date(c.valid_from)
            obs = _fmt_date(c.observed_at)
            if vf:
                delta = _fmt_delta(c.valid_from, question_date)
                date_parts.append(f"{vf} ({delta})" if delta else vf)
            if obs and obs != vf:
                obs_delta = _fmt_delta(c.observed_at, question_date)
                date_parts.append(
                    f"session {obs} ({obs_delta})" if obs_delta else f"session {obs}"
                )
            if 0 < c.valid_until < _FINITE_UNTIL_MAX:
                vu = _fmt_date(c.valid_until)
                if vu:
                    date_parts.append(f"until {vu}")
            ref_dt = _ms_to_dt(c.observed_at or c.valid_from)
            rel_notes = resolve_relative_dates(c.text, ref_dt) if ref_dt else []
            if rel_notes:
                date_parts.append("resolved: " + "; ".join(rel_notes))
            header = f"M{c.cell_id} | {status} | {c.subject}/{c.predicate}"
            if date_parts:
                header += f" | {' | '.join(date_parts)}"
            lines.append(f"[{header}]")
            lines.append(c.text)
    if spans:
        if lines:
            lines.append("")
        lines.append("[verbatim excerpts]")
        for sp in spans:
            sd = _fmt_date(sp.observed_at)
            delta = _fmt_delta(sp.observed_at, question_date)
            parts: list[str] = []
            if sd:
                parts.append(f"{sd} ({delta})" if delta else sd)
            ref_dt = _ms_to_dt(sp.observed_at)
            rel_notes = resolve_relative_dates(sp.text, ref_dt) if ref_dt else []
            if rel_notes:
                parts.append("resolved: " + "; ".join(rel_notes))
            hdr = f"E{sp.span_id} | {sp.role}"
            if parts:
                hdr += f" | {' | '.join(parts)}"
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
