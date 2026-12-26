# ETMC v5 Architecture - Frontier Accuracy at Bare-Metal Edge CPU Speeds

**Status:** Active production architecture (`v0.5.0`)
**Supersedes:** ETMC v4 (`docs/architecture/edge-ai-cpu-sota.md`)
**Core files:** `core/include/cmcore/{index,store}.hpp`, `core/src/{index,store}.cpp`, `core/python/bindings.cpp`, `contextmemory/engine/{edge_extractor,extractor,memory}.py`

---

## 1. Design Thesis

Memory layers in 2026 split into two incompatible camps:

1. **Cloud-heavy LLM pipelines** (Mem0, Supermemory, EverMemOS, Hindsight, Observational Memory) that burn 10–100+ LLM calls on ingestion or read-time reflection - accurate on frontier backbones, but slow (minutes to ingest a few sessions on local hardware), opaque, and infeasible on edge CPUs.
2. **Naive chunk RAG** (`hybrid-rag`) that is fast, but fragments multi-session updates, overwrites or misses temporal evolution, drowns real facts in conversational chatter, and lacks abstention discipline.

**ETMC v5** (*Episodic-Temporal Memory Core v5*) closes both gaps with a single zero-dependency C++20 engine plus deterministic linguistic compilation:

- **Zero-LLM write path (`EdgeExtractor` v5)** compiles sessions into bi-temporal `MemoryCell`s, canonical `StateProjection` chains, typed graph edges, and lossless verbatim `EpisodeSpan`s in microseconds.
- **Zero-LLM default read path** fuses **6 retrieval channels** (Stemmed BM25, 4×-unrolled AVX2/NEON SQ8 Int8 SIMD cosine, IDF-gated Entity Adjacency, Bi-Temporal State Projections, Soft Tags, and a Temporal-Proximity Window Index) with score-aware calibration, query-stem coverage, bigram proximity, and MMR diversity packing - in **`0.34 ms` p50 at 10K cells** and **`2.51 ms` p50 at 50K cells / 100K entries** on a single CPU core.
- **Opt-in 1-step reflective recall (`FrontierMemorySystem` / `reflect=True`)** lets frontier readers issue one bounded follow-up recall query when initial evidence is partial on complex multi-session synthesis, without changing the zero-LLM storage core.

---

## 2. Bare-Metal C++20 Speed Breakthroughs

### 2.1 4×-Unrolled AVX2 SQ8 SIMD + Zero-Hash Streaming Top-K

ETMC v4's `VectorIndex::score()` allocated a temporary `std::unordered_map` and hashed every `uint64_t` cell ID during full scans (`11.29 ms` p50 at 50K cells). ETMC v5 eliminates every per-query hash lookup on the hot path:

- **Contiguous linear scan + `min-heap` top-K (`VectorIndex::top_k` / `top_k_excluding`):** Scans dense quantized slots sequentially with `_mm_prefetch` software prefetching and maintains a bounded `O(k)` min-heap, eliminating both `O(N)` hash insertions and `O(N log N)` full sorting.
- **Active-store fast path (`all_active_fast`):** Tracks `inactive_cell_ids_` (`Superseded`, `Forgotten`, `Disputed`), `min_finite_valid_until_`, and `max_observed_` in `Store`. When `at >= max_observed_` and no temporal window filter restricts candidates, `search()` streams directly over `vectors_` using `top_k_excluding(inactive_cell_ids_)` with zero candidate-vector allocation.
- **4×-unrolled AVX2 SQ8 dot product (`core/src/index.cpp`):** Processes 32 int8 dimensions per iteration across 4 independent `__m256` FMA accumulators to saturate dual FMA pipelines and hide latency.
- **Measured result (`benchmarks/results/edge_cpu_v5.json`, Ryzen 7 5700G, 768d):**
  - 10,000 cells (20,000 entries): **`0.340 ms` p50** (down from `1.343 ms` in v4 - **3.95× faster**).
  - 50,000 cells (100,000 entries): **`2.514 ms` p50** (`p95 2.695 ms`, down from `11.29 ms` in v4 - **4.49× faster**, and **8.11× faster** than v3 `20.38 ms`).
  - SQ8 fidelity: `rms_cos_err = 0.000393`, `Recall@10 = 0.990`, **`3.82×` RAM compression** (`38.34 MB` vs `146.48 MB` float32 at 50K cells).
  - Incremental WAL (`save_incremental()`): **`0.011 ms` p50** at 10K cells (**`3,641×`** faster than full atomic save).

---

## 3. Retrieval & Memory Semantics Breakthroughs

### 3.1 Functional vs. Multi-Valued Predicate Semantics

Prior versions superseded *every* prior cell sharing `(subject, predicate)`. That broke multi-valued slots (`fact`, `preference`, `possession`, `plan`, `hobby`, `event`, `pet`, `education`, `health`, `relationship`, `schedule`), silently hiding earlier preferences or purchases behind the latest one.

ETMC v5 partitions predicates explicitly (`is_multi_valued_predicate()` in `core/src/store.cpp`):

- **Functional single-valued slots** (`name`, `location`, `employer`, `job_title`, `personal_best`, `service:*`, `current_*`, or explicit `object="none"` expiry): strict bi-temporal superseding (`valid_until = new.valid_from`, `status = Superseded`, `Updates` edge, SleepGate stale-span suppression, `O(1)` `StateProjection` head).
- **Multi-valued accumulative predicates**: all distinct memories remain `Active` and linked via same-session `Extends` edges; projections never override lexical/dense ranking for multi-valued buckets.
- **Dynamic functional projection discovery:** `compile()` matches query stems against existing functional projections in the container (e.g., `personal_best`, `service:*`) instead of a hardcoded predicate table.

### 3.2 Six-Channel Hybrid Retrieval + IDF Hub-Entity Gating

ETMC v5 fuses up to six orthogonal channels via RRF plus score-aware magnitude calibration (`dense cosine`, normalized `BM25`, `query-stem coverage`, and `adjacent bigram proximity`):

| # | Channel | Role | ETMC v5 Upgrade |
|---|---|---|---|
| 1 | Stemmed Dual-Token BM25 | Exact + morphological lexical recall | Always emits `"\x01" + stem` for `len >= 3` so base forms (`prefer`, `album`, `bake`) match inflected forms (`prefers`, `albums`, `baking`) |
| 2 | SQ8 Int8 SIMD Cosine | Semantic & paraphrase recall | 4×-unrolled AVX2 streaming top-K, `3.82×` smaller RAM |
| 3 | **IDF-Gated Entity Adjacency** | Rare-entity recall without hub flooding | Entities with `degree <= 25` seed RRF directly; dialogue-participant hubs (`degree > 25`, e.g., speaker names with 200+ turns) contribute only a `+0.008` tiebreak on already-matched candidates |
| 4 | Bi-Temporal State Projections | Point-in-time & current-state truth | Functional-only; smart past-tense `"was"` only switches to `Historical` when anchored to a superseded entity (`"at Acme"`) |
| 5 | Soft Tag Boost | Structured domain hints | Normalized before indexing |
| 6 | **Temporal-Proximity Window Index** | Relative & calendar-range recall | Resolves calendar weekdays (`last Saturday`), word-number deltas (`a couple of days ago`, `four weeks ago`), and bare months (`in February`); flat `1.0` inside `[time_start, time_end]` with smooth decay outside and per-session diversity cap (`<= 4` slots/session); decouples observation visibility (`query_at`) from event interval |

### 3.3 Informational-Density Guard & Verbatim Span Fidelity

Two subtle failure modes appear in long multi-speaker dialogues and 50-session LLM haystacks:

1. **Short phatic BM25/cosine traps:** In both BM25 (`b = 0.75` length norm) and bi-encoders (`bge-base-en-v1.5`), tiny greeting turns like `"Melanie: Hey, Caroline!"` receive artificially high scores whenever the query mentions `"Caroline"`. ETMC v5 fixes this at both layers:
   - **Write path (`EdgeExtractor` v5):** Drops phatic greetings/acknowledgments (`_is_phatic_chatter`), attaches bracketed media annotations (`[shared photo: ...]`) to their governing sentence, and coalesces adjacent non-functional sentences within the same turn (`<= 360` chars) while preserving functional slots strictly atomic. On LoCoMo convo 0, this cut cell bloat **`2.57×`** (`937 → 365`) and lifted all-evidence recall by **`+13.7 pts`**.
   - **Read path (`Store::search_spans`):** Dampens spans (`×0.25`) that have `<= 4` non-speaker content tokens, zero digits, and zero non-speaker query-stem overlap.
2. **Verbatim assistant span safety & calibration:**
   - UTF-8 continuation-byte boundary stepping in `chunk_and_index_episode()` guarantees oversized spaceless lines never bisect multi-byte characters.
   - Prose headings (`Instructions:`, `Note:`, `Summary:`) are guarded from being misparsed as named speakers, and speaker role switches cleanly flush span boundaries.
   - High-signal selective span embedding embeds all user/named-speaker spans, tables, and concise (`<= 240` char) assistant spans while keeping 100% of verbose assistant prose in C++ `span_bm25_`, with missing-dense-channel normalization (`×1.65`) and assistant-directed boosting (`"you recommended"`, `"you mentioned"`).

---

## 4. Python Orchestration & Grounded Answering

- **End-of-day query visibility (`_asof`):** Rounds date-only or same-day `question_date` to `23:59:59.999` so sessions recorded earlier on the same calendar day are never hidden by HH:MM clock skew.
- **Deterministic multi-facet query decomposition (`_decompose_query_facets`):** Splits comparison (`"X or Y"`), dual-entity, and multi-aspect questions into sub-queries merged before packing.
- **Bidirectional adjacent-span stitching (`neighbor_spans`):** Stitches immediate preceding spans for anaphoric openers AND immediate following spans for question→answer adjacency pairs.
- **Inline calendar resolution (`resolve_relative_dates`):** Annotates relative temporal phrases (`yesterday`, `last Saturday`, `two weeks ago`, `last year`, `next month`) inline against each memory's exact session date inside `format_evidence()`, alongside unit-aligned deltas to `question_date`.
- **Calibrated Entity-Attributed Grounding + Task-Aware Prompting:** Separates grounded personalized recommendations, counting/deduplication, hypothetical inference, strict multi-speaker attribution, and honest abstention when evidence is missing.
- **Optional 1-step reflective recall (`reflect=True`):** Available on `MemoryClient.ask(..., reflect=True)` and `FrontierMemorySystem` when paired with strong frontier readers.

---

## 5. Verification

- **C++20 core:** 26 tests, 150 checks, 0 failures, 0 warnings - clean under both Release and **ASan + UBSan**.
- **Python suite:** 154 tests (`pytest`) + `ruff` lint clean, zero new runtime dependencies (`httpx`, `textual` only).
- **Evidence report:** [`reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md`](../../reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md).
