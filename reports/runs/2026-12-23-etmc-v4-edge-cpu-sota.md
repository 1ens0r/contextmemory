# Run Report — ETMC v4: Edge AI CPU-Only SOTA (2026-12-23)

Full architecture writeup: [`docs/architecture/edge-ai-cpu-sota.md`](../../docs/architecture/edge-ai-cpu-sota.md)

## Objective

Make ContextMemory **SOTA for Edge AI CPU-only applications**:
- Cut vector RAM & flash footprint ~4× without sacrificing recall or accuracy.
- Replace full-file journal rewrites on every turn with `O(Δ)` incremental WAL appends.
- Eliminate the 54–82 minute CPU LLM extraction bottleneck via zero-LLM deterministic bi-temporal compilation (`EdgeExtractor`).
- Benchmark the latest small edge models — including **Google DeepMind `gemma4:e2b`** (on user-space Ollama `v0.40.25`), **`qwen3.5:4b`**, **`qwen3.5:2b`**, and **`qwen2.5:1.5b`** — against controlled `hybrid-rag` ablations, ETMC v3 (7B extractor), `full-history`, and self-hosted Supermemory under the exact same strict `qwen2.5:7b` judge.

## Key Engineering Changes (ETMC v3 → ETMC v4)

1. **C++20 Symmetric Per-Vector Int8 SQ8 + Multi-Arch SIMD (`core/include/cmcore/index.hpp`, `core/src/index.cpp`):**
   - Replaced float32 `flat_` with `qflat_` (`int8_t` strictly clamped to `[-127, 127]`) + per-row `scales_` (`3.82×` vector RAM reduction).
   - Runtime-dispatched x86_64 AVX2 (`avx2-sq8`: `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`), ARM64 NEON (`neon-dotprod-sq8` / `neon-sq8`), and portable `scalar-sq8` fallback.
2. **Compact SQ8 Journals & `O(Δ)` Incremental WAL (`core/include/cmcore/store.hpp`, `core/src/store.cpp`):**
   - Added `kRecEmbeddingSQ8 = 0x09` and `kRecSpanEmbeddingSQ8 = 0x0A` (100% backward-compatible with legacy float32 `0x06`/`0x08`).
   - Added `Store::save_incremental()` (`fflush` + `fsync`/`_commit` append-only flush; automatic atomic full rewrite on supersede/`forget()`/vector overwrite or every 64 appends).
   - Added multi-speaker span isolation (flush immediately on named-speaker switch) and markdown table-header continuity across split spans.
   - Removed unused `serialize_embedding` helper (zero C++ compiler warnings).
   - Bound `save_incremental`, `memory_bytes`, `vector_memory_bytes`, `simd_backend` in `core/python/bindings.cpp` and `contextmemory/core.py`.
3. **`EdgeExtractor` Zero-LLM Bi-Temporal Compiler (`contextmemory/engine/edge_extractor.py`):**
   - Atomic sentence splitting, named-speaker prefix routing, canonical slot extraction (`name`, `location`, `employer`, `job_title`, `personal_best`, `service`, `preference`, `education`, `pet`, `hobby`, `plan`, `health`, `relationship`, `possession`), first-person subject guards on `location`/`employer`, assistant structured-line extraction vs boilerplate skipping, deterministic `_parse_date()` backfill, and `source_ref = session.session_id`.
4. **Edge Model & Thinking Infrastructure (`contextmemory/engine/ollama.py`, `memory.py`, `api.py`, `setup.py`, `cli.py`, `benchmarks/run_official.py`):**
   - Added `MemoryClient.connect(..., mode="edge")`, `contextmemory setup --edge`, `contextmemory-edge` eval system, and `SIMD` reporting in `contextmemory doctor`.
   - Added `<think>` + `<thought>` stripping, `supports_thinking` / `think_enabled`, opt-in adaptive thinking (`think=False` default on CPU), and one-shot empty-content fallback retry (`think=False` if thinking returns empty `content`).
   - Updated `MemoryEngine.answer()` unit-aligned calendar deltas (`"14 days (2 weeks ago)"`, `"60 days (~9 weeks, ~2 months ago)"`), multi-session aggregation span widening (`span_k=10, max_spans=8, max_tokens=640`), and named-speaker transcript formatting (`_format_transcript`).
   - Added `--reader-base-url`, `--judge-base-url`, and `--think` to `benchmarks/run_official.py`.
   - Installed official Ollama `v0.40.25` in user-space (`~/.local/ollama-latest`) to pull and benchmark **`gemma4:e2b`** without requiring sudo or modifying system Ollama `0.30.7`.

## Measured Results

Rig: AMD Ryzen 7 5700G (8C/16T, 32 GB RAM, **no GPU**), Debian, Python 3.13.5, GCC 14.2.0, `avx2-sq8`, 768d `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest`.

### 1. Bare-Metal Edge Hardware Benchmark (`benchmarks/results/edge_cpu_v4.json`)

SQ8 Int8 fidelity (1,000 × 768d unit vectors, 40 queries, `avx2-sq8`):
- `rms_cos_err`: **`0.000393`**
- `max_cos_err`: **`0.001058`**
- `Recall@10`: **`0.990`**
- Vector RAM: **`0.767 MB`** vs float32 `2.93 MB` (**`3.82×` compression**)

Full-store scale sweep (768d SQ8 + stemmed BM25 + spans, needle at `n - 10`):

| Cells | Indexed Entries | Needle Found | Ingest/cell | Hit p50 / p95 | SQ8 Vec RAM (vs f32) | Total RAM | Disk |
|---|---|---|---|---|---|---|---|
| 100 | 200 | **True** | 0.0163 ms | **0.021 / 0.033 ms** | 0.08 MB (0.29 MB) | 0.16 MB | 0.13 MB |
| 500 | 1,000 | **True** | 0.0146 ms | **0.072 / 0.088 ms** | 0.38 MB (1.46 MB) | 0.80 MB | 0.65 MB |
| 2,000 | 4,000 | **True** | 0.0149 ms | **0.275 / 0.570 ms** | 1.53 MB (5.86 MB) | 3.21 MB | 2.63 MB |
| 10,000 | 20,000 | **True** | 0.0177 ms | **1.343 / 2.485 ms** | **7.67 MB** (29.30 MB) | 16.09 MB | 13.16 MB |
| **50,000** | **100,000** | **True** | **0.0184 ms** | **11.29 / 12.51 ms** | **38.34 MB** (146.48 MB) | **80.65 MB** | **66.04 MB** |

Incremental WAL flush at 10,000 cells:
- `save_incremental()` p50: **`0.011 ms`** (p95 **`0.019 ms`**)
- full atomic `save()`: **`40.40 ms`** (**`3,765.6×` speedup**)

### 2. Custom Memory Dimensions (`dims`, 13 Probes — Zero LLM Extraction)

- `contextmemory-edge` + **`gemma4:e2b`**: **`13/13 (1.000)`** (`evolution 5/5`, `forgetting 3/3`, `write-precision 5/5`)
- `contextmemory-edge` + **`qwen2.5:1.5b`**: **`13/13 (1.000)`** (`evolution 5/5`, `forgetting 3/3`, `write-precision 5/5`)
- `contextmemory-edge` + **`qwen3.5:4b`**: **`13/13 (1.000)`** (`evolution 5/5`, `forgetting 3/3`, `write-precision 5/5`)

### 3. LongMemEval (n=12 Stratified — Strict `qwen2.5:7b` Judge Across All Runs)

Artifacts:
- [`benchmarks/results/longmemeval_20261223-091355.json`](../../benchmarks/results/longmemeval_20261223-091355.json) (`contextmemory-edge` + `qwen2.5:1.5b`)
- [`benchmarks/results/longmemeval_20261223-101639.json`](../../benchmarks/results/longmemeval_20261223-101639.json) (`contextmemory-edge` & `hybrid-rag` + `gemma4:e2b`, `think=False`)
- [`benchmarks/results/longmemeval_20261223-102014.json`](../../benchmarks/results/longmemeval_20261223-102014.json) (`contextmemory-edge` + `gemma4:e2b`, `--think`)
- [`benchmarks/results/longmemeval_20261223-100402.json`](../../benchmarks/results/longmemeval_20261223-100402.json) (`contextmemory-edge` & `hybrid-rag` + `qwen3.5:4b`)
- [`benchmarks/results/longmemeval_rescored_7b_judge.json`](../../benchmarks/results/longmemeval_rescored_7b_judge.json) (ETMC v3, ETMC v2, `full-history`, `hybrid-rag` 1.5B, Supermemory)

| System | Reader | Extract | Det Exact | **Strict 7B Judge** | Ingest (s) | Answer (s) |
|---|---|---|---|---|---|---|
| **`contextmemory-edge` (ETMC v4)** | `qwen2.5:1.5b` | **Zero-LLM** | **0.417 (5/12)** | **0.667 (8/12)** | **27.9 s** | 70.8 s |
| **`contextmemory-edge` (ETMC v4)** | **`gemma4:e2b`** (`think=False`) | **Zero-LLM** | **0.417 (5/12)** | **0.583 (7/12)** | **28.4 s** | **52.8 s (4.4 s/Q)** |
| `contextmemory-edge` (ETMC v4) | `gemma4:e2b` (`--think`) | Zero-LLM | 0.417 (5/12) | 0.583 (7/12) | 31.8 s | 351.4 s |
| `contextmemory` (ETMC v3) | `qwen2.5:1.5b` | `qwen2.5:7b` | 0.333 (4/12) | 0.583 (7/12) | 4922.8 s | 62.8 s |
| `full-history` | `qwen2.5:1.5b` | None | 0.333 (4/12) | 0.583 (7/12) | 0.0 s | 738.0 s |
| `hybrid-rag` | `qwen3.5:4b` | None | 0.417 (5/12) | 0.583 (7/12) | 22.2 s | 283.8 s |
| `contextmemory-edge` (ETMC v4) | `qwen3.5:4b` | Zero-LLM | 0.333 (4/12) | 0.500 (6/12) | 27.9 s | 259.5 s |
| `hybrid-rag` | `gemma4:e2b` | None | 0.250 (3/12) | 0.500 (6/12) | 19.4 s | 40.2 s |
| `hybrid-rag` | `qwen2.5:1.5b` | None | 0.333 (4/12) | 0.333 (4/12) | 20.2 s | 61.8 s |
| `contextmemory` (ETMC v2) | `qwen2.5:1.5b` | `qwen2.5:7b` | 0.083 (1/12) | 0.167 (2/12) | 3435.9 s | 29.8 s |
| Supermemory (self-host) | `qwen2.5:1.5b` | `qwen2.5:7b` | 0.083 (1/12) | 0.083 (1/12) | 4446.0 s | 14.8 s |

### 4. LoCoMo (Convo 0, 199 QA, Real Session Timestamps)

Artifacts:
- [`benchmarks/results/locomo_20261223-102718.jsonl`](../../benchmarks/results/locomo_20261223-102718.jsonl) (`contextmemory-edge` + `gemma4:e2b`)
- [`benchmarks/results/locomo_20261223-092529.jsonl`](../../benchmarks/results/locomo_20261223-092529.jsonl) (`contextmemory-edge` + `qwen2.5:1.5b` + strict 7B judge)

| System | Reader | Ingest (s) | **Det Overall** | Det QA (cat 1–4) | **Det Adv (cat 5)** | 7B Judge Overall (QA / Adv) |
|---|---|---|---|---|---|---|
| **`contextmemory-edge` (ETMC v4)** | **`gemma4:e2b`** | **16 s** | **0.236 (47/199)** | 0.158 | **0.489 (23/47)** | — |
| `contextmemory-edge` (ETMC v4) | `qwen2.5:1.5b` | **15 s** | 0.131 (26/199) | 0.145 | 0.085 | 0.261 (0.309 / 0.106) |
| `contextmemory` (ETMC v3, pre-guard) | `qwen2.5:1.5b` | 3256 s | 0.151 (30/199) | **0.197** | 0.000 | 0.302 (**0.388** / 0.021) |
| `hybrid-rag` (+ grounding guard) | `qwen2.5:1.5b` | 6 s | 0.156 (31/199) | **0.197** | 0.021 | — |
| Pre-overhaul (2026-09-30) | `qwen2.5:1.5b` | — | 0.136 | 0.066 | 0.362 | — |
| Supermemory (2026-09-29) | `qwen2.5:1.5b` | — | 0.111 | 0.072 | 0.234 | — |

### 5. Small-Model Thinking Experiments (Why `think=False` Wins on Edge CPU)

- `qwen3.5:2b` smoke test (`13 days -> ~2 weeks`): `think=False` took `6.21s` (wrong: `"three months (42 days)"`); `think=True` burned all `1,024` tokens thinking (`85.59s`), hit the empty-content fallback retry to `think=False`, and returned the same wrong answer (`13×` slower).
- `qwen3:4b-nothink` LongMemEval n=12: custom Modelfile stripped the template hook for `think: false`, burning `max_tokens=256` inside inline `<think>...</think>` blocks (`longmemeval_20261223-091620.json`, all empty outputs).
- `gemma4:e2b` smoke test (`13 days -> ~2 weeks`, `3` inherited items): `think=False` took **`0.45s`** (temporal, exact) and **`1.88s`** (counting, exact) vs `think=True` `9.54s` / `17.68s`.
- `gemma4:e2b` LongMemEval n=12 A/B: `think=False` (`52.8s`) matched `--think` (`351.4s`) exactly (`det 0.417`, `strict 7B judge 0.583`).

## Validation

- C++20 Release & ASan/UBSan: **24/24 tests (129 checks, 0 failures, 0 warnings)**.
- Python `pytest`: **151/151 passed** (includes `tests/test_edge.py` 10/10).
- `ruff check contextmemory tests benchmarks/run_official.py benchmarks/bench_edge_cpu.py`: **All checks passed**.
- `uv run contextmemory doctor`: `Status: READY (SIMD: avx2-sq8)`.
