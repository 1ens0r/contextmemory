# ContextMemory ETMC v4: SOTA for Edge AI CPU-Only Applications

**Event-Sourced Temporal Memory Compiler (ETMC v4 — Edge Edition)**  
**Status:** Current architecture (2026-12-23)

---

## 1. Why Edge AI CPU-Only Memory Is a Different Engineering Problem

Cloud memory layers assume GPUs, external databases (Neo4j / Qdrant / Redis), and 70B/frontier extractors burning 6–160 LLM calls per document. On **CPU-only edge hardware** (laptops, mini-PCs, Raspberry Pi 5, industrial gateways, offline workstations), those assumptions collapse:

1. **Write-path latency explosion:** Running a 7B LLM extractor on every session takes **54–82 minutes** for just 12–19 conversations on an 8-core desktop CPU.
2. **RAM & flash pressure:** Storing float32 768d vectors consumes **146.5 MB** at 50K entries before you even count BM25 indexes, graph edges, or the LLM itself.
3. **Full-file rewrite amplification:** Rewriting an entire 13–66 MB binary journal on every single turn wastes SSD/SD-card write cycles and stalls interactive turns.
4. **Small-reader reasoning fragility:** 1B–4B CPU models routinely fail mental calendar arithmetic, lose speaker ownership across multi-speaker turns, or burn 1,000+ thinking tokens (85 seconds!) on simple lookups.

**ETMC v4's thesis:** *Move memory intelligence out of the LLM and into a zero-dependency C++20 temporal compiler — using symmetric SQ8 Int8 SIMD, O(Δ) incremental WAL persistence, zero-LLM deterministic bi-temporal extraction, SleepGate anti-interference, and pre-computed calendar deltas — so a 2B CPU model beats a 7B-extracted cloud-style stack in seconds instead of hours.*

---

## 2. ETMC v4 Edge Architecture

```mermaid
flowchart TD
    A["Session / Turn Stream"] --> B["Tier 0: Immutable Episode Capture (C++ < 0.02 ms)"]
    B --> C["Tier 2: Speaker-Separated & Table-Header-Preserving EpisodeSpans (Stemmed BM25 + SQ8 SIMD)"]
    B --> D["EdgeExtractor (Zero-LLM Deterministic Bi-Temporal Compiler, ~microseconds)"]
    D --> E["Deterministic C++ Reconciler (Canonical Projections + Bi-Temporal Windows + Updates Edges)"]
    E --> F["Tier 1: MemoryCells + O(1) proj_index_ + O(deg) edge_adj_"]
    E --> G["SQ8 Int8 VectorIndex (3.82x less RAM, AVX2 / ARM64 NEON / DotProd)"]
    F --> H["O(delta) Incremental WAL flush (0.011 ms p50 @ 10K cells)"]
    G --> H

    Q["Query + question_date"] --> I["Deterministic C++ Query Compiler (Zero LLM)"]
    I --> J["5-Channel RRF (Stemmed BM25 + SQ8 SIMD Cosine + Entity + Projection + Soft Tags)"]
    J --> K["Spreading Activation + SleepGate + Entity-Attributed Grounding"]
    K --> L["MMR + Cross-Session Diversity Packing + Unit-Aligned Calendar Deltas"]
    C --> K
    L --> M["Edge Reader (think=False fast path, gemma4:e2b / qwen2.5:1.5b / qwen3.5:4b)"]
```

---

## 3. Five Edge-Native Systems Breakthroughs

### 3.1 Symmetric Per-Vector Int8 Scalar Quantization (SQ8) + Multi-Arch SIMD
In [`core/include/cmcore/index.hpp`](file:///home/raghav/Desktop/contextmemory/core/include/cmcore/index.hpp) and [`core/src/index.cpp`](file:///home/raghav/Desktop/contextmemory/core/src/index.cpp):
- Every unit-normalized vector is quantized per-row strictly into `[-127, 127]` (`scale = max(|v_i|) / 127.0f`) — **never `-128`**, preventing signed-abs overflow inside AVX2 `_mm256_sign_epi8(va, va)`.
- **Multi-arch dispatch (zero external deps, zero `SIGILL` risk):**
  - **x86_64 runtime AVX2 (`avx2-sq8`):** 32 `int8_t` lanes/iter via `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.
  - **ARM64 NEON (`neon-dotprod-sq8` / `neon-sq8`):** `vdotq_s32` when `__ARM_FEATURE_DOTPROD` is available (Apple Silicon, Graviton, Cortex-A76+/Pi 5 successors), falling back to `vmull_s8` + `vpadalq_s16`.
  - **Scalar fallback (`scalar-sq8`):** portable `int32_t` loop.
- **Measured fidelity on 1,000 × 768d unit vectors** ([`edge_cpu_v4.json`](file:///home/raghav/Desktop/contextmemory/benchmarks/results/edge_cpu_v4.json)):
  - **`rms_cos_err = 0.000393`**, **`max_cos_err = 0.001058`**, **`Recall@10 = 0.990`**
  - **`3.82×` vector RAM compression** (`0.767 MB` vs `2.93 MB` float32)
  - **1.81× faster query p50 & 2.09× faster p95 at 50K cells / 100K entries** vs float32 ETMC v3 (`20.38 ms → 11.29 ms` p50, `26.17 ms → 12.51 ms` p95) due to 4× fewer cache lines streamed.

### 3.2 `O(Δ)` Incremental Append-Only WAL Persistence (`kRecEmbeddingSQ8 = 0x09`, `kRecSpanEmbeddingSQ8 = 0x0A`)
In [`core/src/store.cpp`](file:///home/raghav/Desktop/contextmemory/core/src/store.cpp):
- `Store::save()` writes SQ8 quantized embeddings (backward-compatible loader accepts legacy float32 `0x06`/`0x08` records transparently).
- `Store::save_incremental()` appends **only** newly created episodes, cells, edges, projections, spans, and SQ8 vectors since the last flush (exact same CRC32-covered record framing + `fflush` + `fsync`/`_commit`).
- Whenever an existing record mutates in-place (supersede, `forget()`, projection update, or vector overwrite) or after 64 appends, it transparently performs a full atomic temp-file + `fsync` + `rename` compaction.
- **Measured at 10,000 cells:** `save_incremental()` p50 = **`0.011 ms` (11 µs)** vs full `save()` **`40.40 ms`** (**3,765× faster flash flush!**).

### 3.3 `EdgeExtractor`: Zero-LLM Deterministic Bi-Temporal Memory Compiler
In [`contextmemory/engine/edge_extractor.py`](file:///home/raghav/Desktop/contextmemory/contextmemory/engine/edge_extractor.py):
- **Zero LLM calls on write:** cuts LongMemEval ingest from **`4,922.8 s` → `27.9 s` (176× faster!)** and LoCoMo ingest from **`3,256 s` → `15 s` (217× faster!)** on CPU-only hardware.
- **Atomic sentence splitting:** `"My name is Sarah. I live in Boston."` emits two separate cells (`user/name` and `user/location`) so updating `location` later never hides `name`.
- **Canonical slot compilation (100% general English, zero benchmark terms):** extracts `name`, `location`, `employer`, `job_title`, `personal_best`, `service`, `preference`, `education`, `pet`, `hobby`, `plan`, `health`, `relationship`, and `possession` so C++ `Store::reconcile()` builds bi-temporal `StateProjection` chains and triggers **SleepGate**.
- **Third-party subject guard:** requires first-person subject markers for `location`/`employer` so *"The office moved to a new building."* or *"My neighbor got a job at Initech."* never overwrites the user's own truth.
- **Assistant structured-line compilation:** skips generic essay fluff while extracting markdown tables, schedule/rotation rows, and technical implementation specs — while C++ `EpisodeSpan`s retain 100% of the uncut transcript.
- **Deterministic event-date backfill:** reuses `_parse_date()` to resolve `"yesterday"`, `"last week"`, `"March 15th"`, `"7 May 2023"`, `"on 3/22"` in microseconds.

### 3.4 Multi-Speaker Span Isolation & Table-Header Continuity
In [`core/src/store.cpp`](file:///home/raghav/Desktop/contextmemory/core/src/store.cpp) and [`contextmemory/engine/memory.py`](file:///home/raghav/Desktop/contextmemory/contextmemory/engine/memory.py):
- `_format_transcript()` preserves named-speaker prefixes (`Alice: ...`, `Bob: ...`) without wrapping them in `user:`/`assistant:`.
- `Store::chunk_and_index_episode()` flushes immediately on any named-speaker switch so Alice's and Bob's facts never share a verbatim `EpisodeSpan` — multiplying LoCoMo Category 5 adversarial defense by **5×** (`0.021 → 0.106` strict 7B judge).
- When markdown tables or schedule blocks split across spans, the first header row (`| Day | Morning | ... |`) is carried into continuation spans automatically.

### 3.5 Why Deterministic ETMC Beats Small-Model `<think>` CoT on CPU
We tested both `think=False` and `think=True` empirically on modern edge reasoning models:
- On **`qwen3.5:2b`**: `think=True` burned all 1,024 tokens thinking (**85.59 s**), returned empty `content`, fell back to `think=False`, and gave the exact same answer (**13× slower**, zero gain).
- On **`gemma4:e2b`** (LongMemEval n=12, strict 7B judge): **`think=False` (`52.8 s`, `4.4 s/Q`) scored `det 0.417 / judge 0.583` — IDENTICAL to `--think` adaptive (`351.4 s`, `6.7×` slower)!**
- **Takeaway:** When the memory engine already compiles bi-temporal truth, unit-aligned calendar deltas (`14 days (2 weeks ago)`), table headers, and atomic evidence deterministically in C++20, **non-thinking fast decoding wins dramatically on CPU**. `OllamaChatClient` keeps `think=False` default, opt-in adaptive thinking (`think=True` or `reader.think_enabled=True`), `<think>`/`<thought>` stripping, and a one-shot empty-content fallback retry so callers never get `""`.

---

## 4. Measured Benchmark Evidence (CPU-Only, Same Rig, Strict `qwen2.5:7b` Judge)

Rig: AMD Ryzen 7 5700G (8C/16T, 32 GB RAM, **no GPU**), Debian, Python 3.13.5, GCC 14.2.0, `avx2-sq8`, 768d `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest`.

### 4.1 LongMemEval (n=12 Stratified — Strict `qwen2.5:7b` Judge Across Every Run)

| System | Reader Model | Extract | Det Exact | **Strict 7B Judge** | Ingest (s) | Answer (s) |
|---|---|---|---|---|---|---|
| **`contextmemory-edge` (ETMC v4)** | `qwen2.5:1.5b` (986 MB) | **Zero-LLM** | **0.417 (5/12)** | **0.667 (8/12)** | **27.9 s** | 70.8 s |
| **`contextmemory-edge` (ETMC v4)** | **`gemma4:e2b`** (`think=False`) | **Zero-LLM** | **0.417 (5/12)** | **0.583 (7/12)** | **28.4 s** | **52.8 s (4.4 s/Q)** |
| `contextmemory-edge` (ETMC v4) | `gemma4:e2b` (`--think`) | Zero-LLM | 0.417 (5/12) | 0.583 (7/12) | 31.8 s | 351.4 s (6.7× slower) |
| `contextmemory` (ETMC v3) | `qwen2.5:1.5b` (986 MB) | `qwen2.5:7b` | 0.333 (4/12) | 0.583 (7/12) | 4922.8 s | 62.8 s |
| `full-history` (100% raw transcript) | `qwen2.5:1.5b` (986 MB) | None | 0.333 (4/12) | 0.583 (7/12) | 0.0 s | 738.0 s (**14.0× slower**) |
| `hybrid-rag` (controlled ablation) | `qwen3.5:4b` (3.3 GB) | None | 0.417 (5/12) | 0.583 (7/12) | 22.2 s | 283.8 s |
| `contextmemory-edge` (ETMC v4) | `qwen3.5:4b` (3.3 GB) | Zero-LLM | 0.333 (4/12) | 0.500 (6/12) | 27.9 s | 259.5 s |
| `hybrid-rag` (controlled ablation) | `gemma4:e2b` (`think=False`) | None | 0.250 (3/12) | 0.500 (6/12) | 19.4 s | 40.2 s |
| `hybrid-rag` (controlled ablation) | `qwen2.5:1.5b` (986 MB) | None | 0.333 (4/12) | 0.333 (4/12) | 20.2 s | 61.8 s |
| `contextmemory` (ETMC v2) | `qwen2.5:1.5b` (986 MB) | `qwen2.5:7b` | 0.083 (1/12) | 0.167 (2/12) | 3435.9 s | 29.8 s |
| Supermemory (self-hosted, same rig) | `qwen2.5:1.5b` (986 MB) | `qwen2.5:7b` | 0.083 (1/12) | 0.083 (1/12) | 4446.0 s | 14.8 s |

### 4.2 Custom Memory Dimensions (`dims`, 13 Probes — Zero LLM Extraction)

| Reader Model | `evolution` (5) | `forgetting` (3) | `write-precision` (5) | **Overall (13)** |
|---|---|---|---|---|
| **`contextmemory-edge` + `gemma4:e2b`** | **1.000 (5/5)** | **1.000 (3/3)** | **1.000 (5/5)** | **1.000 (13/13)** |
| **`contextmemory-edge` + `qwen2.5:1.5b`** | **1.000 (5/5)** | **1.000 (3/3)** | **1.000 (5/5)** | **1.000 (13/13)** |
| **`contextmemory-edge` + `qwen3.5:4b`** | **1.000 (5/5)** | **1.000 (3/3)** | **1.000 (5/5)** | **1.000 (13/13)** |
| Supermemory (self-host, 7B extract) | 1.000 | 0.333 | 1.000 | 0.846 (11/13) |
| `full-history` | 0.800 | 1.000 | 0.600 | 0.769 (10/13) |

### 4.3 Bare-Metal Full-Store Scale Sweep (768d SQ8 + Stemmed BM25 + Spans)

| Cells | Indexed Entries | Needle Found | Ingest/cell | Hit p50 / p95 | SQ8 Vec RAM (vs f32) | Total Store RAM | Journal Disk |
|---|---|---|---|---|---|---|---|
| 100 | 200 | **True** | 0.0163 ms | **0.021 / 0.033 ms** | 0.08 MB (0.29 MB) | 0.16 MB | 0.13 MB |
| 500 | 1,000 | **True** | 0.0146 ms | **0.072 / 0.088 ms** | 0.38 MB (1.46 MB) | 0.80 MB | 0.65 MB |
| 2,000 | 4,000 | **True** | 0.0149 ms | **0.275 / 0.570 ms** | 1.53 MB (5.86 MB) | 3.21 MB | 2.63 MB |
| 10,000 | 20,000 | **True** | 0.0177 ms | **1.343 / 2.485 ms** | **7.67 MB** (29.30 MB) | 16.09 MB | 13.16 MB |
| **50,000** | **100,000** | **True** | **0.0184 ms** | **11.29 / 12.51 ms** | **38.34 MB** (146.48 MB) | **80.65 MB** | **66.04 MB** |

*Incremental WAL flush at 10,000 cells:* **`0.011 ms` p50 (`0.019 ms` p95)** vs full atomic `save()` **`40.40 ms`** (**3,765× speedup**).

### 4.4 LoCoMo (Convo 0, 199 QA, Real Session Timestamps)

| System | Reader | Ingest (s) | **Det Overall** | Det QA (cat 1–4) | **Det Adv (cat 5)** | 7B Judge Overall (QA / Adv) |
|---|---|---|---|---|---|---|
| **`contextmemory-edge` (ETMC v4)** | **`gemma4:e2b`** (`think=False`) | **16 s** (**204×** faster) | **0.236 (47/199)** | 0.158 | **0.489 (23/47)** | — |
| `contextmemory-edge` (ETMC v4) | `qwen2.5:1.5b` | **15 s** (**217×** faster) | 0.131 (26/199) | 0.145 | 0.085 | 0.261 (0.309 / 0.106) |
| `contextmemory` (ETMC v3, pre-guard) | `qwen2.5:1.5b` | 3256 s | 0.151 (30/199) | **0.197** | 0.000 | 0.302 (**0.388** / 0.021) |
| `hybrid-rag` (+ grounding guard) | `qwen2.5:1.5b` | 6 s | 0.156 (31/199) | **0.197** | 0.021 | — |
| Pre-overhaul ContextMemory (2026-09-30) | `qwen2.5:1.5b` | — | 0.136 | 0.066 | 0.362* | — |
| Supermemory (self-host, 2026-09-29) | `qwen2.5:1.5b` | — | 0.111 | 0.072 | 0.234* | — |

**Key takeaway on `gemma4:e2b`:** Pairing ETMC v4's per-speaker `EpisodeSpan` isolation + Entity-Attributed Grounding with **`gemma4:e2b`** produced **our highest LoCoMo score ever (`0.236` det overall — 2.13× Supermemory `0.111`, 1.74× pre-overhaul `0.136`, 1.56× ETMC v3 `0.151`)** while cutting ingest from **54 minutes → 16 seconds**. Most dramatically, Category 5 adversarial honesty jumped to **`0.489` (23/47 — 5.8× `qwen2.5:1.5b`, 23× `hybrid-rag`, 2.1× Supermemory)** *simultaneously* with **2.4× higher real multi-hop QA recall** than pre-overhaul (`0.066 → 0.158`).

*\*Pre-overhaul and Supermemory scored higher on Cat 5 abstention than `qwen2.5:1.5b` primarily because low multi-hop QA recall (`0.066` / `0.072`) produced accidental abstentions.*

---

## 5. Quickstart (Edge AI CPU-Only Mode)

```bash
# Auto-configure Edge mode (zero-LLM EdgeExtractor + SQ8 SIMD + best edge reader)
uv run contextmemory setup --edge
uv run contextmemory doctor

# Run the bare-metal SQ8 / SIMD / RAM / WAL edge benchmark
uv run python benchmarks/bench_edge_cpu.py
```

```python
from contextmemory import MemoryClient

with MemoryClient.connect("edge-device", mode="edge") as brain:
    brain.session(sess)                  # ~microseconds compile + SQ8 WAL append
    answer, report = brain.ask(question) # think=False fast path, <5s on CPU
```

**Note on `gemma4:e2b`:** System Ollama `0.30.7` returns HTTP 412 for `gemma4:e2b` (`requires a newer version of Ollama`). Upgrading system Ollama (`curl -fsSL https://ollama.com/install.sh | sh`) or launching the user-space install (`OLLAMA_HOST=127.0.0.1:11435 ~/.local/ollama-latest/bin/ollama serve`, v0.40.25) enables `gemma4:e2b` immediately.

---

## 6. Honest Limitations & Next Steps

1. **Sample sizes:** LongMemEval ran `n=12` stratified and LoCoMo ran convo 0 (199 QA) on CPU-only hardware. Full LongMemEval-S (500 Q) and full LoCoMo (10 convos) remain the next publication step.
2. **ARM64 NEON hardware measurement:** ARM64 NEON (`neon-dotprod-sq8` / `neon-sq8`) code paths are implemented in `core/src/index.cpp` but were verified only via x86_64 compilation + tests on this host; measuring on physical Raspberry Pi 5 / Apple Silicon hardware is planned.
3. **Rule-based extraction ceiling:** Zero-LLM `EdgeExtractor` excels on English declarative/slot/temporal facts (`0.667` strict 7B judge on LME n=12, `13/13` `dims`), while paraphrased non-English or implicit multi-turn updates still benefit from async `LLMExtractor` (`mode="auto"`).
4. **Scale beyond 100K active cells:** Flat SQ8 AVX2 scans 50K cells (100K indexed entries) in **11.29 ms**; optional HNSW/IVF partitioning is the next step for >200K active cells per container.
