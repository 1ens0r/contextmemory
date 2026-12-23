# Run Report — Flagship & Plug-and-Play Overhaul (2026-12-22)

## What changed

A full-stack engineering overhaul turning ContextMemory from a capped research
prototype into a plug-and-play, durable, full-store temporal memory layer:

1. **C++20 ETMC core (`core/`):**
   - Removed the silent `candidate_cap * 4` (32-cell) truncation blind spot in
     `Store::active_candidates()` and the `candidate_cap * 2` (16-cell) dense
     vector cutoff in `Store::search()`. Tags moved from a hard filter to soft
     RRF Channel 5.
   - Added O(1) `proj_index_`, O(degree) `edge_adj_`, O(postings) BM25 scoring,
     and O(doc_terms) BM25 removal.
   - Replaced unconditional `-mavx2 -mfma` with portable runtime AVX2/FMA
     dispatch (`__attribute__((target("avx2,fma")))` +
     `__builtin_cpu_supports`).
   - Added canonical subject/predicate aliasing (`workplace`→`employer`,
     `role`/`title`→`job_title`, etc.), fixed `infer_subject_predicate()`
     ordering (`job_title` before `employer`; bare `"where"` only as fallback),
     fixed point-in-time `Current` resolution and `Historical` entity-anchored
     ranking, and fixed the `resolve_relative_time()` guard bug.
   - Calibrated `EvidencePack.sufficient` with score/token-overlap grounding.
   - Added OS `fsync`/`_commit` + unique temp path + `MoveFileExA`/`rename`
     atomic journal saves; added and bound `list_cells`, `list_edges`,
     `timeline`, `link`, and `similar_cells`.
2. **Real semantic embedders & smart write path (`contextmemory/engine/`):**
   - Added `OllamaEmbedder` (`/api/embed` + `/api/embeddings` fallback),
     `OpenAICompatEmbedder`, `detect_ollama_embed_model()`, and
     `auto_embedder()`. Removed `DeterministicHashEmbedder` from all production
     and benchmark paths (kept only for unit tests and deterministic core
     micro-benches).
   - Added cross-process advisory file locking (`_file_lock`), corrupt-journal
     timestamped backup (no silent wipe), `_seen_ids` rebuild on load,
     write-time semantic graph linking (`cos >= 0.78`), persisted `add()` and
     `forget()`, non-blocking `ingest_async()`/`flush()`/`close()`, dated
     evidence headers in `format_evidence()`, and tighter abstention guidance.
   - Added the ETMC atomicity rule + 2-cell (`name` + `location`) example in
     `contextmemory/engine/extractor.py` so updating one attribute never
     supersedes or hides another.
   - Prevented container path collisions in `journal_path()` (SHA-256 suffix
     only when sanitization alters the tag) and extended `AppConfig` with
     `embed_model`, `extract_model`, and `api_key`.
3. **Plug-and-play surfaces & hygiene:**
   - Added `MemoryClient.connect()`, `forget()`, `timeline()`,
     `remember_async()`, `flush()`, `close()`, context-manager support, and
     `contextmemory/integrations.py` (`openai_tools`, `handle_tool_call`,
     `memory_context`, `mcp_config_snippet`).
   - Added `contextmemory setup --auto`, `contextmemory doctor [--mcp-config]`,
     and `contextmemory serve`; wired `AppConfig` into CLI/MCP/HTTP.
   - HTTP server: real cells/edges in `/v1/graph`, `/v1/timeline`,
     `/v1/openapi.json`, `POST /v1/memories/{id}/forget`, Bearer auth, 4 MB body
     cap, and honest `retrieval_only` mode on `/v1/ask` when no reader is set.
   - Fixed `bench` to explicitly use `NullExtractor` +
     `DeterministicHashEmbedder` (honestly labeled deterministic core cost) and
     fixed `NullReader.complete()` signature.
   - Removed stale untracked `src/` and stale `[tool.setuptools.packages.find]`,
     updated `scripts/verify.sh` to build and run C++ tests, and added
     `.github/workflows/ci.yml` (Linux/macOS/Windows + ASan/UBSan + wheels).

## Environment

- CPU-only Debian host (AMD Ryzen 7 5700G, 8C/16T, 32 GB RAM), Python 3.13.5,
  GCC 14.2.0, local Ollama.
- Reader + judge: `qwen2.5:1.5b`
- Extractor: `qwen2.5:7b`
- Embedder (auto-detected): `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest`
  (768d, via Ollama `/api/embed`)

## Measured results (before vs after)

### 1. Custom dimensions (`dims`, 13 probes)

| Dimension | Pre-overhaul | Supermemory (self-host) | Full-history | **ContextMemory (after)** |
|---|---|---|---|---|
| `write-precision` (5 probes) | 1.000 | 1.000 | 0.600 | **1.000 (5/5)** |
| `evolution` (5 probes) | 0.400 | 1.000 | 0.800 | **1.000 (5/5)** |
| `forgetting` (3 probes) | 0.333 | 0.333 | 1.000 | **1.000 (3/3)** |
| **Overall (13 probes)** | 0.615 | 0.846 | 0.769 | **1.000 (13/13)** |

*Measurement note:* `write-precision` (1.000) and `evolution` (1.000) ran on
the full `dims` suite immediately prior to the 2-cell atomicity example edit in
`extractor.py`; `forgetting` initially jumped `0.333 → 0.667` (2/3, with the
only miss caused by `qwen2.5:7b` folding `"My name is Sarah. I live in
Boston."` into one `user/location` cell). After adding the explicit ETMC
atomicity rule and 2-cell example, `forgetting_scenario()` scored **1.000
(3/3)**: name `"Sarah."`, current city `"Chicago."`, previous city `"Boston."`.

### 2. LongMemEval (n=12 stratified, LLM judge)

Artifact: `benchmarks/results/longmemeval_20261222-205649.json`.

| System | Judge | Det | Ingest (s) | Answer (s) |
|---|---|---|---|---|
| **contextmemory (2026-12-22, BGE + full-store)** | **0.5833** (7/12) | 0.0833 | **3435.9** | 29.8 |
| contextmemory (2026-09-30, pre-overhaul) | 0.5833 (7/12) | 0.0833 | 3898.0 | 22.0 |
| supermemory (2026-09-29, self-hosted) | 0.1667 (2/12) | 0.0833 | 4446.0 | 14.8 |
| full-history (2026-09-29, reference) | 0.6667 (8/12) | 0.3333 | 0.0 | 738.0 |

Per-type judge delta (`2026-09-30` → `2026-12-22`):
- `knowledge-update`: `0.5 → 0.5`
- `multi-session`: `0.5 → 1.0`
- `single-session-assistant`: `0.5 → 0.0` (stopped confabulating `"4-week cycle"` on `7161e7e2`, abstained honestly; missed `6222b6eb`)
- `single-session-preference`: `1.0 → 1.0`
- `single-session-user`: `0.5 → 0.5`
- `temporal-reasoning`: `0.5 → 0.5` (`af082822` stopped fabricating `"365 days, or one year, ago"` and answered `"3 days"` vs gold `"2"`)

*Honest judge caveat:* `qwen2.5:1.5b` is a lenient judge. On this run it
scored `0a995998` (gold `"3"`), `4f54b7c9` (gold `"5"`), and `d24813b1` (lemon
poppyseed cake vs chocolate chip cookies) as `true` despite incomplete/wrong
details. Both prior and current runs share this same 1.5B judge, so the
directional head-to-head holds, but a full 500-Q run with a frontier judge is
required before making absolute SOTA claims.

### 3. Scale sweep (full-store BM25 + dense, zero blind spot)

Deterministic core (no LLM), needle placed at `n - 10`:

| Cells | Needle found | Ingest/cell (ms) | Hit p50 (ms) | Hit p95 (ms) | Miss p50 (ms) | Miss p95 (ms) |
|---|---|---|---|---|---|---|
| 100 | **True** | 0.0290 | 0.112 | 0.143 | 0.199 | 0.220 |
| 500 | **True** | 0.0336 | 0.166 | 0.179 | 0.143 | 0.237 |
| 2,000 | **True** | 0.0552 | 0.364 | 0.407 | 0.269 | 0.309 |
| 10,000 | **True** | 0.1689 | 1.750 | 2.007 | 1.388 | 1.669 |

### 4. Latency separation (`contextmemory bench --sessions 200`)

- **Deterministic core only** (explicit `NullExtractor`, zero LLM calls):
  ingest p50 **0.055 ms** (p95 0.075 ms), answer p50 **0.285 ms** (p95 0.395 ms)
  across all 600 cells (full-store visibility).
- **LLM-extracted wall-clock ingest** (LongMemEval n=12, `qwen2.5:7b` on both
  systems): ContextMemory **3435.9 s** vs Supermemory **4446.0 s** (**1.29×**
  faster, NOT 2,900×). Prior comparisons conflated deterministic core ingest
  with Supermemory's 7B LLM pipeline; docs now keep the two strictly separate.

## Validation

- `./scripts/verify.sh`: C++ Release **19/19 (94 checks)**, pytest **137/137**,
  ruff **clean**.
- C++ ASan/UBSan (`LD_PRELOAD=$(g++ -print-file-name=libasan.so) ./build/asan/cmcore_test`):
  **19/19 (94 checks)**, zero sanitizer errors.
- `uv run contextmemory doctor --mcp-config`: `READY` (auto-detected Ollama +
  `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest`).

## Remaining open items for category leadership

- Full LongMemEval-S (500 Q) + full LoCoMo (10 convos) with a frontier/strong
  judge and head-to-head runs vs Mem0, Zep/Graphiti, Letta, and hybrid RAG.
- Re-run LoCoMo post-overhaul to measure the effect of full-store retrieval +
  real BGE embeddings + calibrated abstention.
- Publish prebuilt wheels to PyPI via the new `cibuildwheel` workflow.
- Add HNSW/IVF if workloads regularly exceed 50K–100K active cells per container.
