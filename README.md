<div align="center">

<img width="1600" height="533" alt="ContextMemory Banner" src="https://github.com/user-attachments/assets/67ad9bce-94a9-43c3-97d4-f26d3d9231c3" />

# ContextMemory

### SOTA Local-First AI Agent Memory.

**Zero-dependency C++20 bi-temporal memory engine. SOTA accuracy and bare-metal speed for Frontier & Edge AI agents.**

<br />

[![CI](https://github.com/1ens0r/contextmemory/actions/workflows/ci.yml/badge.svg)](https://github.com/1ens0r/contextmemory/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/1ens0r/contextmemory?style=flat-square&color=65e6b0)](https://github.com/1ens0r/contextmemory/releases/latest)
[![License](https://img.shields.io/badge/license-Apache--2.0-8b9cff?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-8b9cff?style=flat-square)
![C++](https://img.shields.io/badge/core-C%2B%2B20-65e6b0?style=flat-square)
![MCP](https://img.shields.io/badge/MCP-ready-c9a7ff?style=flat-square)

<br />

*No Neo4j. No Qdrant. No Postgres. No LLM calls on write or read.*
*Just a single 420 KB wheel, a crash-safe local journal, and **2.5 ms** recall at **100,000 entries**.*

</div>

---

## SOTA Benchmarks: Frontier & Edge Head-to-Head

**State-of-the-art zero-LLM memory:** **82.80% (414/500)** across ALL 500/500 LongMemEval-S with **0 LLMs and 0 embeddings** (**93.33%** with `bge-base`), **+24.50 pts** over `recency-8k` on Frontier BEAM-100K, **10-0** sweep over `hybrid-rag` across all 10 LoCoMo conversations, **1.83×** self-hosted Supermemory `v0.0.9` on Gemini Helium (Low) (**2.20×-3.23×** on CPU-only `gemma4:e2b`), and **2.51 ms** p50 at 100,000 entries.

Same rig (AMD Ryzen 7 5700G, 32 GB RAM, **CPU-only, no GPU**, `avx2-sq8`), strictly cross-family judges, and **zero vendor cloud self-reports** mixed into head-to-head tables.
Full reports: [`2026-12-26-etmc-v5-frontier-500-helium-judge.md`](reports/runs/2026-12-26-etmc-v5-frontier-500-helium-judge.md) · [`2026-12-25-etmc-v5-frontier-edge-sota.md`](reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md) · [`BENCHMARKS.md`](BENCHMARKS.md).

| Benchmark & Rig | **`contextmemory-edge` (ETMC v5, 0-LLM write)** | Head-to-Head Control | **Margin** |
|---|---:|---:|---:|
| **LongMemEval-S: ALL 500/500** (**0 LLM, 0 embeds**, C++20; 183 `Neon-Low` + 317 `Helium-Low` / blind `Helium-Low` judge) | **0.8280 (414/500)** (`1.000` abs · `0.949` upd · `0.914` user) | Paired `n=112` `hybrid-rag`: `0.6071` vs **`0.7500`** | **+14.29 pts** (`+28.6` multi-session) |
| **LongMemEval-S Frontier** (~115K tok/Q, `n=30`, `bge-base` + `gpt-5.6-luna` / `deepseek-v4.1-flash#max`) | **0.9333 (28/30 · 5/6 cats `100%`)** | `hybrid-rag`: `0.8333` (25/30) | **+10.0 pts** (0-LLM write & read) |
| **BEAM-100K Frontier** (100K tok, 10 abilities, `Neon-Low` / `Helium-Low` rubric) | **0.6725** (`7.6s` ing · `1.000` temp/upd/pref) | `recency-8k`: `0.4275` | **+24.50 pts (+57.3% rel)** |
| **LoCoMo Frontier** (convos 0–2, 163 QA, `Neon` / blind `Helium` judge) | **0.7791 (127/163 · `0.817` convo 0)** | `hybrid-rag`: `0.7485` (122/163) | **+3.06 pts** (`0` category losses) |
| **LongMemEval-S ALL 500 Q Retrieval** (`470` answerable, **0 LLM, 0 embeds**, C++20) | **98.09% any / 94.89% ALL** (`4.17 ms`/Q, 98.4% cut) | `hybrid-rag`: `96.38%` / `83.40%` | **+11.49 pts ALL** (`+22.3` multi-session) |
| **LoCoMo ALL 10 Convos Retrieval** (`1,978` QA, 0 LLM + `bge-base-en-v1.5`) | **92.06% any / 83.37% ALL** (**10–0 sweep**) | `hybrid-rag`: `86.25%` / `76.19%` | **+7.18 pts ALL** (`+16.3` multi-hop) |
| **LongMemEval-Oracle Head-to-Head** (`n=12`, `Gemini Helium (Low)` reader, agent & judge) | **0.9167 (11/12 · `0.5s` ing)** | `supermemory` `v0.0.9` (self-host): `0.5000` (6/12 · `1,067.1s` ing) | **+41.67 pts (1.83x, 2,134x faster)** |
| **`dims` Head-to-Head** (13 probes, `Gemini Helium (Low)`) | **1.0000 (13/13: 5/5 · 3/3 · 5/5)** | `supermemory` `v0.0.9` (self-host): `0.6923` (9/13: 2/5 · 2/3 · 5/5) | **+30.77 pts (11.9x faster)** |
| **LongMemEval-Oracle Edge** (`n=12`, `gemma4:e2b` CPU / `deepseek-v4.1-flash#max`) | **0.9167 (11/12 · 4.8–27s ingest)** | `supermemory` (self-host): `0.4167` (1,645s) | **+50.0 pts (2.20×, 61×+ faster)** |
| **LoCoMo Convo 0 Edge** (199 QA, `gemma4:e2b` CPU / blind `Helium` judge) | **0.5528 (110/199 · `0.599` QA · `0.784` temp)** | ETMC v4: `0.3719` · SM (CPU): `0.1709` | **+18.1 pts vs v4 · 3.23× SM** |
| **BEAM-100K Edge** (100K tok, 10 abilities, `gemma4:e2b` / `qwen2.5:7b` rubric) | **0.4592** (`0.511` long-horizon · `21.9s` ing) | `recency-8k`: `0.3612` (`0.202` long-horizon) | **+9.8 pts (`2.53×` long-horizon)** |
| **`dims` Edge** (`evolution` / `forgetting` / `write-precision`, 13 probes, `gemma4:e2b`) | **1.000 (13/13: 5/5 · 3/3 · 5/5)** | `supermemory` (self-host): `0.615` (8/13) | **+38.5 pts** |
| **Bare-Metal CPU Scale** (50K cells / 100K entries, 768d SQ8 `avx2-sq8`) | **2.514 ms p50** (`38.3 MB` · WAL `0.011 ms`) | ETMC v4: `11.29 ms` · ETMC v3: `20.38 ms` | **4.5× v4 / 8.1× v3** |

*Caveats:* End-to-end full 500/500 LongMemEval-S used zero embeddings and a mixed `Neon-Low` (183) / `Helium-Low` (317) reader split disclosed in [`reports/runs/2026-12-26-etmc-v5-frontier-500-helium-judge.md`](reports/runs/2026-12-26-etmc-v5-frontier-500-helium-judge.md). Self-hosted Supermemory was tested on both Gemini Helium (Low) (`server-v0.0.9` / SDK `5.0.1`, 0 timeouts, 0 failed docs) and CPU-only `gemma4:e2b` (0 timeouts); its paid cloud API was not run head-to-head.

---

## Why ContextMemory

- **0 LLM write calls · 0 LLM read calls:** Deterministic `EdgeExtractor` v5 compiles conversations in microseconds; the C++20 core handles bi-temporal reconciliation, projections, and 6-channel hybrid retrieval with zero LLM latency.
- **Bare-metal Edge speed & tiny RAM:** **`2.51 ms` p50** at **50,000 cells / 100,000 entries**, **`0.34 ms` p50** at 10K cells, **`38.3 MB` SQ8 Int8 RAM** (`3.82×` smaller than float32, `0.990 Recall@10`), **`0.011 ms` incremental WAL**.
- **Proven accuracy across 2,448+ official questions:** **`82.80%` (414/500)** on **ALL 500/500 LongMemEval-S** with *zero LLMs and zero embeddings*, **`93.33%` (28/30)** with local `bge-base-en-v1.5`, **`92.06%`** any-evidence recall across **all 10 LoCoMo conversations**, **1.83×** self-hosted Supermemory `v0.0.9` on Gemini Helium (Low), and **3.23×** on CPU-only `gemma4:e2b`.
- **One local brain, every surface:** Python SDK, MCP stdio server, OpenAPI 3.1 HTTP server, CLI, Textual TUI HQ, and OpenAI/Ollama tool helpers, all backed by isolated, user-owned local journals.

---

## 60-Second Quickstart

Requirements: Python 3.11+ (prebuilt wheels for Linux, macOS, and Windows are attached to [Releases](https://github.com/1ens0r/contextmemory/releases/latest)). Ollama is optional (only needed if you want local LLM answers; memory itself works completely offline).

```bash
git clone https://github.com/1ens0r/contextmemory.git
cd contextmemory
uv sync
uv run contextmemory demo   # watch the brain work offline, zero model needed
```

Or auto-detect Ollama + embeddings and print a ready-to-paste MCP config:

```bash
uv run contextmemory setup --auto
uv run contextmemory doctor --mcp-config
```

### Python SDK (embedded, zero servers)

```python
from contextmemory import MemoryClient

with MemoryClient.connect("user_123", mode="edge") as brain:
    brain.add("I live in Seattle.", subject="user", predicate="location", object="Seattle")
    brain.add("I moved to Berlin.", subject="user", predicate="location", object="Berlin")

    report = brain.recall("Where do I live?")          # 0-LLM, sub-ms C++20 hybrid recall
    history = brain.timeline("user", "location")       # bi-temporal chain: Berlin -> Seattle
    profile = brain.profile()                          # durable static + recent dynamic facts
    answer, report = brain.ask("Where do I live?")     # grounded answer (+ reflect=True opt-in)
```

### MCP Server (Claude Code, Cursor, OpenCode, Antigravity, Cline)

Share **one local, user-owned memory brain** across every coding agent you use:

```json
{
  "mcpServers": {
    "contextmemory": {
      "command": "uv",
      "args": ["run", "--project", "/absolute/path/to/contextmemory",
               "contextmemory", "mcp", "--container", "brain"]
    }
  }
}
```

---

## Where ContextMemory Fits

Cloud coding agents already keep a small flat `MEMORY.md` inside their own walled garden. **ContextMemory solves what flat notes and heavy cloud memory SaaS cannot:**

1. **Embedded memory for agent builders:** Drop a single zero-server C++20 store into voice agents, support/CRM copilots, research agents, desktop apps, or games, with `container_tag` multi-tenancy, `2.5 ms` recall, and real GDPR `forget()`.
2. **One user-owned brain across every tool:** Share persistent context across Claude Code, Cursor, Antigravity, OpenCode, and local Ollama via MCP. No lock-in, no duplicated silos.
3. **Bi-temporal truth at scale:** Flat Markdown breaks past ~200 lines and piles up contradictory facts (`"we use Redis"` + `"we moved to Valkey"`). ContextMemory tracks `observed_at` × `valid_from/until`, supersedes functional slots automatically, and answers both *"what's true now?"* and *"what was true in Q1?"* (`timeline()`).
4. **Privacy-first & edge CPU ready:** Zero outbound calls, zero GPU required, tiny footprint (`0.16 MB` at 100 cells, `16.09 MB` at 10K cells, `80.65 MB` at 50K cells / 100K entries).

---

## Architecture at a Glance (ETMC v5)

```text
conversation / tool trace
          |
       CAPTURE      immutable episode + UTF-8-safe EpisodeSpans (no LLM)
          |
       EXTRACT      EdgeExtractor v5 (zero-LLM, µs), or optional LLMExtractor
          |
      RECONCILE     functional vs. multi-valued bi-temporal versioning (C++20)
          |
        RECALL      6-channel hybrid RRF: stemmed BM25 + SQ8 SIMD + IDF-gated
                    entities + projections + tags + temporal-proximity window
          |
         PACK       score-aware rerank + MMR + diversity + inline dates
          |
        ANSWER      any reader (Ollama / frontier), or honest abstention
```

- **C++20 core (`core/`, zero third-party deps):** 4×-unrolled AVX2 SQ8 Int8 SIMD + ARM64 NEON/DotProd runtime dispatch, zero-hash-allocation streaming top-K (`min-heap`), SleepGate anti-interference guard, `O(Δ)` incremental CRC32-framed WAL persistence (`save_incremental()`), atomic compaction on `forget()`/supersede, and timestamped backup of corrupt journals.
- **Python layer (`contextmemory/`):** Just 2 runtime dependencies (`httpx`, `textual`). Zero-LLM `EdgeExtractor` v5 (phatic filtering, media-caption attachment, coreference coalescing, atomic functional slots), multi-facet query decomposition, bidirectional Q→A span stitching, opt-in 1-step reflective recall (`reflect=True`), and `contextmemory.integrations`.
- **Deep dive:** [`docs/architecture/etmc-v5-frontier-edge-sota.md`](docs/architecture/etmc-v5-frontier-edge-sota.md).

---

## Surfaces

| Surface | Entry point | Tools / endpoints |
| --- | --- | --- |
| Python SDK | `contextmemory.MemoryClient.connect` | `add session remember_async flush forget search recall ask profile projection timeline save load` |
| MCP (stdio) | `contextmemory mcp --container brain` | `memory recall context profile timeline forget` |
| HTTP (OpenAPI 3.1) | `contextmemory serve --port 8765` | `GET health openapi.json graph metrics events profile timeline` · `POST ask recall memories forget` |
| CLI | `contextmemory <cmd>` | `chat demo ask ingest recall profile setup doctor serve mcp eval dims bench` |
| TUI HQ | `contextmemory` / `demo` | Brain, Timeline, Why, Models, Retrieval Live, Performance, Connections, Health, Profile, Setup |
| Integrations | `contextmemory.integrations` | `openai_tools handle_tool_call memory_context mcp_config_snippet` |

---

## One-Command Reproducible Benchmark (`cmbench.py`)

Download official datasets (LongMemEval, LoCoMo, BEAM-100K), run every contender serially with the same model and judge, and generate a portable Markdown report:

```bash
# Smoke test (~10% subsets, minutes)
python3 scripts/cmbench.py --model qwen3:4b --fast --yes

# Full head-to-head lineup (incl. Supermemory when SUPERMEMORY_API_KEY is set)
python3 scripts/cmbench.py --model qwen3:4b --with-supermemory \
  --suites all --systems contextmemory,supermemory,full-history --judge --yes
```

<details>
<summary><b>CLI flags & bare-metal CPU benchmark commands</b></summary>

```bash
# Diagnose your machine read-only
python3 scripts/cmbench.py --doctor

# Bare-metal C++20 SQ8 SIMD, RAM, WAL, and 50K-cell latency sweep
uv run python benchmarks/bench_edge_cpu.py --json-out benchmarks/results/edge_cpu_v5.json

# Verify C++20 core (26 tests, 150 checks) + pytest (154 tests) + ruff
./scripts/verify.sh
```

| Flag | Job |
| --- | --- |
| `--model / --base-url / --api-key` | the one reader for ALL systems |
| `--systems` | lineup (default `contextmemory,full-history`; `supermemory` auto-joins when ready) |
| `--suites` | `dims,bench,longmemeval,locomo,beam` or `all` |
| `--fast` (default) / `--full` | ~10% subsets vs full official sets |
| `--judge` | official-prompt LLM judge |
| `--timeout / --keep-going` | per-run timeout, continue on failure |
| `--no-pull / --no-install` | never download models / never pip-install |
| `--doctor / --check` | diagnose read-only / install + fetch data without running |

</details>

---

## Repository Map

```text
core/                 C++20 ETMC v5 engine + dependency-free tests (26 tests, 150 checks)
contextmemory/        API, EdgeExtractor v5, eval, MCP, HTTP, TUI, CLI, setup, integrations
tests/                154 automated tests (isolated from real user journals)
benchmarks/           official-protocol runners + bench_edge_cpu.py (data excluded from sdist)
docs/architecture/    design docs (etmc-v5-frontier-edge-sota.md is newest)
reports/runs/         dated reproducible run reports (2026-12-26 is newest)
scripts/verify.sh     one-command verification (C++ tests + pytest + ruff)
```

---

## Contributing & License

- Contributions welcome! See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CHANGELOG.md`](CHANGELOG.md), and [`SECURITY.md`](SECURITY.md).
- Licensed under the [**Apache License 2.0**](LICENSE).
