<div align="center">

<img width="1600" height="533" alt="image" src="https://github.com/user-attachments/assets/67ad9bce-94a9-43c3-97d4-f26d3d9231c3" />
                                                                                                                                
### Give your local model a memory that does not lie.

**A fast, temporal memory layer for Ollama, MCP agents, and AI applications.**

<br />

![Python](https://img.shields.io/badge/python-3.11%2B-8b9cff?style=flat-square)
![C++](https://img.shields.io/badge/core-C%2B%2B20-65e6b0?style=flat-square)
![Ollama](https://img.shields.io/badge/ollama-local-ffb86b?style=flat-square)
![MCP](https://img.shields.io/badge/MCP-ready-c9a7ff?style=flat-square)

<br />

*Your model is brilliant, fast, and forgetful.*

*ContextMemory is the quiet brain beside it.*

</div>

---

## Install

Requirements: Python 3.11+, a C++ compiler, CMake, Ninja. Ollama is
optional (needed only for live-model answers; memory itself works offline).

```bash
git clone https://github.com/1ens0r/contextmemory.git
cd contextmemory
uv sync
uv run contextmemory setup --auto      # zero-question Ollama + embed auto-config
uv run contextmemory doctor --mcp-config
```

`setup --auto` detects your local Ollama server, picks the best chat/extraction
and embedding model (`bge-base-en-v1.5`, `nomic-embed-text`, etc.), saves
`config.json`, and prints a copy-pasteable MCP client config for Claude Code,
Cursor, OpenCode, or Cline. Run `uv run contextmemory setup` for the interactive
wizard or `uv run contextmemory setup --show` to inspect the active config.

Verify the install:

```bash
./scripts/verify.sh   # C++ core tests + pytest + ruff
```

Windows note: `verify.sh` needs Git Bash. Native PowerShell equivalent:

```powershell
uv run pytest
uv run ruff check contextmemory tests
```

The C++ core compiles on MSVC 2022, GCC, and Clang (warning dialects are
per-toolchain in `core/CMakeLists.txt`). If a stale `build/` cache ever
fights you, delete it and re-run `uv sync`.

## One-command benchmark (any machine, any OS)

One command downloads everything, installs it, and runs every benchmark
**serially with the same model** — ContextMemory fully first, then
Supermemory, then the baselines — streaming progress live and writing a
portable Markdown report. Windows, macOS, Linux — only git and Python
3.11+ required:

```bash
# Linux / macOS
git clone https://github.com/1ens0r/contextmemory.git \
  && cd contextmemory \
  && python3 scripts/cmbench.py --model qwen3:4b --with-supermemory
```

```powershell
# Windows (PowerShell) — use `python`, not `py`
# (the Microsoft Store `py` shim fails on fresh installs).
# Backtick (`) is PowerShell's line continuation.
git clone https://github.com/1ens0r/contextmemory.git; `
  cd contextmemory; python scripts/cmbench.py --model qwen3:4b --with-supermemory
```

One-shot promise: if Ollama is down, cmbench starts `ollama serve`
itself; if the model is missing, it runs `ollama pull` itself
(`--no-pull` opts out). Diagnose any machine read-only first:

```bash
python scripts/cmbench.py --doctor
```

```bash
# The full official benchmark: every suite, full sets, head-to-head lineup
python scripts/cmbench.py --model qwen3:4b --with-supermemory \
  --suites all --systems contextmemory,supermemory,full-history \
  --judge --yes
```

```bash
# Smoke test first (~10%: 50 LME questions, 1 LoCoMo convo, 1 BEAM convo)
python scripts/cmbench.py --model qwen3:4b --fast --yes
```

Idempotent by design: installed packages are detected and skipped (never
reinstalled), datasets resume by existence check, and `--no-install` fails
fast instead of touching anything. Honest time guidance: the full run is
LLM-bound (hundreds of reader calls per system) — minutes on a GPU host,
hours on CPU-only Ollama. The `--fast` smoke gives the same tables and
the same `REPORT.md` contract in minutes.

What the command downloads (official sources only, URLs pinned in
`scripts/cmbench.py` and verified):

| Download | Official source |
| --- | --- |
| LongMemEval oracle + S | `huggingface.co/datasets/xiaowu0162/longmemeval-cleaned` (upstream README) |
| LoCoMo (10 convos) | `github.com/snap-research/locomo` (`data/locomo10.json`) |
| BEAM-100K | `huggingface.co/datasets/Mohammadta/BEAM` (CC-BY-SA-4.0) |
| Supermemory reference | `github.com/supermemoryai/supermemory` (+ official `supermemory` SDK pip) |
| ContextMemory | this repo (C++ core builds locally) |

What the command runs (5 phases, all visible live):

1. **ENV** — installs ContextMemory incl. the C++ core build.
2. **MODEL** — probes your reader (Ollama default), pulls `--model` on request.
3. **DATA** — fetches the table above with progress (skipped when present).
4. **RUN** — fixed order: `contextmemory` fully first, then `supermemory`,
   then baselines. `dims` + `bench` run **every** system separately;
   official suites share one replay runner and one judge.
5. **REPORT** — `reports/runs/cmbench-<ts>/` with `REPORT.md` (paste it into
   a PR), `summary.json`, and per-run logs.

| Flag | Job |
| --- | --- |
| `--model / --base-url / --api-key` | the one reader for ALL systems |
| `--systems` | lineup (default `contextmemory,full-history`; `supermemory` auto-joins when ready) |
| `--suites` | `dims,bench,longmemeval,locomo,beam` or `all` |
| `--fast` (default) / `--full` | ~10% subsets (50 LME Q · 1 LoCoMo convo · 1 BEAM convo) vs full official sets |
| `--judge` | official-style LLM judge for LongMemEval (judge model recorded in report) |
| `--timeout / --keep-going` | per-run timeout, don't stop on failure |
| `--no-pull / --no-install` | never download models / never pip-install (fail fast instead) |
| `--doctor` | read-only machine diagnosis (tools, Ollama, datasets, keys) |
| `--with-supermemory` | clone reference + install SDK; lineup join needs `SUPERMEMORY_API_KEY` |
| `--check` | install + probe + datasets only, run nothing |

Supermemory runs through `benchmarks/adapters/` on its **official SDK**
(`add` → poll `documents.get` to done → `search.memories`), answering
with the **same reader and prompt shape** as our engine. No key/package
means skipped-with-reason, never zeros.

How this stays unbiased (also printed in every `REPORT.md`): one rig, one
model, serial order, explicit system names (typos exit loudly), shared
judge, fail-closed third parties, side-by-side tables for every suite.

`REPORT.md` looks like this (portable, checkable):

```markdown
# cmbench report
**PASS** · 2026-09-08 05:20 UTC · model `qwen3:4b` · run order `contextmemory,supermemory,full-history`

| Run                  | Status | Time (s) | Result                    |
|---|---|---|---|
| bench:contextmemory  | ok     | 0.1      | ingest p50 0.043 ms; answer p50 0.202 ms |
| bench:supermemory    | ok     | 41.0     | ingest p50 812 ms; answer p50 640 ms      |
| longmemeval          | ok     | 412.0    | contextmemory: det 0.500  |
...
```

Metrics glossary: **det** = deterministic containment score (cheap lane);
**judge** = official-prompt LLM score (publish lane); **p50/p95** =
retrieval latency without any model; **tokens** = evidence packed per
query. Caveats travel with the report: same rig + same model or the
numbers mean nothing.

## Use it in 60 seconds

```bash
# Watch the brain work (offline scripted demo, no model needed)
uv run contextmemory demo

# Talk with memory (Ollama voice, ContextMemory brain)
uv run contextmemory chat --model qwen3:4b

# Shell-level memory: store, retrieve, profile — no model involved
uv run contextmemory ingest --turn 'user:I moved to Seattle.'
uv run contextmemory recall 'Where do I live?' --json
uv run contextmemory profile
```

```python
from contextmemory import MemoryClient
from contextmemory.integrations import handle_tool_call, memory_context, openai_tools

# One-line plug-and-play: loads AppConfig/env vars, auto-detects Ollama chat +
# embedding models, and falls back gracefully to offline lexical mode.
with MemoryClient.connect("user_123") as brain:
    brain.add("I live in Seattle.", subject="user", predicate="location", object="Seattle")
    report = brain.recall("Where do I live?")          # full-store hybrid retrieval + dates
    answer, report = brain.ask("Where do I live?")     # uses auto-detected reader
    history = brain.timeline("user", "location")       # bi-temporal version chain
    profile = brain.profile()                          # static (durable) + dynamic (recent)
    block = memory_context(brain, "Where do I live?")  # ready-to-inject <memory> prompt block
    tools = openai_tools()                             # drop-in OpenAI/Ollama tool schemas
```

Memory is scoped by **container**: a user, project, repo, or agent.
Pass `--container` (CLI/MCP/HTTP) or the tag (API). Distinct tags like
`user/1` and `user_1` never collide on disk. Switch containers in
the TUI with `C`.

## Surfaces

| Surface | Entry point | Tools / endpoints |
| --- | --- | --- |
| TUI HQ | `contextmemory` / `demo` | Brain, Timeline, Why, Models, Retrieval Live, Performance, Connections, Health, **Profile, Setup, Help** |
| CLI | `contextmemory <cmd>` | `chat demo ask ingest recall profile setup doctor serve mcp eval dims bench` |
| MCP (stdio) | `contextmemory mcp --container brain` | `memory recall context profile timeline forget` |
| HTTP | `contextmemory serve --port 8765` | `GET health openapi.json graph metrics events profile timeline` · `POST ask recall memories forget memories/{id}/forget` |
| Python | `contextmemory.MemoryClient.connect` | `add session remember_async flush forget search recall ask profile projection timeline save load` |
| Integrations | `contextmemory.integrations` | `openai_tools handle_tool_call memory_context mcp_config_snippet` |

MCP client config (OpenCode, Claude Code, Cursor, Cline — any MCP client):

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

## How the brain works

```text
conversation / tool trace
          |
       CAPTURE      immutable episode, cheap and lossless (no LLM)
          |
       EXTRACT      one LLM call per session → compact cells
                    (offline fallback: deterministic, model-free)
          |
      RECONCILE     dedup → version → project truth (C++, deterministic)
          |
        RECALL      bounded temporal query plan, no LLM
          |
         PACK       minimum-sufficient evidence under a token budget
          |
        ANSWER      Ollama, a frontier model, or your own reader —
                    or an honest "I don't have enough information"
```

**Three layers, three jobs (ETMC v5 Frontier & Edge SOTA — writeups: [`etmc-v5-frontier-edge-sota.md`](docs/architecture/etmc-v5-frontier-edge-sota.md) · [`edge-ai-cpu-sota.md`](docs/architecture/edge-ai-cpu-sota.md)):**

- **C++20 ETMC v5 core** (`core/`, zero third-party deps): immutable episodes,
  UTF-8-safe speaker-separated & table-header-preserving verbatim
  `EpisodeSpan`s (SleepGate anti-interference guard), functional vs.
  multi-valued bi-temporal cells (`observed_at` × `valid_from/until`), `O(1)`
  dynamic `StateProjection`s, **6-channel hybrid retrieval** (base-stem
  dual-token BM25 + **4×-unrolled AVX2/NEON SQ8 Int8 SIMD streaming top-K** +
  **IDF hub-gated entity adjacency** + bi-temporal projections + soft tags +
  **Temporal-Proximity Window Index** fused via score-aware RRF), 1–2 hop graph
  spreading activation, informational-density phatic guard, MMR + cross-session
  diversity packing, and **`O(Δ)` incremental WAL** persistence
  (`save_incremental()`).
- **Python layer** (`contextmemory/`): zero-LLM deterministic `EdgeExtractor` v5
  (`mode="edge"`, phatic filtering + media-caption attachment + intra-turn
  coreference coalescing + atomic functional slots), windowed `LLMExtractor`
  (`mode="auto"`), multi-facet query decomposition, bidirectional adjacent-span
  stitching, inline relative-date resolution, opt-in 1-step reflective recall
  (`reflect=True` / `FrontierMemorySystem`), `MemoryClient.connect()`,
  Ollama/OpenAI-compat clients, MCP, HTTP (OpenAPI 3.1), TUI, CLI, and
  `contextmemory.integrations`.
- **Evaluation rig** (`contextmemory/eval/`, `benchmarks/`): bare-metal edge
  hardware benchmark (`bench_edge_cpu.py`), LongMemEval-S/Oracle, LoCoMo, and
  BEAM-100K replay (cross-family judge + controlled `hybrid-rag` / `recency-8k`
  ablations), and custom dimensions (`write-precision`, `evolution`,
  `forgetting`).

**Plug-and-play Edge CPU-only & Frontier modes:**

```bash
uv run contextmemory setup --edge          # zero-LLM EdgeExtractor + SQ8 SIMD
uv run contextmemory doctor                # prints active SIMD backend (avx2-sq8)
uv run python benchmarks/bench_edge_cpu.py # SQ8 fidelity, RAM, WAL, 50K-cell sweep
```

```python
from contextmemory import MemoryClient

with MemoryClient.connect("edge-device", mode="edge") as brain:
    brain.session(sess)                                # microsecond compile + incremental WAL
    answer, report = brain.ask(question)               # zero-LLM read path (default)
    answer, report = brain.ask(question, reflect=True) # opt-in 1-step reflective recall
```

**Why it's fast and tiny on CPU.** Both the write path (`EdgeExtractor` v5) and
default read path call **zero LLMs**. 4×-unrolled AVX2 SQ8 Int8 SIMD +
zero-hash-allocation streaming top-K cuts vector RAM **3.82×** (`38.34 MB` vs
`146.48 MB` float32 at 50K × 768d, `rms_cos_err = 0.000393`, `Recall@10 = 0.990`),
hitting **0.086 ms** p50 at 100 cells, **0.340 ms** at 10,000 cells, and
**2.514 ms** at 50,000 cells / 100,000 indexed entries (**4.5×** faster than
ETMC v4, **8.1×** faster than ETMC v3). `save_incremental()` flushes deltas in
**0.011 ms p50** at 10K cells (**3,641×** faster than full 40.6 ms atomic
rewrite).

**Why it survives.** Journals commit via CRC32-framed records + `fsync`/`_commit`
under cross-process file locks, automatically compacting atomically on
in-place mutations (`forget()`, supersede, projection update) or every 64
appends. Corrupt journals are backed up with a timestamp (never silently wiped),
legacy float32 journals auto-migrate to SQ8 transparently, and the C++ suite
(**26 tests, 150 checks, 0 warnings**) is ASan/UBSan clean alongside **153
Python tests**.

## Benchmarks (honest numbers only)

Full evidence: [`reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md`](reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md)
· [`BENCHMARKS.md`](BENCHMARKS.md).
CPU-only host (Ryzen 7 5700G, no GPU, `avx2-sq8`, 768d `bge-base-en-v1.5`),
strictly cross-family judges, and zero vendor self-reports mixed into
head-to-head tables.

| Benchmark & Rig | **`contextmemory-edge` (ETMC v5, 0-LLM write)** | Head-to-Head Baseline | **ETMC v5 Margin** |
|---|---|---|---|
| **LongMemEval-S Frontier** (~115K tok/Q, `n=30`, `gpt-5.6-luna` / `deepseek-v4.1-flash#max`) | **0.9333 (28/30 · 5/6 cats `100%`)** | `hybrid-rag`: 0.8333 (25/30) | **+10.0 pts** (0-LLM write & read) |
| **LongMemEval-S ALL 500 Q Retrieval** (`470` answerable, **0 LLM, 0 embeds**, C++20) | **98.09% any / 94.89% ALL** (`4.17 ms`/Q, 98.4% cut) | `hybrid-rag`: 96.38% / 83.40% | **+11.49 pts ALL** (+22.3 multi-session) |
| **LoCoMo ALL 10 Convos Retrieval** (`1,978` QA, 0 LLM + `bge-base-en-v1.5`) | **92.06% any / 83.37% ALL** (**10–0 sweep**) | `hybrid-rag`: 86.25% / 76.19% | **+7.18 pts ALL** (+16.3 multi-hop) |
| **LongMemEval-Oracle Edge** (`n=12`, `gemma4:e2b` CPU / `deepseek-v4.1-flash#max`) | **0.9167 (11/12 · 4.8–27s ingest)** | `supermemory` (self-host): 0.4167 (1,645s) | **+50.0 pts (2.20×, 61×+ faster)** |
| **LoCoMo Convo 0 Edge** (199 QA, `gemma4:e2b` CPU / `qwen2.5:7b` judge) | **0.5226** (**0.579** QA · **0.703** temporal · **0.317** det) | ETMC v4: 0.3518 (`0.296` QA) · SM: 0.111 det | **+28.3 pts QA (1.96× v4 · 2.86× SM det)** |
| **BEAM-100K Edge** (100K tok, 10 abilities, `gemma4:e2b` / `qwen2.5:7b` rubric) | **0.4592** (**0.511** long-horizon · `21.9s` ing) | `recency-8k`: 0.3612 (`0.202` long-horizon) | **+9.8 pts overall (`2.53×` long-horizon)** |
| **`dims` Edge** (`evolution` / `forgetting` / `write-precision`, 13 probes, `gemma4:e2b`) | **1.000 (13/13: 5/5 · 3/3 · 5/5)** | `supermemory` (self-host): 0.615 (8/13) | **+38.5 pts** |
| **Bare-Metal CPU Scale** (50K cells / 100K entries, 768d SQ8 `avx2-sq8`) | **2.514 ms p50** (`38.3 MB` · WAL `0.011 ms`) | ETMC v4: 11.29 ms · ETMC v3: 20.38 ms | **4.5× v4 / 8.1× v3** |

*Caveats:* End-to-end LLM-judged runs (`LME-S n=30`, `LME-Oracle n=12`,
`BEAM-100K` convo 1, `LoCoMo` convo 0) are directional; full-dataset sweeps
(`500/500` LongMemEval-S + `10/10` LoCoMo = `2,448` evidenced questions) cover
100% of both official datasets. Full per-category tables, caveats, and
reproduction commands live in [`BENCHMARKS.md`](BENCHMARKS.md).

## ContextMemory vs the field

| Capability | ContextMemory | Supermemory (self-host) |
| --- | --- | --- |
| Local-first setup | `uv sync` + `setup` wizard, 294 KB wheel | single binary + wizard |
| Offline memory | yes (deterministic, model-free) | via local Ollama |
| Isolation | container tag | containerTag |
| Truth over time | validity windows, no-rewind projections | Updates/Extends/Derives |
| Read latency | sub-ms deterministic path (measured) | ~50 ms profiles (self-report) |
| MCP / HTTP / CLI / SDK / TUI | 6 tools · 9 endpoints · 11 commands · SDK · HQ | MCP + plugins · full API · dashboard |
| Deps to operate | 2 Python pkgs, no vector DB | embedded engine, zero-config |
| Connectors / RAG / files | out of scope (memory ≠ RAG) | Drive/Gmail/Notion/GitHub, SuperRAG |

Pick ContextMemory when you want a dependency-free, auditable,
crash-safe memory core beside your own model and stack. Pick a platform
when you want hosted connectors and file pipelines today.

## Repository map

```text
core/                 C++20 ETMC v5 engine + dependency-free tests (26 tests, 150 checks)
contextmemory/        API, engine (EdgeExtractor v5), eval, MCP, HTTP, TUI, CLI, setup, integrations
tests/                153 automated tests (isolated from real journals)
benchmarks/           official-protocol runs + bench_edge_cpu.py (data excluded from sdist)
docs/architecture/    current design (etmc-v5-frontier-edge-sota.md is newest)
docs/research/        durable synthesis (frontier-memory-benchmarks.md)
reports/runs/         dated run evidence (2026-12-25-etmc-v5-frontier-edge-sota.md is newest)
scripts/verify.sh     one-command verification (C++ tests + pytest + ruff)
```

## License

Apache-2.0.
