# Benchmark Results

**Latest run: 2026-12-23 (ETMC v4 — Edge AI CPU-Only SOTA) · zero-dependency C++20 core (SQ8 Int8 AVX2/NEON SIMD + incremental WAL + stemmed BM25 + dual-granularity EpisodeSpans + SleepGate + zero-LLM `EdgeExtractor`)**

Edge architecture writeup: [`docs/architecture/edge-ai-cpu-sota.md`](docs/architecture/edge-ai-cpu-sota.md)
· Latest run report: [`reports/runs/2026-12-23-etmc-v4-edge-cpu-sota.md`](reports/runs/2026-12-23-etmc-v4-edge-cpu-sota.md)
· Prior writeup (ETMC v3): [`docs/architecture/etmc-v3-sota-architecture.md`](docs/architecture/etmc-v3-sota-architecture.md)
· Prior runs: [`2026-12-23-etmc-v3-sota.md`](reports/runs/2026-12-23-etmc-v3-sota.md)
· [`2026-12-22-flagship-overhaul.md`](reports/runs/2026-12-22-flagship-overhaul.md)

## Head-to-Head on `gemma4:e2b` (2026-12-25, CPU-Only, Judge: `opencode-go/deepseek-v4.1-flash#max`)

Both systems ran on the same rig with **`gemma4:e2b`** (`think=False`, Ollama `v0.40.25`), isolated containers per scenario/instance, and **0 timeouts / 0 failed docs** on Supermemory (`v0.0.8`, SDK `3.62.0`). Full report: [`reports/runs/2026-12-25-gemma4-e2b-vs-supermemory.md`](reports/runs/2026-12-25-gemma4-e2b-vs-supermemory.md). Artifact: [`benchmarks/results/longmemeval_20261225-174400.json`](benchmarks/results/longmemeval_20261225-174400.json).

| Suite / Metric | **`contextmemory-edge` (`gemma4:e2b`)** | `supermemory` (`gemma4:e2b`, self-host) | Margin |
|---|---|---|---|
| **LongMemEval** (n=12, **`deepseek-v4.1-flash#max`** judge) | **0.5833 (7/12)** | 0.4167 (5/12) | **+16.7 pts (1.40×)** |
| **LongMemEval** (n=12, Det Exact) | **0.4167 (5/12)** | 0.0833 (1/12) | **+33.3 pts (5.00×)** |
| **LongMemEval Ingest (19 sessions)** | **26.6 s** | 1,645.2 s (27.4 min) | **61.8× faster** |
| **LongMemEval Answer (12 Q)** | 47.7 s (**3.98 s/Q**) | 44.1 s *(3 instant abstentions; 4.88 s/Q on 9 real answers)* | **1.23× faster** / real Q |
| **`dims` Overall** (13 probes) | **1.000 (13/13)** | 0.615 (8/13) | **+38.5 pts** |
| `dims` `evolution` / `forgetting` / `write-precision` | **5/5 · 3/3 · 5/5** | 3/5 · 0/3 · 5/5 | — |

*Note: Judge scores above use `opencode-go/deepseek-v4.1-flash#max` (distinct from the `qwen2.5:7b`-judged rows below). On LME, `supermemory` won `single-session-preference` (`2/2` vs `0/2`) while `contextmemory-edge` led `knowledge-update` (`1/2` vs `0/2`), `single-session-user` (`2/2` vs `1/2`), and `temporal-reasoning` (`2/2` vs `0/2`); both tied `single-session-assistant` (`2/2`) and `multi-session` (`0/2`). 3/19 Supermemory LME sessions finalized with `0 memories`.*

## Headline (Edge CPU-Only — 2026-12-23, Strict `qwen2.5:7b` Judge)

| Suite | **`contextmemory-edge` (ETMC v4, `qwen2.5:1.5b`)** | **`contextmemory-edge` (ETMC v4, `gemma4:e2b`)** | `contextmemory` (ETMC v3, 7B extract) | `hybrid-rag` (1.5B / `gemma4:e2b`) | Supermemory (self-host) | `full-history` |
|---|---|---|---|---|---|---|
| **LongMemEval** (n=12, **Strict 7B Judge**) | **0.667 (8/12)** | **0.583 (7/12)** | 0.583 (7/12) | 0.333 / 0.500 | 0.083 (1/12) | 0.583 (7/12) |
| **LongMemEval** (n=12, Det Exact) | **0.417 (5/12)** | **0.417 (5/12)** | 0.333 (4/12) | 0.333 / 0.250 | 0.083 (1/12) | 0.333 (4/12) |
| **LongMemEval Ingest (s)** | **27.9 s** (**176×** faster) | **28.4 s** (**173×** faster) | 4922.8 s | 20.2 s / 19.4 s | 4446.0 s | 0.0 s |
| **LongMemEval Answer (s)** | 70.8 s | **52.8 s (4.4 s/Q)** | 62.8 s | 61.8 s / 40.2 s | 14.8 s | 738.0 s (**14.0× slower**) |
| **`dims`** (`evo` / `fgt` / `wp`, 13 probes) | **1.000 (13/13)** | **1.000 (13/13)** | **1.000 (13/13)** | **1.000 (13/13)** | 0.846 (11/13) | 0.769 (10/13) |
| **LoCoMo** (convo 0, 199 QA, det overall) | 0.131 (qa 0.145, adv 0.085) | **0.236 (47/199 · qa 0.158, adv 0.489)** | 0.151 (qa 0.197, adv 0.000) | 0.156 (w/ guard) | 0.111 (qa 0.072, adv 0.234) | — |
| **LoCoMo Ingest (s)** | **15 s** (**217×** faster) | **16 s** (**204×** faster) | 3256 s | 6–7 s | — | — |
| **SQ8 Vector RAM (50K × 768d)** | **38.34 MB** (vs 146.48 MB f32, **3.82×**) | **38.34 MB** | 146.48 MB | — | — | — |
| **50K cells / 100K entries hit p50** | **11.29 ms** (p95 12.51 ms) | **11.29 ms** | 20.38 ms | — | — | — |
| **`save_incremental()` p50 (@10K cells)** | **0.011 ms** (**3,765×** vs 40.4 ms full save) | **0.011 ms** | 40.4 ms | — | — | — |

## Rig

| Field | Value |
|---|---|
| Hardware | AMD Ryzen 7 5700G (8C/16T), 32 GB RAM — **no GPU** |
| OS / runtime | Debian, Python 3.13.5, GCC 14.2.0, SIMD backend: **`avx2-sq8`** (ARM64 NEON/DotProd compiled in `core/src/index.cpp`) |
| Edge Readers | `gemma4:e2b` (Ollama `v0.40.25` user-space on `:11435`), `qwen2.5:1.5b` (986 MB), `qwen3.5:4b` (3.3 GB), `qwen3.5:2b` (2.7 GB) |
| Strict Judge (ALL LongMemEval + LoCoMo 7B runs) | `qwen2.5:7b` |
| Embeddings | `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest` (768d) |
| Contender | `supermemory-server` v0.0.8 + official SDK `supermemory==3.62.0` (`Xenova/bge-base-en-v1.5`, 768d) |

## Bare-Metal Edge Hardware Benchmark (`benchmarks/results/edge_cpu_v4.json`)

**SQ8 Int8 quantization fidelity (1,000 × 768d unit vectors, 40 queries, `avx2-sq8`):**
- `rms_cos_err`: **`0.000393`** · `max_cos_err`: **`0.001058`** · `Recall@10`: **`0.990`** · compression: **`3.82×`** (`0.767 MB` vs `2.93 MB` f32)

| Cells | Indexed Entries | Needle Found | Ingest/cell | Hit p50 / p95 | SQ8 Vec RAM (vs f32) | Total Store RAM | Disk Journal |
|---|---|---|---|---|---|---|---|
| 100 | 200 | **True** | 0.0163 ms | **0.021 / 0.033 ms** | 0.08 MB (0.29 MB) | 0.16 MB | 0.13 MB |
| 500 | 1,000 | **True** | 0.0146 ms | **0.072 / 0.088 ms** | 0.38 MB (1.46 MB) | 0.80 MB | 0.65 MB |
| 2,000 | 4,000 | **True** | 0.0149 ms | **0.275 / 0.570 ms** | 1.53 MB (5.86 MB) | 3.21 MB | 2.63 MB |
| 10,000 | 20,000 | **True** | 0.0177 ms | **1.343 / 2.485 ms** | **7.67 MB** (29.30 MB) | 16.09 MB | 13.16 MB |
| **50,000** | **100,000** | **True** | **0.0184 ms** | **11.29 / 12.51 ms** | **38.34 MB** (146.48 MB) | **80.65 MB** | **66.04 MB** |

*Incremental WAL flush at 10,000 cells:* `save_incremental()` p50 **`0.011 ms`** (p95 `0.019 ms`) vs full atomic `save()` **`40.40 ms`** (**`3,765.6×` faster**).

## LongMemEval All-Model Comparison (n=12 Stratified, Strict `qwen2.5:7b` Judge)

| System | Reader | Extract | Det Exact | **Strict 7B Judge** | Ingest (s) | Answer (s) |
|---|---|---|---|---|---|---|
| **`contextmemory-edge` (ETMC v4)** | `qwen2.5:1.5b` | Zero-LLM | **0.417 (5/12)** | **0.667 (8/12)** | **27.9 s** | 70.8 s |
| **`contextmemory-edge` (ETMC v4)** | **`gemma4:e2b`** (`think=False`) | Zero-LLM | **0.417 (5/12)** | **0.583 (7/12)** | **28.4 s** | **52.8 s** |
| `contextmemory-edge` (ETMC v4) | `gemma4:e2b` (`--think`) | Zero-LLM | 0.417 (5/12) | 0.583 (7/12) | 31.8 s | 351.4 s |
| `contextmemory` (ETMC v3) | `qwen2.5:1.5b` | `qwen2.5:7b` | 0.333 (4/12) | 0.583 (7/12) | 4922.8 s | 62.8 s |
| `full-history` | `qwen2.5:1.5b` | None | 0.333 (4/12) | 0.583 (7/12) | 0.0 s | 738.0 s |
| `hybrid-rag` | `qwen3.5:4b` | None | 0.417 (5/12) | 0.583 (7/12) | 22.2 s | 283.8 s |
| `contextmemory-edge` (ETMC v4) | `qwen3.5:4b` | Zero-LLM | 0.333 (4/12) | 0.500 (6/12) | 27.9 s | 259.5 s |
| `hybrid-rag` | `gemma4:e2b` | None | 0.250 (3/12) | 0.500 (6/12) | 19.4 s | 40.2 s |
| `hybrid-rag` | `qwen2.5:1.5b` | None | 0.333 (4/12) | 0.333 (4/12) | 20.2 s | 61.8 s |
| `contextmemory` (ETMC v2) | `qwen2.5:1.5b` | `qwen2.5:7b` | 0.083 (1/12) | 0.167 (2/12) | 3435.9 s | 29.8 s |
| Supermemory (self-host) | `qwen2.5:1.5b` | `qwen2.5:7b` | 0.083 (1/12) | 0.083 (1/12) | 4446.0 s | 14.8 s |

## LoCoMo (Convo 0, 199 QA, Real Session Timestamps)

| System | Reader | Ingest (s) | **Det Overall** | Det QA (cat 1–4) | **Det Adv (cat 5)** | 7B Judge Overall (QA / Adv) |
|---|---|---|---|---|---|---|
| **`contextmemory-edge` (ETMC v4)** | **`gemma4:e2b`** | **16 s** | **0.236 (47/199)** | 0.158 | **0.489 (23/47)** | — |
| `contextmemory-edge` (ETMC v4) | `qwen2.5:1.5b` | **15 s** | 0.131 (26/199) | 0.145 | 0.085 | 0.261 (0.309 / 0.106) |
| `contextmemory` (ETMC v3, pre-guard) | `qwen2.5:1.5b` | 3256 s | 0.151 (30/199) | **0.197** | 0.000 | 0.302 (**0.388** / 0.021) |
| `hybrid-rag` (+ grounding guard) | `qwen2.5:1.5b` | 6 s | 0.156 (31/199) | **0.197** | 0.021 | — |
| Pre-overhaul (2026-09-30) | `qwen2.5:1.5b` | — | 0.136 | 0.066 | 0.362 | — |
| Supermemory (2026-09-29) | `qwen2.5:1.5b` | — | 0.111 | 0.072 | 0.234 | — |

## Caveats

- Small samples (`LME n=12`, `dims n=13`, 1 LoCoMo convo) on CPU-only hardware: directional, not statistically definitive.
- Deterministic core latency (`bench_edge_cpu.py`, zero LLM calls) is always reported separately from reader/judge/embedding wall-clock time.
- `gemma4:e2b` requires Ollama newer than `0.30.7` (run on user-space Ollama `v0.40.25`, port `11435`).
- ARM64 NEON/DotProd code paths (`core/src/index.cpp`) have not yet been timed on physical ARM64 hardware.

## Reproduce

```bash
uv run contextmemory doctor
uv run python benchmarks/bench_edge_cpu.py --json-out benchmarks/results/edge_cpu_v4.json
uv run contextmemory dims --system contextmemory-edge \
  --reader-api-base http://127.0.0.1:11435 --reader-model gemma4:e2b
uv run python benchmarks/run_official.py longmemeval --n 12 \
  --systems contextmemory-edge hybrid-rag --judge \
  --reader-base-url http://127.0.0.1:11435 --reader-model gemma4:e2b \
  --judge-base-url http://localhost:11434 --judge-model qwen2.5:7b
uv run python benchmarks/run_official.py locomo --convos 0 \
  --systems contextmemory-edge \
  --reader-base-url http://127.0.0.1:11435 --reader-model gemma4:e2b
```

## Historical runs

| Date | Suite | Result |
|---|---|---|
| 2026-09-07 | bench (Windows) | ingest p50 0.079 ms, answer p50 0.129 ms |
| 2026-09-29 | head-to-head, pre-fix | LME 1.5B 0.083 · LoCoMo 0.186 · dims evo 0.400 / fgt 0.333 |
| 2026-09-30 | extraction windowing | LME 1.5B 0.583 · LoCoMo 0.136 (qa 0.066) · dims evo 0.400 / fgt 0.333 |
| 2026-12-22 | flagship overhaul (ETMC v2) | LME 1.5B 0.583 / 7B 0.167 · dims 13/13 · 10K-cell p50 1.75 ms |
| 2026-12-23 | ETMC v3 | LME 7B 0.583 (+25 pts vs RAG, 7× SM) · dims 13/13 · 50K-cell p50 20.38 ms |
| **2026-12-23** | **ETMC v4 Edge CPU-Only** | **LME 7B 0.667 (`qwen2.5:1.5b`, 27.9s) / 0.583 (`gemma4:e2b`, 52.8s ans) · LoCoMo `0.236` (`adv 0.489`, 16s ingest) · dims 13/13 · SQ8 3.82× RAM · 50K-cell p50 11.29 ms · WAL 0.011 ms** |
| **2026-12-25** | **`gemma4:e2b` vs Supermemory (`deepseek-v4.1-flash#max` judge)** | **LME `0.5833` (7/12, 26.6s ing) vs SM `0.4167` (5/12, 1645.2s ing, 0 timeouts) · Det `0.417` vs `0.083` · `dims` `13/13` vs `8/13`** |
