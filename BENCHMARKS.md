# Benchmark Results

**Latest run: 2026-12-25 (ETMC v5 / `v0.5.0` — Frontier & Edge CPU-Only SOTA) · zero-dependency C++20 core (4×-unrolled AVX2/NEON SQ8 SIMD + zero-hash streaming top-K + 6-channel hybrid retrieval with Temporal-Proximity & IDF Hub-Entity Gating + incremental WAL + zero-LLM `EdgeExtractor` v5)**

Architecture writeup: [`docs/architecture/etmc-v5-frontier-edge-sota.md`](docs/architecture/etmc-v5-frontier-edge-sota.md)
· Latest run report: [`reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md`](reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md)
· Prior architecture: [`docs/architecture/edge-ai-cpu-sota.md`](docs/architecture/edge-ai-cpu-sota.md) · [`etmc-v3-sota-architecture.md`](docs/architecture/etmc-v3-sota-architecture.md)
· Prior runs: [`2026-12-25-gemma4-e2b-vs-supermemory.md`](reports/runs/2026-12-25-gemma4-e2b-vs-supermemory.md) · [`2026-12-23-etmc-v4-edge-cpu-sota.md`](reports/runs/2026-12-23-etmc-v4-edge-cpu-sota.md)

---

## 1. Frontier LongMemEval-S (~48 Sessions / ~115K Tokens per Question)

Stratified `n=30` (5 per question type, all 6 categories), same reader (`opencode-go/gpt-5.6-luna`), same cross-family judge (`opencode-go/deepseek-v4.1-flash#max`), same embeddings (`bge-base-en-v1.5`).

| System | Write LLM | Read LLM | **Judged (`n=30`)** | `knowledge-update` | `single-session-assistant` | `single-session-preference` | `single-session-user` | `temporal-reasoning` | `multi-session` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`contextmemory-edge` (ETMC v5)** | **0** | **0** (+1 ans) | **0.9333 (28/30)** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **0.60** |
| **`contextmemory-frontier` (`reflect=True`)** | **0** | 0–1 (+1 ans) | **0.9333 (28/30)** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **0.60** |
| `hybrid-rag` (controlled baseline) | 0 | 0 (+1 ans) | 0.8333 (25/30) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | 0.40 |

- **+10.0 pts** over controlled `hybrid-rag` with **ZERO LLM write calls and ZERO LLM read calls** (`98.4%` context compression on ~115K-token haystacks).

---

## 2. Full-Dataset Zero-LLM Retrieval Sweeps (2,448 Questions, Zero Subsampling)

| Benchmark (100% of official dataset) | Metric | **`contextmemory-edge` (ETMC v5)** | `hybrid-rag` (controlled) | **ETMC v5 Margin** |
|---|---|---|---|---|
| **LongMemEval-S — ALL 500 Q** (`470` answerable, **0 LLM, 0 embeds**, C++20) | Any-Session / **ALL-`has_answer` Recall** | **98.09% / 94.89%** (`92.34%` all `ans_sids`) | 96.38% / 83.40% (`80.64%` all `ans_sids`) | **+11.49 pts ALL** |
| ↳ `multi-session` (`n=121`) / `temporal` (`n=127`) / `knowledge-update` (`n=72`) | ALL-`has_answer` Recall | **90.08% / 94.49% / 98.61%** | 67.77% / 81.10% / 87.50% | **+22.3 / +13.4 / +11.1 pts** |
| ↳ Context compression & CPU speed | Packed tokens / Recall latency | **1,946 tok (`98.41%` cut) · `4.17 ms`/Q** | 1,045 tok · `3.85 ms`/Q | 115K-tok haystack on CPU |
| **LoCoMo — ALL 10 Convos** (`1,978` evidenced QA, 0 LLM + `bge-base-en-v1.5`) | Any-Evidence / **ALL-Evidence Recall** | **92.06% / 83.37%** (**10–0 convo sweep**) | 86.25% / 76.19% | **+5.81 / +7.18 pts** |
| ↳ Cat 1 Multi-hop (`n=282`) / Cat 2 Temporal (`n=320`) / Cat 4 Single-hop (`n=841`) | ALL-Evidence Recall | **54.26% / 93.13% / 91.80%** | 37.94% / 86.25% / 86.56% | **+16.3 / +6.9 / +5.2 pts** |
| ↳ Stored cells across all 10 convos | Index footprint | **5,163 cells** | 5,880 cells | **−12.2% leaner** |

---

## 3. Edge CPU-Only Head-to-Head (`gemma4:e2b`, Zero-LLM Write Path, No GPU)

### A. LongMemEval-Oracle & `dims` vs Self-Hosted Supermemory (`gemma4:e2b`)

| Suite / Metric | **`contextmemory-edge` (ETMC v5)** | `contextmemory-edge` (ETMC v4) | `supermemory` (self-host, `gemma4:e2b`) | **ETMC v5 Margin** |
|---|---|---|---|---|
| **LongMemEval-Oracle** (`n=12`, `deepseek-v4.1-flash#max` judge) | **0.9167 (11/12)** | 0.5833 (7/12) | 0.4167 (5/12) | **+50.0 pts (2.20× SM)** |
| **LongMemEval-Oracle** (`n=12`, local `qwen2.5:7b` judge) | **0.7500 (9/12)** (`100%` factual) | 0.5833 (7/12) | — | **+16.7 pts vs v4** |
| **LongMemEval-Oracle Ingest** (19 sessions) | **4.8 s** (cached emb) / **27.0 s** (cold) | 26.6 s | 1,645.2 s (27.4 min) | **61×–342× faster** |
| **`dims` Overall** (13 probes: `evo` / `fgt` / `wp`) | **1.000 (13/13: 5/5 · 3/3 · 5/5)** | 1.000 (13/13) | 0.615 (8/13: 3/5 · 0/3 · 5/5) | **+38.5 pts** |

### B. LoCoMo Convo 0 Full 199 QA (`gemma4:e2b`, Cross-Family `qwen2.5:7b` Judge)

| System (`gemma4:e2b` CPU-only) | Det Overall | **7B Judge Overall** | **7B Judge QA (Cat 1–4)** | Cat 1 | **Cat 2 (Temporal)** | Cat 3 | **Cat 4 (Single-hop)** | Cat 5 (Adv) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`contextmemory-edge` (ETMC v5)** | **0.317 (63/199)** | **0.5226 (104/199)** | **0.5789 (88/152)** | **0.250** | **0.703 (26/37)** | **0.231** | **0.729 (51/70)** | 0.340 |
| `contextmemory-edge` (ETMC v4) | 0.236 (47/199) | 0.3518 (70/199) | 0.2961 (45/152) | 0.156 | 0.270 (10/37) | 0.077 | 0.414 (29/70) | **0.532** |
| `supermemory` (self-host, `qwen2.5:1.5b`) | 0.111 (22/199) | — | — | — | — | — | — | — |

### C. BEAM-100K (`100K` Tokens, 19 Sessions, All 10 Official Abilities, `gemma4:e2b` + `qwen2.5:7b` Official Rubric Judge)

| System (`gemma4:e2b` CPU-only) | Ingest | **Overall (20 probes)** | **Long-Horizon (8 non-tail)** | `temporal` | `info_extract` | `event_order` | `multi_sess` | `pref_follow` | `inst_follow` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`contextmemory-edge` (ETMC v5)** | **21.9 s** | **0.4592** | **0.511 (`2.53×`)** | **0.625** | **0.541** | **0.500** | **0.500** | **1.000** | **0.500** |
| `recency-8k` (baseline) | 0.0 s | 0.3612 | 0.202 | 0.000 | 0.000 | 0.050 | 0.125 | 0.750 | 0.250 |

---

## 4. Bare-Metal C++20 Edge Hardware Benchmark (`benchmarks/results/edge_cpu_v5.json`)

**SQ8 Int8 quantization fidelity (1,000 × 768d unit vectors, 40 queries, `avx2-sq8`):**
- `rms_cos_err`: **`0.000393`** · `max_cos_err`: **`0.001058`** · `Recall@10`: **`0.990`** · compression: **`3.82×`** (`0.767 MB` vs `2.93 MB` f32)

| Cells | Indexed Entries | Needle Found | Ingest / cell | **ETMC v5 Hit p50 / p95** | ETMC v4 Hit p50 | SQ8 Vec RAM (vs f32) | Total Store RAM | Disk Journal |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | 200 | **True** | 0.0190 ms | **0.086 / 0.111 ms** | 0.021 ms | 0.08 MB (0.29 MB) | 0.16 MB | 0.13 MB |
| 500 | 1,000 | **True** | 0.0160 ms | **0.148 / 0.193 ms** | 0.072 ms | 0.38 MB (1.46 MB) | 0.80 MB | 0.65 MB |
| 2,000 | 4,000 | **True** | 0.0164 ms | **0.196 / 0.322 ms** | 0.275 ms | 1.53 MB (5.86 MB) | 3.21 MB | 2.63 MB |
| 10,000 | 20,000 | **True** | 0.0197 ms | **0.340 / 0.652 ms** | 1.343 ms | **7.67 MB** (29.30 MB) | 16.09 MB | 13.16 MB |
| **50,000** | **100,000** | **True** | **0.0213 ms** | **2.514 / 2.695 ms** (**4.5× v4 / 8.1× v3**) | 11.29 ms | **38.34 MB** (146.48 MB) | **80.65 MB** | **66.04 MB** |

*Incremental WAL flush at 10,000 cells:* `save_incremental()` p50 **`0.011 ms`** (p95 `0.015 ms`) vs full atomic `save()` **`40.64 ms`** (**`3,641.5×` faster**).

---

## Rig & Caveats

| Field | Value |
|---|---|
| Hardware | AMD Ryzen 7 5700G (8C/16T), 32 GB RAM — **no GPU** |
| OS / runtime | Debian Linux x86_64, Python 3.13.5, GCC 14.2.0, SIMD backend: **`avx2-sq8`** (ARM64 NEON/DotProd compiled & tested in CI) |
| Edge / Local Models | `gemma4:e2b` (Ollama `v0.40.25` on `:11435`), `qwen2.5:7b` (local cross-family judge), `bge-base-en-v1.5` (768d embeddings) |
| Frontier Models (LME-S) | `opencode-go/gpt-5.6-luna` (reader) + `opencode-go/deepseek-v4.1-flash#max` (independent cross-family judge) |
| Third-Party Contender | Self-hosted `supermemory-server` `v0.0.8` + SDK `supermemory==3.62.0` (`0` timeouts / `0` failed docs) |

- **Caveats:** LLM-judged subsets (`LME-S n=30`, `LME-Oracle n=12`, `BEAM-100K` convo 1 = 20 probes, `LoCoMo` convo 0 = 199 QA) are directional; the full-dataset retrieval sweeps (`500/500` LongMemEval-S + `10/10` LoCoMo = `2,448` evidenced questions) validate 100% of both official datasets without subsampling. Deterministic C++ timings are always reported separately from LLM timings, and external vendor cloud self-reports are never mixed into head-to-head tables.

## Reproduce

```bash
./scripts/verify.sh
uv run python benchmarks/bench_edge_cpu.py --json-out benchmarks/results/edge_cpu_v5.json
uv run python benchmarks/run_official.py longmemeval --dataset s --n 30 --judge --workers 6 \
  --systems contextmemory-edge contextmemory-frontier hybrid-rag \
  --reader-model <reader> --judge-model <judge>
uv run python benchmarks/run_official.py locomo --convos 0 \
  --systems contextmemory-edge \
  --reader-base-url http://127.0.0.1:11435 --reader-model gemma4:e2b \
  --judge-base-url http://localhost:11434 --judge-model qwen2.5:7b
uv run --with pandas --with pyarrow python benchmarks/run_official.py beam \
  --bucket 100K --convos 0 --systems contextmemory-edge recency-8k \
  --reader-base-url http://127.0.0.1:11435 --reader-model gemma4:e2b \
  --judge-base-url http://localhost:11434 --judge-model qwen2.5:7b
```

## Historical Progression

| Date | Milestone | Result |
|---|---|---|
| 2026-09-29 | Pre-overhaul baseline | LME 1.5B `0.083` · LoCoMo `0.186` · `dims` evo `0.400` / fgt `0.333` |
| 2026-12-22 | ETMC v2 flagship overhaul | LME 1.5B `0.583` / 7B `0.167` · `dims` `13/13` · 10K-cell p50 `1.75 ms` |
| 2026-12-23 | ETMC v3 | LME 7B `0.583` (+25 pts vs RAG, 7× SM) · `dims` `13/13` · 50K-cell p50 `20.38 ms` |
| 2026-12-23 | ETMC v4 Edge CPU-Only | LME 7B `0.667` (1.5B) / `0.583` (`gemma4:e2b`) · LoCoMo `0.236` det (`0.352` 7B judge) · SQ8 `3.82×` · 50K-cell p50 `11.29 ms` · WAL `0.011 ms` |
| **2026-12-25** | **ETMC v5 (`v0.5.0`) Frontier & Edge SOTA** | **LME-S Frontier `0.9333` (28/30, 5/6 cats `100%`, +10 pts vs `hybrid-rag`) · Full 500-Q LME-S zero-LLM recall `98.09%` any / `94.89%` ALL (+11.5 pts) · Full 10-convo LoCoMo recall `92.06%` any / `83.37%` ALL (10–0 sweep) · Edge `gemma4:e2b` LME-Oracle `0.9167` (2.20× SM) · LoCoMo `0.5226` 7B judge (`0.5789` QA, `0.703` temporal, `0.317` det = 2.86× SM) · BEAM-100K `0.4592` (`2.53×` long-horizon vs `recency-8k`) · `dims` `13/13` · 50K-cell p50 `2.514 ms` (`4.5×` v4 / `8.1×` v3)** |
