# T001 — Beat Frontier Memory Layers (COMPLETED — ETMC v5 / `v0.5.0`)

**Completed:** 2026-12-25
**Release:** `v0.5.0`
**Architecture:** [`docs/architecture/etmc-v5-frontier-edge-sota.md`](../../docs/architecture/etmc-v5-frontier-edge-sota.md)
**Final Run Report:** [`reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md`](../../reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md)

## Objective

Build ContextMemory into a model-agnostic, local-friendly memory layer that:
1. Beats or matches frontier memory systems head-to-head on standard conversational benchmarks (LongMemEval-S/Oracle, LoCoMo, BEAM-100K) on shared rigs with identical readers and independent cross-family judges.
2. Dominates where production memory layers fail: write precision, bi-temporal evolution, forgetting, and bare-metal deterministic sub-millisecond retrieval.

## Final Verified Outcomes (ETMC v5 / `v0.5.0`)

1. **Frontier LongMemEval-S (~48 sessions / ~115K tokens/Q, `n=30`, `gpt-5.6-luna` / `deepseek-v4.1-flash#max`):**
   - `contextmemory-edge` (ZERO-LLM write, ZERO-LLM read): **`0.9333` (`28/30`, 100% on 5 of 6 categories)** vs controlled `hybrid-rag` `0.8333` (`25/30`, **+10.0 pts**).
   - `contextmemory-frontier` (`reflect=True`): **`0.9333` (`28/30`)**.
2. **Full-Dataset Zero-LLM Retrieval Sweeps (2,448 official questions, zero subsampling):**
   - **LongMemEval-S ALL 500 Q (`470` answerable, 0 LLM, 0 embeds):** **`98.09%`** any / **`94.89%`** ALL-`has_answer` vs `hybrid-rag` `96.38%` / `83.40%` (**+11.49 pts ALL**, `+22.31 pts` multi-session, `+13.39 pts` temporal) at `4.17 ms`/Q and `98.41%` context cut.
   - **LoCoMo ALL 10 convos (`1,978` evidenced QA, 0 LLM + `bge-base-en-v1.5`):** **`92.06%`** any / **`83.37%`** ALL vs `hybrid-rag` `86.25%` / `76.19%` (**10–0 sweep** across all 10 convos and all 5 categories, `+16.32 pts` Cat 1 multi-hop ALL, `93.13%` Cat 2 temporal, `12.2%` fewer stored cells).
3. **Edge CPU-Only Head-to-Head (`gemma4:e2b`, zero-LLM write path):**
   - **`dims` (`evolution` / `forgetting` / `write-precision`):** **`1.000` (`13/13`: 5/5 · 3/3 · 5/5)** vs self-hosted Supermemory `0.615` (`8/13`).
   - **LongMemEval-Oracle (`n=12`):** **`0.9167` (`11/12`)** (`deepseek-v4.1-flash#max` judge) vs self-hosted Supermemory `0.4167` (`5/12`, **2.20×**, **61×–342× faster ingest**), and `0.7500` (`9/12`, `100%` factual) under strict local `qwen2.5:7b` judge.
   - **LoCoMo convo 0 (full 199 QA, local `qwen2.5:7b` judge):** **`0.5226`** overall (**`0.5789`** QA Cats 1–4, **`0.7027`** temporal, **`0.7286`** single-hop, **`0.317`** det) vs ETMC v4 `0.3518` (`0.2961` QA, **+28.3 pts / 1.96×**) and self-hosted Supermemory `0.111` det (**2.86×**).
   - **BEAM-100K (100K tokens, all 10 official abilities, `qwen2.5:7b` rubric judge):** **`0.4592`** overall (`0.511` long-horizon, `21.9s` ingest) vs `recency-8k` `0.3612` (`0.202` long-horizon = **2.53×**).
4. **Bare-Metal C++20 Speed (`benchmarks/results/edge_cpu_v5.json`, Ryzen 7 5700G, `avx2-sq8`):**
   - 10,000 cells (20K entries): **`0.340 ms` p50** (`save_incremental()` `0.011 ms` = **`3,641×`** faster than full save).
   - 50,000 cells (100K entries): **`2.514 ms` p50** (`p95 2.695 ms`, **4.5×** v4 / **8.1×** v3), `38.34 MB` SQ8 RAM (**3.82×** vs f32, `Recall@10 = 0.990`, `rms_cos_err = 0.000393`).
5. **Validation:** 26/26 C++ tests (150 checks, Release + ASan/UBSan clean), 153/153 Python tests, `ruff` clean, clean `uv build` wheel + sdist.

## Honest Residual Notes (Future Optional Work)

- Local third-party harness adapters for Mem0, Zep/Graphiti, and Letta remain unrun (Supermemory self-hosted, `hybrid-rag`, `recency-8k`, and `full-history` were run head-to-head on the shared rig).
- Whole-conversation 100K-token summarization (BEAM `summarization`) is an architectural frontier for hierarchical session rollups in a future release.
