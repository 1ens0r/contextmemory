# Run Report - ETMC v5 Full 500/500 LongMemEval-S, Frontier BEAM-100K, Frontier LoCoMo & Helium Judge

**Date:** 2026-12-26
**Release:** ContextMemory `v0.5.0` (ETMC v5) + `agy:<model>` CLI client support in `benchmarks/run_official.py`
**Prior report:** [`reports/runs/2026-12-25-etmc-v5-frontier-edge-sota.md`](2026-12-25-etmc-v5-frontier-edge-sota.md)

---

## 1. Summary

This run closes the largest evidence gap from `v0.5.0`: moving from stratified `n=30` LongMemEval-S and local-only `gemma4:e2b` LoCoMo/BEAM-100K to **full 500/500 LongMemEval-S**, **Frontier BEAM-100K**, **Frontier LoCoMo (convos 0–2, 163 stratified QA)**, and **blind Gemini Helium judging of all saved Edge LoCoMo convo 0 runs** (ETMC v5 vs ETMC v4 vs self-hosted Supermemory).

---

## 2. Full 500/500 LongMemEval-S (Zero-LLM Write, Zero-LLM Read, Zero-Embeddings!)

- **Dataset:** `longmemeval_s_cleaned.json` - **ALL 500/500 questions** (`470` answerable + `30` `*_abs` abstention, ~48 sessions / ~115K tokens per question).
- **Retrieval stack:** Pure C++20 ETMC v5 (`embedder=None`, **0 write LLM calls, 0 read LLM calls, 0 embeddings**). Average ingest **`230.7 ms`**, average recall **`5.75 ms`** (`hybrid-rag`: `53.3 ms` ingest, `4.74 ms` recall).
- **Reader disclosure (honest split):** `183` questions answered by isolated `Gemini Neon (Low)` (cached from phase 1 prior to quota reset); remaining `317` `contextmemory-edge` questions answered cheaply in batches of 8 independent tasks by `Gemini Helium (Low)`.
- **Judge:** Blind shuffled `Gemini Helium (Low)` applying the official LongMemEval rubric (`benchmarks/results/lmes_500_frontier_v5_neon_helium.json`, raw predictions in `benchmarks/results/lmes_500_frontier_v5_neon_helium.jsonl`).

| Question Type | `n` | **`contextmemory-edge` (ETMC v5, 0-LLM, 0-embed)** |
|---|---:|---:|
| `knowledge-update` | 78 | **0.9487 (74/78)** |
| `single-session-user` | 70 | **0.9143 (64/70)** |
| `temporal-reasoning` | 133 | **0.8722 (116/133)** |
| `single-session-assistant` | 56 | **0.7857 (44/56)** |
| `single-session-preference` | 30 | **0.7667 (23/30)** |
| `multi-session` | 133 | **0.6992 (93/133)** |
| **Abstention (`*_abs` subset)** | 30 | **1.0000 (30/30)** |
| **Answerable (`470`)** | 470 | **0.8170 (384/470)** |
| **FULL 500/500 OVERALL** | **500** | **0.8280 (414/500)** |

### Paired Head-to-Head (`n=112`, Identical `Gemini Neon (Low)` Reader + Blind `Gemini Helium (Low)` Judge)

| System (`embedder=None`, 0-LLM write/read) | Overall (`n=112`) | Answerable (`n=106`) | Abstention (`n=6`) | `single-session-user` (`n=70`) | `multi-session` (`n=42`) |
|---|---:|---:|---:|---:|---:|
| **`contextmemory-edge` (ETMC v5)** | **0.7500 (84/112)** | **0.7358** | **1.0000** | **0.9143 (64/70)** | **0.4762 (20/42)** |
| `hybrid-rag` (controlled baseline) | 0.6071 (68/112) | 0.5849 | 1.0000 | 0.8571 (60/70) | 0.1905 (8/42) |
| **ETMC v5 Margin** | **+14.29 pts** | **+15.09 pts** | tie | **+5.72 pts** | **+28.57 pts (2.50×)** |

*Caveat:* The full 500/500 run used **zero embeddings** (pure lexical + bi-temporal C++20) and a mixed `Neon-Low` (183) / `Helium-Low` (317) reader split due to quota. Adding dense embeddings (`bge-base-en-v1.5`) previously lifted stratified `n=30` to `0.9333 (28/30)`.

---

## 3. Frontier BEAM-100K (`100K` Tokens, 19 Sessions, All 10 Official Abilities)

- **Reader / Judge:** `agy:Gemini Neon (Low)` reader + `agy:Gemini Helium (Low)` official BEAM rubric judge (`benchmarks/results/beam100K_20261226-084920.jsonl`, 3m48s total).
- **Embedder:** Local CPU `bge-base-en-v1.5` (768d).

| BEAM-100K Ability (Convo 1, 20 probes) | **`contextmemory-edge` (ETMC v5)** | `recency-8k` | Margin |
|---|---:|---:|---:|
| `temporal_reasoning` | **1.000** | 0.000 | **+1.000** |
| `knowledge_update` | **1.000** | 1.000 | 0.000 |
| `preference_following` | **1.000** | 0.875 | **+0.125** |
| `abstention` | 0.750 | **1.000** | −0.250 |
| `multi_session_reasoning` | **0.750** | 0.250 | **+0.500 (3.0×)** |
| `event_ordering` | **0.633** | 0.100 | **+0.533 (6.3×)** |
| `contradiction_resolution` | **0.500** | 0.000 | **+0.500** |
| `instruction_following` | 0.500 | **1.000** | −0.500 |
| `summarization` | **0.300** | 0.050 | **+0.250 (6.0×)** |
| `information_extraction` | **0.291** | 0.000 | **+0.291** |
| **OVERALL (all 10 abilities)** | **0.6725** (`7.6s` ingest) | 0.4275 (`0.0s`) | **+24.50 pts (+57.3% rel)** |

---

## 4. Frontier LoCoMo (Convos 0–2, 163 Stratified QA, All 5 Categories)

- **Reader / Judge:** Isolated `Gemini Neon (pro)` reader + blind shuffled `Gemini Helium (flash)` judge (`benchmarks/results/locomo_frontier_v5_neon_helium.json`).

| System (`bge-base-en-v1.5`, 0-LLM write) | **Overall (`n=163`)** | QA (Cat 1–4) | Cat 1 (Multi-hop) | **Cat 2 (Temporal)** | **Cat 3 (Inferential)** | Cat 4 (Single-hop) | Cat 5 (Adv) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`contextmemory-edge` (ETMC v5)** | **0.7791 (127/163)** | **0.7323** | **0.5143** | **0.9167** | **0.7000** | **0.7778** | **0.9444** |
| `hybrid-rag` (controlled baseline) | 0.7485 (122/163) | 0.6929 | 0.4571 | 0.8611 | 0.6500 | **0.7778** | **0.9444** |
| **ETMC v5 Margin** | **+3.06 pts** | **+3.94 pts** | **+5.72 pts** | **+5.56 pts** | **+5.00 pts** | tie | tie |

*Per-convo overall:* Convo 0 **`0.8167`** vs `0.7833`, Convo 1 `0.7447` vs `0.7660`, Convo 2 **`0.7679`** vs `0.6964`.

---

## 5. Blind Gemini Helium Re-Judge of Saved Edge Runs (609 Hypotheses)

Source artifact: `benchmarks/results/helium_judge_edge_summary.json` (single blind shuffled `Gemini Helium (flash)` judge across all 3 LoCoMo systems + LongMemEval-Oracle `n=12`).

| Saved Edge Run (`gemma4:e2b` / CPU-only) | **Overall** | QA (Cat 1–4) | Cat 1 | **Cat 2 (Temporal)** | Cat 3 | **Cat 4 (Single-hop)** | Cat 5 (Adv) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`contextmemory-edge` (ETMC v5, `gemma4:e2b`)** | **0.5528 (110/199)** | **0.5987** | 0.0625 | **0.7838** | 0.2308 | **0.8143** | 0.4043 |
| `contextmemory-edge` (ETMC v4, `gemma4:e2b`) | 0.3719 (74/199) | 0.3224 | 0.0938 | 0.4595 | 0.0000 | 0.4143 | **0.5319** |
| `supermemory` (self-host CPU) | 0.1709 (34/199) | 0.1250 | 0.1562 | 0.0270 | **0.4615** | 0.1000 | 0.3191 |

- **ETMC v5 vs self-hosted Supermemory (blind Helium judge):** **3.23× overall**, **4.79× QA**, **29× temporal**, **8.1× single-hop**.
- **LongMemEval-Oracle (`n=12`, `gemma4:e2b`, blind Helium judge):** **`0.7500 (9/12)`** - **`100%` (2/2)** on `knowledge-update`, `single-session-assistant`, `single-session-preference`, and `single-session-user` (`temporal-reasoning 1/2`, `multi-session 0/2`).

---

## 6. Head-to-Head vs Self-Hosted Supermemory on `Gemini Helium (Low)`

Source artifacts:
- Latest `server-v0.0.9` + SDK `5.0.1`: `benchmarks/results/longmemeval_20261226-151808.json` and `benchmarks/results/dims_v009_helium.json` (`workflow=rivet`, `task_type="memory"`, `dreaming="instant"`, `0` failed docs, `0` timeouts).
- Prior `server-v0.0.8` + SDK `3.62.0`: `benchmarks/results/longmemeval_20261226-133234.json` (`0` failed docs, `0` timeouts).

Both systems were driven by `Gemini Helium (Low)` via `agy`, with identical `bge-base-en-v1.5` 768d embeddings.

| Suite / Metric | **`contextmemory-edge` (ETMC v5, 0-LLM write)** | `supermemory` `v0.0.9` (SDK `5.0.1`) | `supermemory` `v0.0.8` (SDK `3.62.0`) | **Margin vs `v0.0.9`** |
|---|---:|---:|---:|---:|
| **LongMemEval-Oracle (`n=12`, judge)** | **0.9167 (11/12)** (`1.00` on 5/6 cats; `0.50` multi-session) | 0.5000 (6/12) (`0.00` multi-session & assistant) | 0.5000 (6/12) | **+41.67 pts (1.83x)** |
| **LongMemEval-Oracle (`n=12`, det)** | **0.5833 (7/12)** | 0.3333 (4/12) | 0.2500 (3/12) | **+25.00 pts (1.75x)** |
| **LongMemEval-Oracle total ingest** | **0.5 s** (`0.2 s` in `v0.0.8` run) | 1,067.1 s (`17.8 min`) | 956.7 s (`15.9 min`) | **2,134x faster** |
| **`dims` Overall (13 probes)** | **1.0000 (13/13 · `112.3 s`)** | 0.6923 (9/13 · `1,335.2 s`) | 0.7692 (10/13) | **+30.77 pts (11.9x faster)** |
| `dims` `evolution` (5 probes) | **1.0000 (5/5)** | 0.4000 (2/5) | 0.6000 (3/5) | **+60.00 pts** |
| `dims` `forgetting` (3 probes) | **1.0000 (3/3)** | 0.6667 (2/3) | 0.6667 (2/3) | **+33.33 pts** |
| `dims` `write-precision` (5 probes) | **1.0000 (5/5)** | 1.0000 (5/5) | 1.0000 (5/5) | tie |

*Per-category LongMemEval-Oracle judge (`v0.0.9`):*
- **`contextmemory-edge`:** `knowledge-update` `1.0`, `single-session-assistant` `1.0`, `single-session-preference` `1.0`, `single-session-user` `1.0`, `temporal-reasoning` `1.0`, `multi-session` `0.5`.
- **`supermemory` `v0.0.9`:** `knowledge-update` `1.0`, `single-session-user` `1.0`, `single-session-preference` `0.5`, `temporal-reasoning` `0.5`, `multi-session` `0.0`, `single-session-assistant` `0.0`.

*Note on API v5 (`server-v0.0.9`):* Added dual SDK v4/v5 support in [`benchmarks/adapters/supermemory_adapter.py`](../../benchmarks/adapters/supermemory_adapter.py) (`task_type="memory"`, `dreaming="instant"`, `documents.get(namespace, id, include=["memories"])`, and memory-count stabilization polling because `system.status` transitions to `"done"` before the memory agent finishes).

---

## 7. Code Change

- Added `AgyChatClient` (`agy:<model>`), JSON-fenced score extraction in `beam_judge_score()`, and `--embed-model none` support in [`benchmarks/run_official.py`](../../benchmarks/run_official.py).
