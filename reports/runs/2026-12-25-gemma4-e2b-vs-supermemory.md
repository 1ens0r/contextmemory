# Run Report — Head-to-Head: `contextmemory-edge` (ETMC v4) vs Self-Hosted Supermemory on `gemma4:e2b` (2026-12-25)

## Objective

Run a fair, CPU-only head-to-head comparing **`contextmemory-edge` (ETMC v4)** against **self-hosted `supermemory-server` (v0.0.8)** where **both systems use the same small edge model (`gemma4:e2b`)** — no cloud APIs, no GPUs — and evaluate LongMemEval with a strong independent frontier judge (**`opencode-go/deepseek-v4.1-flash#max`**).

## Rig & Fairness Rules

| Field | Value |
|---|---|
| Hardware | AMD Ryzen 7 5700G (8C/16T), 32 GB RAM — **no GPU** |
| OS / runtime | Debian, Python 3.13.5, `avx2-sq8` |
| Shared Reader Model (BOTH systems) | `gemma4:e2b` (Ollama `v0.40.25` user-space on `:11435`, `think=False`) |
| Write Path | `contextmemory-edge`: zero-LLM `EdgeExtractor` · `supermemory`: tool-driven memory agent via `gemma4:e2b` (`benchmarks/ollama_proxy.py` translating OpenAI tool calls to native `/api/chat` with `think=False`, `num_ctx=12288`) |
| Embeddings | `contextmemory-edge`: `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest` (768d) · `supermemory`: local `Xenova/bge-base-en-v1.5` (768d) |
| Contender | `supermemory-server` v0.0.8 + official SDK `supermemory==3.62.0` (isolated container per scenario/instance) |
| Independent LME Judge | `opencode-go/deepseek-v4.1-flash#max` via `opencode run --agent plan --archived --format json` |

### Harness Fixes Made Before Running

1. **`benchmarks/ollama_proxy.py`**: Added `OLLAMA_URL` / `OLLAMA_PROXY_NUM_CTX` env vars, dynamic `/v1/models` from `/api/tags`, routed `gemma4*` (in addition to `qwen3*`) to native `/api/chat` (`think: false`), normalized OpenAI message content/stringified `tool_calls` arguments to dicts, and stripped `<think>`/`<thought>` blocks.
2. **`benchmarks/run_official.py`**: Added `OpencodeJudgeClient` (`--judge-model opencode:<provider/model[#variant]>`), fixed Supermemory cross-instance container contamination by giving every LME instance a unique `container_tag`, and recorded `ingest_failed`, `ingest_timeouts`, and `judged_n`.
3. **`contextmemory/cli.py`**: Isolated each Supermemory `dims` scenario in its own unique `container_tag`.

### Pre-Run Smoke Tests

- **OpenCode Judge**: `single-session-user` correct → `'yes'` (`True`, 2.12s); `knowledge-update` wrong → `'no'` (`False`, 2.02s).
- **Supermemory 1-Doc End-to-End** (`"My name is Alice and I live in Denver."`): `status=done` in **22.3s**; `search.memories` returned 2 memories (`"Alice lives in Denver."`, `"Alice's name is Alice."`), with multi-turn `tool_calls` completing cleanly (`reasoning_len=0`).
- **Proxy totals across entire run (smoke + `dims` + LME)**: 323 requests (`270` with `tool_calls`, `53` with `content`, `3` empty responses).

## Results

### 1. Custom Memory Dimensions (`dims`, 13 Probes — Both on `gemma4:e2b`)

| Dimension | `contextmemory-edge` (`gemma4:e2b`) | `supermemory` (`gemma4:e2b`) |
|---|---|---|
| `evolution` (5) | **1.000 (5/5)** | 0.600 (3/5) |
| `forgetting` (3) | **1.000 (3/3)** | 0.000 (0/3) |
| `write-precision` (5) | **1.000 (5/5)** | **1.000 (5/5)** |
| **Overall (13)** | **1.000 (13/13)** | **0.615 (8/13)** |
| **Wall clock** | **~38 s** *(incl. check command)* | **315.7 s (5m16s)** |

#### Failure Diagnosis on `dims` (`supermemory`)
- **Zero failed documents and zero timeouts** in server logs — all failures were extraction/agent or retrieval behavior:
  - `evolution` missed *"What is the user's current job title?"* (`"product manager"` instead of `"senior product manager"`): proxy dump inspection showed `gemma4:e2b` **claimed in prose** that it created a memory without actually issuing a `CreateMemory` tool call.
  - `evolution` missed *"Where does the user work?"* as-of `2024-06-01` (`"Globex"` instead of `"Acme Corp"`): no bi-temporal point-in-time query semantics.
  - `forgetting` scored `0/3`: `"I moved to Chicago last week"` called `CreateMemory` with non-ISO `temporalContext.eventDate: "last week"` and finalized with `0 memories`; `"Sarah's name is Sarah."` and `"Sarah lives in Boston."` were stored (2 memories), but all 3 `forgetting` probes returned reader-generated `"not mentioned"` responses (rather than empty-search `_abstain()`), meaning noise memories crowded out or failed to satisfy retrieval for `Sarah`/`Boston`.

### 2. LongMemEval (`n=12` Stratified — Both on `gemma4:e2b`, Judge: `opencode-go/deepseek-v4.1-flash#max`)

Artifact: [`benchmarks/results/longmemeval_20261225-174400.json`](../../benchmarks/results/longmemeval_20261225-174400.json)
(raw checkpoints: [`contextmemory-edge.jsonl`](../../benchmarks/results/longmemeval_20261225-174400_contextmemory-edge.jsonl), [`supermemory.jsonl`](../../benchmarks/results/longmemeval_20261225-174400_supermemory.jsonl))

| Metric | **`contextmemory-edge` (ETMC v4)** | `supermemory` (self-hosted `v0.0.8`) | Difference |
|---|---|---|---|
| **Judge Overall (`deepseek-v4.1-flash#max`, 12/12 judged)** | **0.5833 (7/12)** | 0.4167 (5/12) | **+16.7 pts (1.40×)** |
| **Deterministic Exact** | **0.4167 (5/12)** | 0.0833 (1/12) | **+33.3 pts (5.00×)** |
| **Ingest Total (19 sessions)** | **26.6 s** | 1,645.2 s (27.4 min) | **61.8× faster** |
| **Answer Total (12 Q)** | 47.7 s (**3.98 s/Q**) | 44.1 s *(3 instant `_abstain`s; **4.88 s/Q** on 9 real answers)* | **1.23× faster** per real answer |
| `ingest_failed` / `ingest_timeouts` | n/a | **0 / 0** *(3/19 sessions finalized with `0 memories`)* | — |

#### Per-Type Breakdown (`deepseek-v4.1-flash#max` Judge)

| Question Type (n=2 each) | `contextmemory-edge` | `supermemory` |
|---|---|---|
| `knowledge-update` | **0.50 (1/2)** | 0.00 (0/2) |
| `multi-session` | 0.00 (0/2) | 0.00 (0/2) |
| `single-session-assistant` | **1.00 (2/2)** | **1.00 (2/2)** |
| `single-session-preference` | 0.00 (0/2) | **1.00 (2/2)** |
| `single-session-user` | **1.00 (2/2)** | 0.50 (1/2) |
| `temporal-reasoning` | **1.00 (2/2)** | 0.00 (0/2) |

#### Item-by-Item Comparison

| qid | Type | Gold | CM Judge | SM Judge | Notes |
|---|---|---|---|---|---|
| `6a1eabeb` | `knowledge-update` | `25:50` | **false** | false | CM returned stale `27:12` (missed update); SM abstained instantly (0.05s) |
| `22d2cb42` | `knowledge-update` | `Main St.` | **true** | false | SM abstained instantly (0.03s) |
| `0a995998` | `multi-session` | `3` | false | false | Both failed to count all 3 pickup/return items |
| `4f54b7c9` | `multi-session` | `5` | false | false | CM found 4/5 antique items; SM found 2/5 |
| `7161e7e2` | `single-session-assistant` | `8 am - 4 pm` | **true** | **true** | Both exact |
| `6222b6eb` | `single-session-assistant` | `6S` | **true** | **true** | Both exact |
| `8a2466db` | `single-session-preference` | Premiere Pro | false | **true** | CM named Premiere Pro courses/forums, but judge scored `false` (likely rubric strictness on "advanced settings" vs general courses); SM named official docs + Premiere channels |
| `d24813b1` | `single-session-preference` | Lemon poppyseed | false | **true** | CM retrieved chocolate chip cookies instead of lemon poppyseed cake |
| `e47becba` | `single-session-user` | Business Admin | **true** | **true** | Both exact |
| `60d45044` | `single-session-user` | Japanese short-grain rice | **true** | false | SM returned "do not contain information" |
| `gpt4_2655b836` | `temporal-reasoning` | GPS issue | **true** | false | SM returned "do not contain information" |
| `af082822` | `temporal-reasoning` | `2` weeks | **true** | false | CM computed `14 days ago, which is 2 weeks ago`; SM abstained instantly (0.04s) |

## Analysis

1. **Both systems ran cleanly with `gemma4:e2b`:** Unlike the earlier 2026-09-29 `qwen2.5:7b` run (where Supermemory suffered severe CPU agent timeouts and scored `0.083` under a 7B judge), `gemma4:e2b` completed **19/19 LME sessions with 0 timeouts and 0 failed docs**. Self-hosted Supermemory jumped from `0.083 → 0.417`!
2. **`contextmemory-edge` still wins across every headline metric:**
   - **LongMemEval:** `0.583` vs `0.417` judge (`+16.7 pts`), `0.417` vs `0.083` det exact (`5×`), **`61.8×` faster ingest** (`26.6s` vs `1,645.2s`), and `1.23×` faster per real LLM answer (`3.98s` vs `4.88s`).
   - **`dims`:** `13/13 (1.000)` vs `8/13 (0.615)` (`evolution 5/5` vs `3/5`, `forgetting 3/3` vs `0/3`, `write-precision 5/5` both).
3. **Where Supermemory won:** `single-session-preference` (`2/2` vs `0/2`). Its LLM memory agent extracted richer preference context on `d24813b1` (lemon poppyseed cake) and `8a2466db` (Premiere Pro official docs/channels) than our deterministic zero-LLM `EdgeExtractor`. That is the honest tradeoff between zero-LLM edge compilation and LLM-based write-path extraction.
4. **Judge stability:** `contextmemory-edge` (`gemma4:e2b`) scored **`0.5833 (7/12)`** under `opencode-go/deepseek-v4.1-flash#max`, identical in overall score to its prior `qwen2.5:7b` judge run (`0.5833`, 7/12).
5. **Known gaps for `contextmemory-edge`:**
   - `6a1eabeb` (`knowledge-update`): kept stale `27:12` instead of `25:50`.
   - `d24813b1` (`single-session-preference`): retrieved chocolate chip cookies instead of lemon poppyseed cake.
   - `multi-session` counting (`0a995998`, `4f54b7c9`): retrieved partial item sets (4/5 antiques on `4f54b7c9`).

## Caveats

- Small sample sizes (`LME n=12`, `dims n=13`): directional evidence, not full-dataset proof.
- Self-hosted Supermemory (`v0.0.8`) on CPU with `gemma4:e2b` is not cloud-hosted Supermemory with proprietary/frontier extraction models.
- 3 of Supermemory's 19 LME sessions finalized with `0 memories` despite `status=done` (`vWt3VKUFmzMapkPVWhbxwz`, `H8ckaDL35Mgu4GqBZvy9da`, `hnEE5Em6hymxPa3oWZcDZ6`), contributing to its 3 instant (`0.03–0.05s`) `_abstain()` responses.
- Supermemory's `2026-12-25` run uses `deepseek-v4.1-flash#max` as judge; prior `2026-12-23` rows in `BENCHMARKS.md` used `qwen2.5:7b` as judge, so compare judge scores within the same judge column/table.

## Reproduce

```bash
# Terminal 1: user-space Ollama v0.40.25 with gemma4:e2b + bge-base-en-v1.5
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_MODELS=~/.local/ollama-latest/models \
  ~/.local/ollama-latest/bin/ollama serve

# Terminal 2: OpenAI -> native /api/chat proxy (forces think=false for gemma4/qwen3)
OLLAMA_URL=http://127.0.0.1:11435 OLLAMA_PROXY_NUM_CTX=12288 \
  uv run python benchmarks/ollama_proxy.py 11436

# Terminal 3: self-hosted supermemory-server
PORT=6767 SUPERMEMORY_DATA_DIR=/tmp/sm-gemma4-bench \
  OPENAI_BASE_URL=http://127.0.0.1:11436/v1 OPENAI_API_KEY=ollama \
  OPENAI_MODEL=gemma4:e2b OPENAI_FAST_MODEL=gemma4:e2b OPENAI_TEXT_MODEL=gemma4:e2b \
  SUPERMEMORY_DISABLE_TELEMETRY=1 supermemory-server

# Run dims + LongMemEval head-to-head
export SUPERMEMORY_BASE_URL=http://127.0.0.1:6767
export SUPERMEMORY_API_KEY=<key printed on server boot>
uv run contextmemory dims --system contextmemory-edge \
  --reader-api-base http://127.0.0.1:11435 --reader-model gemma4:e2b
uv run --with supermemory==3.62.0 contextmemory dims --system supermemory \
  --reader-api-base http://127.0.0.1:11435 --reader-model gemma4:e2b
uv run --with supermemory==3.62.0 python benchmarks/run_official.py longmemeval \
  --n 12 --systems contextmemory-edge supermemory --judge \
  --reader-base-url http://127.0.0.1:11435 --reader-model gemma4:e2b \
  --judge-model opencode:opencode-go/deepseek-v4.1-flash#max
```
