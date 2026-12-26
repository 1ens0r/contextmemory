# Changelog

All notable changes to ContextMemory are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.5.1] - 2026-12-26

### Added
- `AgyChatClient` (`agy:<model>`), fenced-JSON parsing in `beam_judge_score()`, and `--embed-model none` in `benchmarks/run_official.py`.
- Supermemory SDK v5 benchmark adapter and unit tests (`tests/test_supermemory_v5.py` / `benchmarks/run_official.py`).
- Full **500/500 LongMemEval-S** zero-LLM / zero-embedding evaluation (`0.8280` overall, `1.000` abstention, `+14.29 pts` over paired `hybrid-rag`), **Frontier BEAM-100K** (`0.6725` vs `0.4275` `recency-8k`), **Frontier LoCoMo** (`0.7791` vs `0.7485` `hybrid-rag`), and blind Gemini Helium re-judging of saved Edge LoCoMo convo 0 runs (`0.5528` ETMC v5 vs `0.3719` v4 vs `0.1709` self-hosted Supermemory).
- Open-source release files: `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`, GitHub issue/PR templates, and enriched PyPI metadata.

### Fixed
- CI reliability: eliminated macOS arm64 runner starvation via workflow concurrency cancellation, reduced per-push macOS matrix concurrency, gated wheel and sdist builds on release tags / manual dispatch with `needs:`, and automated GitHub Release publishing (including macOS arm64 wheels and sdist).
- Excluded untracked `launch-video/*` and `launch-video-v2/*` directories from `sdist` builds in `pyproject.toml`.

## [0.5.0] - 2026-12-25 (ETMC v5: Frontier & Edge SOTA)

### Added
- **4×-unrolled AVX2/NEON SQ8 Int8 SIMD + zero-hash-allocation streaming top-K** (`VectorIndex::top_k` / `top_k_excluding` + active-store fast path): **`2.514 ms` p50** at 50,000 cells / 100,000 entries (**4.5×** faster than ETMC v4, **8.1×** faster than v3), **`0.340 ms` p50** at 10K cells, **`3.82×`** vector RAM compression (`Recall@10 = 0.990`, `rms_cos_err = 0.000393`), **`0.011 ms`** incremental WAL flush (`3,641×` vs full save).
- **6-channel hybrid retrieval** with **Channel 3 IDF Hub-Entity Gating** (`kHubDegreeLimit = 25`), **Channel 6 Temporal-Proximity Window Index** (calendar weekdays, word-number deltas, bare months, per-session diversity cap), score-aware calibration, query-stem coverage, and bigram proximity.
- **Functional vs. multi-valued bi-temporal predicate semantics** + dynamic functional projection discovery.
- **Zero-LLM `EdgeExtractor` v5**: phatic chatter filtering, bracketed media-caption attachment (`[shared photo: ...]`), intra-turn coreference coalescing with strict functional-slot atomicity, and inline relative-date resolution (`resolve_relative_dates`).
- **Python orchestration upgrades**: multi-facet query decomposition, bidirectional Q→A adjacent-span stitching (`neighbor_spans`), end-of-day query visibility, optional 1-step reflective recall (`reflect=True` / `FrontierMemorySystem`), and `O(1)` `get_cell(id)`.
- **Prebuilt multi-OS release wheels** (manylinux, musllinux, Windows × Python 3.11–3.13) + `contextmemory-0.5.0.tar.gz`.

### Fixed
- Base-form dual-token BM25 stemming (always emits `"\x01" + stem` for `len >= 3`).
- UTF-8 multi-byte boundary safety in `Store::chunk_and_index_episode()`.
- Prose-heading guard and role-switch span flushing in `store.cpp`.
- `NullExtractor` provenance (`source_ref`) and curly-apostrophe normalization in `is_abstention()`.
- Cross-OS CI: Windows MSVC `NOMINMAX` / `near` macro collision, `manylinux` wheel `Development.Module` discovery, macOS `HOME` test isolation, portable `std::filesystem::temp_directory_path()` in C++ tests, and UTC-consistent `datetime.now(UTC)` timestamps across MCP, HTTP, CLI, integrations, and TUI.

## [0.1.0] - 2026-12-23 (ETMC v1-v4)

### Added
- Zero-dependency C++20 ETMC core with bi-temporal `MemoryCell`s, `StateProjection` chains, SleepGate anti-interference guard, verbatim `EpisodeSpan`s, CRC32-framed incremental WAL persistence, SQ8 Int8 SIMD quantization, and nanobind Python bindings.
- Zero-LLM `EdgeExtractor`, `LLMExtractor`, `MemoryClient.connect()`, MCP stdio server, HTTP server (OpenAPI 3.1), CLI, Textual TUI HQ, and `contextmemory.integrations`.
- Evaluation harness (`eval/`, `benchmarks/run_official.py`, `benchmarks/bench_edge_cpu.py`, `scripts/cmbench.py`).
