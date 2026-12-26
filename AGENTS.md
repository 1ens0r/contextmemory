# AGENTS.md

Engineering guide for working in the ContextMemory repository.

## Overview

ContextMemory is a local-first, bi-temporal memory engine for AI agents. The hot path is a zero-dependency C++20 core (ETMC v5) exposed through Python bindings, an MCP server, a CLI, and an HTTP server. Ingest performs zero LLM calls by default.

## Repository Map

```text
core/                    C++20 ETMC engine, WAL, SQ8 index, pybind11 bindings, C++ tests
contextmemory/           Python package: API, engine, MCP/HTTP servers, CLI, TUI, eval
benchmarks/              Official benchmark runners and adapters (LongMemEval, LoCoMo, BEAM)
tests/                   Python unit and integration tests
scripts/                 Verification and release helpers (scripts/verify.sh)
web/                     Local dashboard UI (React/Vite/TypeScript)
docs/architecture/       Current system architecture documentation
reports/runs/            Current v5 benchmark and evaluation run records
```

## Core Principles

- **Correctness before speed.** Never trade data integrity, WAL durability, or deterministic behavior for a benchmark number.
- **Measure before optimizing.** Establish a baseline, change one variable, measure again, and report the exact numbers.
- **Zero-LLM ingest by default.** Keep the core write and recall path fast, local, and dependency-free.
- **Small, explicit changes.** Avoid speculative abstractions, extra dependencies, and unrelated refactors.
- **No fluff.** Keep code, docs, and commits concise, honest, and easy to maintain.

## Verification

Run the standard repository verification suite before finishing meaningful changes:

```bash
./scripts/verify.sh
```

When touching benchmark scripts or packaging, also run:

```bash
uv run ruff check benchmarks/run_official.py benchmarks/bench_edge_cpu.py
uv build --sdist --out-dir /tmp/cm-sdist-check && rm -rf /tmp/cm-sdist-check
```

## C++20 and Python Guidelines

- **C++20 (`core/`):** Prefer RAII, clear ownership, zero undefined behavior, and warning-free builds. Keep the core free of external runtime dependencies. Add coverage in `core/tests/test_core.cpp` for core behavior changes.
- **Python (`contextmemory/`):** Keep modules small, typed where useful, and consistent with existing interfaces. Avoid adding packages to `pyproject.toml` without a concrete need. Add tests in `tests/` covering normal, edge, and regression cases.

## Benchmarking and Evidence

- Record the dataset, sample size, model, judge, hardware, and exact configuration for every reported run.
- Do not cherry-pick subsets, hide failures, or rewrite historical results. Negative results belong in run notes when they inform decisions.
- Report only numbers directly backed by tool output or checked-in run reports in `reports/runs/`.

## Git Hygiene

- Keep commits focused and scoped using prefixes such as `feat:`, `fix:`, `perf:`, `docs:`, or `chore:`.
- Review `git status` and `git diff --stat` before committing. Do not commit generated artifacts, logs, or temporary files.
- Keep markdown lean: update existing docs rather than adding scratch notes or redundant reports.
