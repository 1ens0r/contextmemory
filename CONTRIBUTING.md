# Contributing to ContextMemory

Thanks for your interest in contributing to ContextMemory!

## Development Setup

Requirements: Python 3.11+, a C++20 compiler (GCC, Clang, or MSVC 2022), CMake 3.20+, and Ninja.

```bash
git clone https://github.com/1ens0r/contextmemory.git
cd contextmemory
uv sync --extra dev
```

## Verification

Run the full verification suite before opening a PR:

```bash
./scripts/verify.sh   # C++20 core tests + pytest + ruff
```

If you modify `core/`, also verify under ASan + UBSan:

```bash
cmake -S core -B build/asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build/asan -j && ./build/asan/cmcore_test
```

## Conventions

- **C++20 core (`core/`):** Zero third-party dependencies, RAII ownership, compiler-portable warnings (`/W4 /permissive- /utf-8` on MSVC; `-Wall -Wextra -Wpedantic` on GCC/Clang). Never pass unconditional `-mavx2` / `-mfma`; use runtime CPU dispatch (`__builtin_cpu_supports`). Use `std::filesystem::temp_directory_path()` instead of hardcoded `/tmp` paths in tests.
- **Python (`contextmemory/`):** Keep runtime dependencies minimal (`httpx`, `textual`). Type annotations on public APIs. Always pass `datetime.now(UTC)` (never naive `datetime.now()`) for live timestamps so they match C++ `now_ms()`. Format and lint with `ruff` (`line-length = 88`).
- **Tests (`tests/`, `core/tests/`):** Deterministic, isolated from real user journals, covering normal cases, edge cases, and regressions.

## Benchmark Honesty Rules

When submitting benchmark numbers or run reports:

1. **Same rig, same models, same judge** for every head-to-head comparison.
2. **Never** mix vendor cloud self-reports into head-to-head tables.
3. Always report deterministic C++ core timings separately from LLM reader/judge/embedding wall-clock time.
4. State sample sizes, reader/judge models, and caveats plainly.

## Submitting a Pull Request

1. Fork the repo and create a focused branch (`feat/...`, `fix/...`, `docs/...`).
2. Add or update tests for behavior changes.
3. Ensure `./scripts/verify.sh` passes cleanly.
4. Open a PR using the repository template with a concise summary of *what* changed and *why*.
