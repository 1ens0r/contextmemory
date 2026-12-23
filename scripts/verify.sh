#!/usr/bin/env bash

set -euo pipefail

echo "==> ContextMemory verification"

echo "--> Building and testing C++ ETMC core"
cmake -S core -B build/core -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build/core -j >/dev/null
./build/core/cmcore_test

echo "--> Running Python test suite"
uv run pytest

echo "--> Linting with ruff"
uv run ruff check contextmemory tests

echo "==> Verification complete"
