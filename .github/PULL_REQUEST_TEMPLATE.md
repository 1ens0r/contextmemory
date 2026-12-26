## Summary
- What changed and why.

## Type of change
- [ ] `feat` (new capability)
- [ ] `fix` (bug fix)
- [ ] `perf` (measured performance improvement)
- [ ] `docs` / `test` / `chore`

## Validation
- [ ] `./scripts/verify.sh` passes (C++ core tests + pytest + ruff)
- [ ] If `core/` changed: ASan + UBSan passes (`./build/asan/cmcore_test`)
- [ ] If benchmarks changed: same-rig controls and honest caveats documented
