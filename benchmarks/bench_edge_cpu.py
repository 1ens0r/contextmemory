"""Bare-metal Edge AI CPU-only benchmark for ContextMemory ETMC v4.

Measures (zero LLM calls — pure C++20 engine + OS I/O):
1. Active SIMD backend (``avx2-sq8``, ``neon-dotprod-sq8``, ``neon-sq8``,
   or ``scalar-sq8``).
2. SQ8 Int8 quantization fidelity vs exact float32 cosine (RMS error, max
   abs error, Recall@10) across 1,000 x 768d unit vectors.
3. Full-store scale sweep (``100 -> 50,000`` cells, ``200 -> 100,000``
   indexed cell+span entries) with 768d vectors:
   - needle recall at ``n - 10`` (zero blind spots)
   - ingest/cell (ms)
   - query hit p50 / p95 (ms)
   - SQ8 vector RAM (MB) vs float32 baseline (MB) + total store RAM (MB)
   - SQ8 journal disk size (MB) vs full float32 estimate
4. Incremental WAL ``save_incremental()`` p50 / p95 (ms) vs full atomic
   ``save()`` (ms) at 10,000 cells.

Usage:
    uv run python benchmarks/bench_edge_cpu.py
    uv run python benchmarks/bench_edge_cpu.py \
        --json-out benchmarks/results/edge_cpu.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import statistics
import tempfile
import time
from pathlib import Path

from contextmemory.core import CellInput, MemoryStore


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    except OSError:
        pass
    return 0.0


def _rand_unit_vec(rng: random.Random, dim: int) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((len(s) - 1) * p)))
    return s[idx]


def bench_sq8_fidelity(n_vecs: int = 1000, dim: int = 768) -> dict:
    """Measure SQ8 Int8 approximation accuracy & Recall@10 vs float32."""
    rng = random.Random(2026)
    vecs = [_rand_unit_vec(rng, dim) for _ in range(n_vecs)]
    store = MemoryStore("sq8-fidelity")
    ids: list[int] = []
    for i, v in enumerate(vecs):
        cid = store.reconcile(
            CellInput(
                subject="item",
                predicate=f"p{i}",
                text=f"vector item {i}",
                observed_at=1_700_000_000_000 + i * 1000,
                valid_from=1_700_000_000_000 + i * 1000,
            )
        )
        store.add_embedding(cid, v)
        ids.append(cid)

    n_queries = 40
    errs: list[float] = []
    recalls: list[float] = []
    for q_idx in range(n_queries):
        base = vecs[q_idx * (n_vecs // n_queries)]
        noise = _rand_unit_vec(rng, dim)
        q = [0.85 * b + 0.50 * e for b, e in zip(base, noise, strict=True)]
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        q = [x / qn for x in q]

        exact = sorted(
            ((ids[i], sum(a * b for a, b in zip(vecs[i], q, strict=True)))
             for i in range(n_vecs)),
            key=lambda x: x[1],
            reverse=True,
        )
        exact_top10 = {cid for cid, _ in exact[:10]}
        approx = store.similar_cells(q, top_k=10)
        approx_top10 = {cid for cid, _ in approx}
        recalls.append(len(exact_top10 & approx_top10) / 10.0)

        exact_map = dict(exact)
        for cid, s_approx in approx:
            errs.append(abs(exact_map[cid] - s_approx))

    rms_err = math.sqrt(sum(e * e for e in errs) / max(1, len(errs)))
    max_err = max(errs) if errs else 0.0
    f32_bytes = n_vecs * dim * 4
    sq8_bytes = store.vector_memory_bytes
    return {
        "n_vecs": n_vecs,
        "dim": dim,
        "n_queries": n_queries,
        "simd_backend": store.simd_backend,
        "rms_cos_err": round(rms_err, 6),
        "max_cos_err": round(max_err, 6),
        "recall_at_10": round(statistics.mean(recalls), 4),
        "sq8_vec_mb": round(sq8_bytes / (1024 * 1024), 3),
        "f32_vec_mb": round(f32_bytes / (1024 * 1024), 3),
        "compression_ratio": round(f32_bytes / max(1, sq8_bytes), 2),
    }


def bench_scale_sweep(
    scales: list[int],
    *,
    dim: int = 768,
    queries: int = 25,
) -> list[dict]:
    """Scale sweep across 100 -> 50,000 cells (200 -> 100,000 indexed entries)."""
    rng = random.Random(42)
    # Reuse a small pool of basis vectors perturbed lightly for fast Python setup.
    basis = [_rand_unit_vec(rng, dim) for _ in range(32)]
    results: list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for n in scales:
            store = MemoryStore(f"edge-scale-{n}")
            needle_idx = max(0, n - 10)
            needle_vec = _rand_unit_vec(rng, dim)
            t0 = time.perf_counter()
            for i in range(n):
                ts = 1_700_000_000_000 + i * 1000
                if i == needle_idx:
                    text = "I bought a titanium espresso machine called Helios-9."
                    vec = needle_vec
                else:
                    text = (
                        f"Log entry {i}: project milestone update for module "
                        f"alpha-{i % 97} in team {i % 13}."
                    )
                    vec = basis[i & 31]
                store.capture_episode(f"user: {text}", observed_at=ts, session_id=i)
                cid = store.reconcile(
                    CellInput(
                        subject="user",
                        predicate=f"note_{i}",
                        text=text,
                        observed_at=ts,
                        valid_from=ts,
                        source_ref=f"s{i}",
                    )
                )
                store.add_embedding(cid, vec)
            ingest_ms = (time.perf_counter() - t0) * 1000.0

            # Measure full-store hybrid query latency (BM25 + SQ8 dense + graph).
            at_ts = 1_700_000_000_000 + (n + 10) * 1000
            plan = store.compile("Helios-9 espresso machine", at_ts)
            latencies: list[float] = []
            found = False
            for _ in range(queries):
                tq = time.perf_counter()
                hits = store.search(plan, needle_vec)
                latencies.append((time.perf_counter() - tq) * 1000.0)
                if any("Helios-9" in h.text for h in hits):
                    found = True

            jpath = os.path.join(tmpdir, f"scale_{n}.cm.bin")
            tsave = time.perf_counter()
            store.save(jpath)
            save_ms = (time.perf_counter() - tsave) * 1000.0
            disk_mb = os.path.getsize(jpath) / (1024 * 1024)
            f32_vec_mb = (n * dim * 4) / (1024 * 1024)

            row: dict = {
                "cells": n,
                "indexed_entries": n + store.span_count,
                "needle_found": found,
                "ingest_per_cell_ms": round(ingest_ms / max(1, n), 4),
                "hit_p50_ms": round(_pct(latencies, 0.50), 3),
                "hit_p95_ms": round(_pct(latencies, 0.95), 3),
                "sq8_vec_mb": round(store.vector_memory_bytes / (1024 * 1024), 2),
                "f32_vec_mb": round(f32_vec_mb, 2),
                "store_ram_mb": round(store.memory_bytes / (1024 * 1024), 2),
                "journal_mb": round(disk_mb, 2),
                "full_save_ms": round(save_ms, 2),
            }

            if n == 10_000:
                inc_lats: list[float] = []
                for j in range(30):
                    idx = n + j
                    ts = 1_700_000_000_000 + idx * 1000
                    store.capture_episode(
                        f"user: Incremental edge write {j}.",
                        observed_at=ts,
                        session_id=idx,
                    )
                    cid = store.reconcile(
                        CellInput(
                            subject="user",
                            predicate=f"inc_{j}",
                            text=f"Incremental edge write {j}.",
                            observed_at=ts,
                            valid_from=ts,
                            source_ref=f"inc{j}",
                        )
                    )
                    store.add_embedding(cid, basis[j & 31])
                    ti = time.perf_counter()
                    store.save_incremental(jpath)
                    inc_lats.append((time.perf_counter() - ti) * 1000.0)
                row["inc_save_p50_ms"] = round(_pct(inc_lats, 0.50), 3)
                row["inc_save_p95_ms"] = round(_pct(inc_lats, 0.95), 3)
                row["inc_speedup_vs_full"] = round(
                    save_ms / max(0.001, _pct(inc_lats, 0.50)), 1
                )

            results.append(row)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=[100, 500, 2000, 10000, 50000],
    )
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    print(f"CPU: {_cpu_model()}")
    print(
        f"Platform: {platform.system()} {platform.machine()} "
        f"· Python {platform.python_version()}"
    )
    fidelity = bench_sq8_fidelity(n_vecs=1000, dim=args.dim)
    print("\n=== SQ8 Int8 Quantization Fidelity (1,000 x 768d) ===")
    print(json.dumps(fidelity, indent=2))

    print("\n=== Full-Store Scale Sweep (768d SQ8 + Stemmed BM25 + Spans) ===")
    rows = bench_scale_sweep(args.scales, dim=args.dim)
    for r in rows:
        print(json.dumps(r))
    print(f"\nPeak process RSS: {_rss_mb():.1f} MB")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "cpu": _cpu_model(),
                    "platform": f"{platform.system()} {platform.machine()}",
                    "rss_mb": round(_rss_mb(), 1),
                    "sq8_fidelity": fidelity,
                    "scale_sweep": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
