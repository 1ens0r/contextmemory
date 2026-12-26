"""CLI for running memory evaluations.

Subcommands:

    cm eval  --data benchmarks/data/longmemeval_oracle.json \
        --system full-history --reader-api-base https://api.openai.com/v1 \
        --reader-api-key $OPENAI_API_KEY --reader-model gpt-4o-mini \
        --out reports/runs/run.jsonl
    cm dims  --system full-history --reader-api-base ... --reader-model ...
    cm bench --system full-history

``eval`` replays a LongMemEval dataset; ``dims`` runs the custom-dimension
scenarios (write precision, evolution, forgetting); ``bench`` measures
deterministic ingest/answer latency with a null reader. Deterministic scoring
is used for iteration; pass ``--judge-model`` to ``eval`` for official-style
LLM-judged numbers.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx

from contextmemory.config import AppConfig
from contextmemory.config import journal_path as _journal_path
from contextmemory.engine.embedder import (
    DeterministicHashEmbedder,
    auto_embedder,
    detect_ollama_embed_model,
)
from contextmemory.engine.extractor import LLMExtractor, NullExtractor
from contextmemory.eval import (
    CoreMemorySystem,
    EdgeMemorySystem,
    FullHistorySystem,
    HybridRagSystem,
    MemorySystem,
    OpenAICompatClient,
    RecencyWindowSystem,
    load_longmemeval,
    replay,
    score_deterministic,
)
from contextmemory.eval.dimensions import default_scenarios, run_dimensions
from contextmemory.eval.latency import NullReader, bench_latency
from contextmemory.eval.runner import ReplayResult
from contextmemory.eval.scoring import judge_results

_SYSTEMS: dict[str, Callable[[OpenAICompatClient], MemorySystem]] = {
    "full-history": lambda reader: FullHistorySystem(reader),
    "recency-2": lambda reader: RecencyWindowSystem(reader, window=2),
    "recency-10": lambda reader: RecencyWindowSystem(reader, window=10),
    "hybrid-rag": lambda reader: HybridRagSystem(
        reader, embedder=auto_embedder()
    ),
    "contextmemory-edge": lambda reader: EdgeMemorySystem(
        reader, embedder=auto_embedder()
    ),
    "contextmemory": lambda reader: CoreMemorySystem(
        reader,
        extractor=LLMExtractor(reader),
        embedder=auto_embedder(),
    ),
    "supermemory": lambda reader: _supermemory_system(reader),
}


def _supermemory_system(reader) -> MemorySystem:
    """Third-party contender for dims/bench (fail closed with instructions)."""
    import uuid

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                           / "benchmarks"))
    try:
        from adapters import SkipError, SupermemorySystem
    except ImportError as exc:
        raise SystemExit(
            "supermemory adapter missing (benchmarks/adapters/). "
            f"{exc}") from exc
    try:
        return SupermemorySystem(
            reader, container_tag=f"sm-eval-{uuid.uuid4().hex[:8]}"
        )
    except SkipError as exc:
        raise SystemExit(f"supermemory skipped (fail closed): {exc}") from exc


def make_reader(
    base_url: str,
    api_key: str,
    model: str,
    *,
    timeout: float = 240.0,
):
    """Build a reader for ``base_url``.

    Detects a local Ollama server (``/api/tags`` responds) and uses the native
    Ollama client, which disables Qwen3-family thinking mode and constrains
    extraction to valid JSON. The OpenAI-compatible layer cannot do either, so
    thinking models (qwen3, ...) silently burn their token budget on a hidden
    reasoning trace and return nothing. Everything else uses the standard
    OpenAI-compatible client.
    """
    from contextmemory.engine.ollama import OllamaChatClient

    root = base_url.rstrip("/")
    try:
        resp = httpx.get(f"{root}/api/tags", timeout=1.0)
        if resp.status_code == 200:
            return OllamaChatClient(root, model, timeout=timeout)
    except httpx.HTTPError:
        pass
    return OpenAICompatClient(root, api_key, model, timeout=timeout)


def _write_results(path: str, results: list[ReplayResult]) -> None:
    import os

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(
                json.dumps(
                    {
                        "question_id": r.question_id,
                        "question_type": r.question_type,
                        "hypothesis": r.hypothesis,
                        "judged": r.judged,
                        "answer_time_s": r.timing.answer_s,
                        "ingest_time_s": r.timing.ingest_s,
                    }
                )
                + "\n"
            )
    os.replace(tmp, path)


def _print_report(
    prefix: str,
    overall: float,
    per_type: dict[str, float],
    counts: dict[str, int],
) -> None:
    print(f"{prefix} {overall:.4f}")
    for qtype in sorted(per_type):
        print(f"  {qtype}: {per_type[qtype]:.4f} ({counts[qtype]})")


def _preflight_reader(reader, model: str, base_url: str) -> None:
    """Ping the reader before a costly run (fail fast, no traceback).

    A dead endpoint otherwise surfaces 19s+ later as a raw httpx
    ConnectError deep inside the replay. Ping once here and exit with the
    exact remediation instead.
    """
    try:
        reader.complete([{"role": "user", "content": "ping"}],
                        temperature=0.0)
    except Exception as exc:
        raise SystemExit(
            f"reader unreachable: model={model!r} base={base_url}\n"
            f"  cause: {exc}\n"
            f"  fix local:  ollama serve  # new terminal\n"
            f"              ollama pull {model}\n"
            f"  fix hosted: pass --reader-api-base + --reader-api-key, "
            f"or set OPENAI_API_KEY"
        ) from exc


def _cmd_eval(args: argparse.Namespace) -> int:
    instances = load_longmemeval(args.data)
    if args.max_instances:
        instances = instances[: args.max_instances]

    reader = make_reader(
        args.reader_api_base, args.reader_api_key, args.reader_model
    )
    _preflight_reader(reader, args.reader_model, args.reader_api_base)
    factory = lambda: _SYSTEMS[args.system](reader)  # noqa: E731
    results = replay(instances, factory)
    report = score_deterministic(results)
    _write_results(args.out, results)

    print(f"system:        {args.system}")
    print(f"instances:     {report.n}")
    print(f"deterministic overall: {report.overall:.4f}")
    for qtype in sorted(report.per_type):
        print(f"  {qtype}: {report.per_type[qtype]:.4f} ({report.counts[qtype]})")

    if args.judge_model:
        judge = make_reader(
            args.judge_api_base or args.reader_api_base,
            args.judge_api_key or args.reader_api_key,
            args.judge_model,
        )
        judged_report, labeled = judge_results(results, judge)
        _write_results(args.out, labeled)
        print(f"judge model:   {args.judge_model}")
        _print_report(
            "judged overall:",
            judged_report.overall,
            judged_report.per_type,
            judged_report.counts,
        )

    print(f"results:       {args.out}")
    return 0


def _cmd_dims(args: argparse.Namespace) -> int:
    reader = make_reader(
        args.reader_api_base, args.reader_api_key, args.reader_model
    )
    _preflight_reader(reader, args.reader_model, args.reader_api_base)
    extract_model = getattr(args, "extract_model", None)
    embed_model = getattr(args, "embed_model", None) or ""
    if args.system == "contextmemory":
        emb = auto_embedder(
            args.reader_api_base, args.reader_api_key, embed_model
        )
        if extract_model and extract_model != args.reader_model:
            # Same write-path model for both write paths (fairness): our
            # extractor runs the shared extraction model, not the small reader.
            xreader = make_reader(
                args.reader_api_base, args.reader_api_key, extract_model
            )
            factory = lambda: CoreMemorySystem(  # noqa: E731
                reader, extractor=LLMExtractor(xreader),
                embedder=emb, container_tag="dims")
        else:
            factory = lambda: CoreMemorySystem(  # noqa: E731
                reader, extractor=LLMExtractor(reader),
                embedder=emb, container_tag="dims")
    elif args.system == "contextmemory-edge":
        emb = auto_embedder(
            args.reader_api_base, args.reader_api_key, embed_model
        )
        factory = lambda: EdgeMemorySystem(  # noqa: E731
            reader, embedder=emb, container_tag="dims-edge"
        )
    else:
        factory = lambda: _SYSTEMS[args.system](reader)  # noqa: E731
    reports = run_dimensions(default_scenarios(), factory)
    print(f"system:        {args.system}")
    print(f"dimensions:    {sum(r.n_probes for r in reports)} probes")
    for report in reports:
        label = (
            f"{report.dimension} overall: {report.overall:.4f}"
            f" ({report.n_probes} probes)"
        )
        print(label)
        for result in report.scenario_results:
            for probe in result.probe_results:
                mark = "ok  " if probe.correct else "FAIL"
                abstain = "(abstain)" if probe.probe.is_abstention_probe else ""
                print(f"  [{mark}] {probe.probe.question} {abstain}")
                print(f"       hyp: {probe.hypothesis[:120]}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    # Deterministic core micro-benchmark: explicitly use NullExtractor +
    # DeterministicHashEmbedder (never LLMExtractor(NullReader()) falling back
    # silently on TypeError).
    if args.system == "contextmemory":
        factory = lambda: CoreMemorySystem(  # noqa: E731
            NullReader(),
            extractor=NullExtractor(),
            embedder=DeterministicHashEmbedder(),
            container_tag="bench",
        )
    elif args.system == "contextmemory-edge":
        factory = lambda: EdgeMemorySystem(  # noqa: E731
            NullReader(),
            embedder=DeterministicHashEmbedder(),
            container_tag="bench-edge",
        )
    else:
        factory = lambda: _SYSTEMS[args.system](NullReader())  # noqa: E731
    report = bench_latency(
        factory,
        n_sessions=args.sessions,
        probes=args.probes,
        seed=args.seed,
    )
    print(f"system:        {args.system}")
    print("mode:          deterministic core (no LLM extraction)")
    print(f"workload:      {report.n_sessions} sessions, {report.n_probes} probes")
    print(report.summary())
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from contextmemory.engine.ollama import DEFAULT_BASE_URL
    from contextmemory.tui import run_tui

    run_tui(
        offline=not args.live,
        container_tag=args.container,
        base_url=args.url or DEFAULT_BASE_URL,
        model=args.model,
        auto_launch=args.auto_launch,
    )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from contextmemory.api import MemoryClient

    cfg = AppConfig.load()
    container = args.container or cfg.container or "brain"
    base_url = args.reader_api_base or cfg.base_url
    api_key = args.reader_api_key or cfg.api_key or "EMPTY"
    model = args.reader_model or cfg.model
    client = MemoryClient.connect(
        container,
        model=model or None,
        base_url=base_url,
        api_key=api_key,
        offline=getattr(args, "offline", False),
    )
    reader = make_reader(base_url, api_key, model)
    answer, report = client.ask(args.question, reader, question_date=None)
    print(f"question: {args.question}")
    print(f"route:    {report.time_mode_name}")
    print(f"tokens:   {report.tokens}")
    print(f"answer:   {answer}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from contextmemory.api import MemoryClient
    from contextmemory.eval.protocol import Session, Turn

    cfg = AppConfig.load()
    container = args.container or cfg.container or "brain"
    offline = getattr(args, "offline", False)
    client = MemoryClient.connect(container, offline=offline)
    turns = []
    for part in args.turn:
        if ":" not in part:
            print(f"ignoring malformed --turn (want role:content): {part!r}",
                  file=sys.stderr)
            continue
        role, content = part.split(":", 1)
        turns.append(Turn(role=role.strip() or "user", content=content))
    if not turns:
        print("no valid turns provided (want --turn role:content)",
              file=sys.stderr)
        return 2
    session = Session(session_id=args.session_id, timestamp=datetime.now(UTC),
                      turns=turns)
    rep = client.session(session)
    print(f"cells:   {rep.cells} (new {rep.new_cells}, dup {rep.dup_cells})")
    print(f"capture: {rep.capture_ms:.3f}ms  extract: {rep.extract_ms:.3f}ms")
    return 0


def _launch_web_observatory() -> None:
    """Launch the Web UI Observatory automatically with real-time backend API."""
    import os
    import socket
    import subprocess
    import time
    import webbrowser

    from contextmemory.server.app import start_server

    def is_port_open(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex(("127.0.0.1", port)) == 0

    # Start real-time HTTP server on port 8765
    if not is_port_open(8765):
        with contextlib.suppress(Exception):
            start_server(8765)

    print("  [Observatory Server] Real-time telemetry backend online at http://127.0.0.1:8765")

    # Start Vite dev server on port 5173
    if not is_port_open(5173):
        web_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web"
        )
        if os.path.isdir(web_dir):
            subprocess.Popen(
                ["npx", "vite", "--port", "5173"],
                cwd=web_dir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.3)

    print("  [Observatory Web UI] Launching live 3D memory brain at http://localhost:5173\n")

    with contextlib.suppress(Exception):
        webbrowser.open("http://localhost:5173")


def _cmd_setup(args: argparse.Namespace) -> int:
    from contextmemory.setup import run_setup, show_config

    if getattr(args, "show", False):
        return show_config()
    return run_setup(
        auto=getattr(args, "auto", False),
        edge=getattr(args, "edge", False),
    )


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Read-only environment & plug-and-play health check."""
    import tempfile

    from contextmemory.integrations import mcp_config_snippet

    cfg = AppConfig.load()
    ok_all = True
    print("ContextMemory doctor\n")

    # Python
    vi = sys.version_info
    py_ver = f"{vi.major}.{vi.minor}.{vi.micro}"
    py_ok = sys.version_info >= (3, 11)
    ok_all &= py_ok
    print(f"  [{'OK  ' if py_ok else 'FAIL'}] Python {py_ver} (need >= 3.11)")

    # C++ core
    try:
        from contextmemory._core import Store as _S

        _probe_store = _S("doctor")
        print(
            f"  [OK  ] C++ ETMC core (_core) loaded "
            f"(SIMD: {_probe_store.simd_backend})"
        )
    except Exception as exc:
        ok_all = False
        print(f"  [FAIL] C++ ETMC core (_core) missing: {exc}")

    # Config
    print(
        f"  [OK  ] Config: container={cfg.container!r} "
        f"mode={cfg.mode or 'auto'} "
        f"provider={cfg.provider or 'auto'} "
        f"model={cfg.model or 'auto'} "
        f"embed_model={cfg.embed_model or 'auto'}"
    )

    # Journal dir writable
    jdir = _journal_path(cfg.container or "brain").parent
    try:
        jdir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=jdir, delete=True):
            pass
        print(f"  [OK  ] Journal dir writable: {jdir}")
    except OSError as exc:
        ok_all = False
        print(f"  [FAIL] Journal dir not writable ({jdir}): {exc}")

    # Ollama probe
    base_url = (cfg.base_url or "http://localhost:11434").rstrip("/")
    try:
        resp = httpx.get(f"{base_url}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in (resp.json().get("models") or [])]
            embed = detect_ollama_embed_model(base_url)
            print(f"  [OK  ] Ollama reachable at {base_url} ({len(models)} models)")
            if embed:
                print(f"  [OK  ] Embedding model detected: {embed}")
            else:
                print("  [WARN] No embedding model installed "
                      "(pull one: ollama pull bge-base-en-v1.5)")
        else:
            print(f"  [WARN] Ollama returned HTTP {resp.status_code} at {base_url}")
    except (httpx.HTTPError, OSError):
        print(f"  [WARN] Ollama not reachable at {base_url} "
              "(offline lexical mode still works)")

    if getattr(args, "mcp_config", False):
        print("\nMCP client config:")
        print(json.dumps(mcp_config_snippet(cfg.container or "brain"), indent=2))
    print("\nStatus:", "READY" if ok_all else "ISSUES FOUND")
    return 0 if ok_all else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the HTTP API & Observatory server in the foreground."""
    from contextmemory.server.app import (
        RequestHandler,
        ThreadedHTTPServer,
        configure_server,
    )

    configure_server(
        auto_connect=not args.offline,
        offline=args.offline,
        api_key=args.api_key or "",
        model=args.model,
        embed_model=args.embed_model,
        base_url=args.url,
    )
    server = ThreadedHTTPServer((args.host, args.port), RequestHandler)
    print(f"ContextMemory HTTP server listening on http://{args.host}:{args.port}")
    print(f"  mode:    {'offline' if args.offline else 'auto-connect'}")
    print(f"  openapi: http://{args.host}:{args.port}/v1/openapi.json")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
    return 0


def _cmd_recall(args: argparse.Namespace) -> int:
    """Print ranked memory hits as JSON (agent/shell read path)."""
    from contextmemory.api import MemoryClient

    cfg = AppConfig.load()
    container = args.container or cfg.container or "brain"
    offline = getattr(args, "offline", False)
    client = (
        MemoryClient(container, embedder=None)
        if offline
        else MemoryClient.connect(container, offline=False)
    )
    report = client.recall(args.query, top_k=args.top_k,
                           token_budget=args.budget)
    if args.json:
        print(json.dumps({
            "query": args.query,
            "route": report.time_mode_name,
            "sufficient": report.sufficient,
            "tokens": report.tokens,
            "hits": [
                {"id": h.cell_id, "text": h.text, "subject": h.subject,
                 "predicate": h.predicate, "score": round(h.score, 4),
                 "projection_hit": h.projection_hit}
                for h in report.hits
            ],
        }, indent=2))
    else:
        print(f"route: {report.time_mode_name}  "
              f"sufficient: {report.sufficient}  tokens: {report.tokens}")
        for h in report.hits:
            mark = "*" if h.projection_hit else "-"
            print(f"{mark} [{h.cell_id}] {h.text}")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    from contextmemory.api import MemoryClient

    cfg = AppConfig.load()
    container = args.container or cfg.container or "brain"
    client = MemoryClient(container, embedder=None)
    prof = client.profile()
    print("static (durable):")
    for h in prof.static_facts[: args.top_k]:
        print(f"- [{h.cell_id}] {h.text}")
    print("dynamic (recent):")
    for h in prof.dynamic_facts[: args.top_k]:
        print(f"- [{h.cell_id}] {h.text}")
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from contextmemory.mcp import main as mcp_main

    mcp_argv = ["--container", args.container]
    if getattr(args, "offline", False):
        mcp_argv.append("--offline")
    if getattr(args, "model", None):
        mcp_argv.extend(["--model", args.model])
    if getattr(args, "embed_model", None):
        mcp_argv.extend(["--embed-model", args.embed_model])
    if getattr(args, "url", None):
        mcp_argv.extend(["--url", args.url])
    return mcp_main(mcp_argv)


def _cmd_chat(args: argparse.Namespace) -> int:
    """Chat with Ollama while ContextMemory tools are available in-process."""
    from contextmemory.engine.ollama import OllamaManager
    from contextmemory.mcp import _TOOLS, MCPServer

    manager = OllamaManager(args.url, timeout=args.timeout)
    if not manager.start_managed():
        print(f"Ollama unavailable: {manager.last_error}", file=sys.stderr)
        return 1
    model = args.model or (manager.list_models(refresh=True) or [None])[0]
    if not model:
        print("No Ollama models found. Pull one with: ollama pull qwen3:4b",
              file=sys.stderr)
        return 1

    reader = manager.reader(model, max_tokens=args.max_tokens)
    # Warm the model once so the first user turn skips the load penalty.
    with contextlib.suppress(Exception):
        reader.warm()
    memory = MCPServer(container=args.container)
    tools = [
        {"type": "function", "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["inputSchema"],
        }}
        for tool in _TOOLS
    ]
    system = (
        "You are an assistant with persistent ContextMemory. Always call "
        "the memory tool for durable user facts and call recall before "
        "answering questions about the user or prior conversations. Do not "
        "claim to remember anything unless the tool returned it. Answer "
        "directly and briefly."
    )
    _launch_web_observatory()
    messages: list[dict] = [{"role": "system", "content": system}]
    print(f"ContextMemory chat | Ollama: {model} | MCP: connected | Observatory: http://localhost:5173")
    print("Type /exit to quit.\n")
    try:
        while True:
            try:
                prompt = input("you> ").strip()
            except EOFError:
                break
            if not prompt:
                continue
            if prompt.lower() in {"/exit", "/quit"}:
                break
            is_question = prompt.rstrip().endswith("?")
            if not is_question and (
                prompt.lower().startswith(("i ", "i'm ", "my ", "remember "))
            ):
                stored = memory._dispatch("memory", {"content": prompt})
                prompt += f"\n\n[ContextMemory write result: {stored}]"
            if is_question:
                retrieved = memory._dispatch("recall", {"query": prompt})
                prompt += f"\n\n[ContextMemory retrieved memory:\n{retrieved}]"
            messages.append({"role": "user", "content": prompt})
            try:
                for _ in range(4):
                    # Fast tool-routing pass (128 tokens): decides tools in
                    # ~200-400ms on a 1B model instead of generating the full
                    # answer budget before acting.
                    message = reader.route_tools_fast(messages, tools)
                    messages.append(message)
                    calls = message.get("tool_calls") or []
                    if not calls:
                        # Stream the visible answer token-by-token: TTFT is
                        # time-to-first-chunk, not full-generation latency.
                        # The routing call above already consumed the tool
                        # decision; re-ask without tools for a clean stream.
                        stream_messages = [
                            m for m in messages
                            if m.get("role") != "tool"
                        ]
                        print("ollama> ", end="", flush=True)
                        chunks: list[str] = []
                        for delta in reader.stream_complete(
                            stream_messages, max_tokens=args.max_tokens
                        ):
                            chunks.append(delta)
                            print(delta, end="", flush=True)
                        print("\n")
                        answer = "".join(chunks).strip()
                        messages.append(
                            {"role": "assistant",
                             "content": answer or "(no response)"}
                        )
                        break
                    for call in calls:
                        fn = call.get("function", {})
                        name = fn.get("name", "")
                        raw_args = fn.get("arguments", {}) or {}
                        call_args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else raw_args
                        )
                        result = memory._dispatch(name, call_args)
                        messages.append({"role": "tool", "content": result})
                else:
                    print("ollama> Tool loop limit reached; please try again.\n")
            except httpx.HTTPError as exc:
                print(f"ollama> request failed: {exc}\n")
    finally:
        reader.close()
        manager.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ContextMemory - memory infrastructure for AI systems.",
        prog="contextmemory",
    )
    # No subcommand → the TUI, which is the product surface.
    sub = parser.add_subparsers(dest="command")

    p_eval = sub.add_parser("eval", help="replay a LongMemEval dataset")
    p_eval.add_argument("--data", required=True, help="LongMemEval JSON data file")
    p_eval.add_argument("--system", required=True, choices=sorted(_SYSTEMS))
    p_eval.add_argument("--reader-api-base", required=True)
    p_eval.add_argument("--reader-api-key", default="EMPTY")
    p_eval.add_argument("--reader-model", required=True)
    p_eval.add_argument(
        "--judge-model", default=None, help="official-style LLM judge model"
    )
    p_eval.add_argument("--judge-api-base", default=None)
    p_eval.add_argument("--judge-api-key", default=None)
    p_eval.add_argument(
        "--max-instances",
        type=int,
        default=0,
        help="limit instances (0 = all)",
    )
    p_eval.add_argument("--out", required=True, help="path for hypothesis JSONL")
    p_eval.set_defaults(func=_cmd_eval)

    p_dims = sub.add_parser("dims", help="run custom-dimension scenarios")
    p_dims.add_argument("--system", required=True, choices=sorted(_SYSTEMS))
    p_dims.add_argument("--reader-api-base", required=True)
    p_dims.add_argument("--reader-api-key", default="EMPTY")
    p_dims.add_argument("--reader-model", required=True)
    p_dims.add_argument("--extract-model", default=None,
                        help="write-path model for contextmemory's extraction "
                             "(default: the reader model)")
    p_dims.add_argument("--embed-model", default=None,
                        help="embedding model for contextmemory (default: auto)")
    p_dims.set_defaults(func=_cmd_dims)

    p_bench = sub.add_parser(
        "bench", help="measure deterministic ingest/answer latency"
    )
    p_bench.add_argument("--system", required=True, choices=sorted(_SYSTEMS))
    p_bench.add_argument("--sessions", type=int, default=200)
    p_bench.add_argument("--probes", nargs="*", default=None)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.set_defaults(func=_cmd_bench)

    p_demo = sub.add_parser(
        "demo", help="launch the TUI brain (offline scripted demo by default)"
    )
    p_demo.add_argument("--live", action="store_true",
                        help="use a local Ollama model for extraction/answers")
    p_demo.add_argument("--container", default="brain")
    p_demo.add_argument(
        "--url", default=None,
        help="Ollama base URL (default http://localhost:11434)",
    )
    p_demo.add_argument(
        "--model", default=None,
        help="Ollama model to use (e.g. qwen3:8b); default = first pulled model",
    )
    p_demo.add_argument(
        "--auto-launch", action="store_true",
        help="launch `ollama serve` under the hood if not already running",
    )
    p_demo.set_defaults(func=_cmd_demo)

    p_ask = sub.add_parser("ask", help="ask the memory brain a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--container", default="brain")
    p_ask.add_argument("--reader-api-base", required=True)
    p_ask.add_argument("--reader-api-key", default="EMPTY")
    p_ask.add_argument("--reader-model", required=True)
    p_ask.set_defaults(func=_cmd_ask)

    p_ingest = sub.add_parser(
        "ingest", help="ingest a turn into memory (role:content)"
    )
    p_ingest.add_argument("--container", default="brain")
    p_ingest.add_argument("--session-id", default="s1")
    p_ingest.add_argument("--turn", action="append", required=True)
    p_ingest.add_argument("--offline", action="store_true",
                          help="skip LLM extraction & embeddings")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_mcp = sub.add_parser(
        "mcp", help="run the MCP server (stdio) for AI tool bridges"
    )
    p_mcp.add_argument("--container", default="brain")
    p_mcp.add_argument("--offline", action="store_true",
                       help="force deterministic zero-model mode")
    p_mcp.add_argument("--model", default=None)
    p_mcp.add_argument("--embed-model", default=None)
    p_mcp.add_argument("--url", default=None)
    p_mcp.set_defaults(func=_cmd_mcp)

    p_setup = sub.add_parser(
        "setup", help="interactive first-run setup (provider, model, container)"
    )
    p_setup.add_argument(
        "--show", action="store_true", help="print current configuration"
    )
    p_setup.add_argument(
        "--auto", action="store_true",
        help="auto-detect Ollama models and configure non-interactively",
    )
    p_setup.add_argument(
        "--edge", action="store_true",
        help="configure zero-LLM Edge AI CPU-only mode (EdgeExtractor + SQ8 SIMD)",
    )
    p_setup.set_defaults(func=_cmd_setup)

    p_doctor = sub.add_parser(
        "doctor",
        help="read-only health check for Python, C++ core, Ollama, and journals",
    )
    p_doctor.add_argument("--mcp-config", action="store_true",
                          help="print copy-pasteable MCP JSON config")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_serve = sub.add_parser(
        "serve", help="run the HTTP API & Observatory server"
    )
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--container", default="brain")
    p_serve.add_argument("--api-key", default=None)
    p_serve.add_argument("--offline", action="store_true")
    p_serve.add_argument("--model", default=None)
    p_serve.add_argument("--embed-model", default=None)
    p_serve.add_argument("--url", default=None)
    p_serve.set_defaults(func=_cmd_serve)

    p_recall = sub.add_parser(
        "recall", help="retrieve ranked memories for a query (no model)"
    )
    p_recall.add_argument("query")
    p_recall.add_argument("--container", default="brain")
    p_recall.add_argument("--top-k", type=int, default=8)
    p_recall.add_argument("--budget", type=int, default=512)
    p_recall.add_argument("--offline", action="store_true")
    p_recall.add_argument("--json", action="store_true",
                          help="machine-readable output")
    p_recall.set_defaults(func=_cmd_recall)

    p_profile = sub.add_parser(
        "profile", help="print the static + dynamic memory profile"
    )
    p_profile.add_argument("--container", default="brain")
    p_profile.add_argument("--top-k", type=int, default=10)
    p_profile.set_defaults(func=_cmd_profile)

    p_chat = sub.add_parser(
        "chat", help="chat with Ollama using ContextMemory MCP tools"
    )
    p_chat.add_argument("--model", default=None,
                        help="Ollama model (default: first installed model)")
    p_chat.add_argument("--url", default="http://localhost:11434")
    p_chat.add_argument("--container", default="brain")
    p_chat.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="per-turn request timeout in seconds (local CPU inference "
             "of long generations can exceed the 120s manager default)",
    )
    p_chat.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help=(
            "generation budget per streamed answer; 1B models answer briefly "
            "and fast at 512-1024 (thinking models like qwen3 need >=512 to "
            "avoid truncating into silence)"
        ),
    )
    p_chat.set_defaults(func=_cmd_chat)

    args = parser.parse_args(argv)
    if args.command is None:
        # `contextmemory` with no subcommand → the TUI product surface.
        return _cmd_demo(argparse.Namespace(
            live=False, container="brain", url=None, model=None,
            auto_launch=False,
        ))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
