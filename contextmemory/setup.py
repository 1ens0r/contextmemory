"""Interactive & zero-question setup wizard for ContextMemory (stdlib only).

``contextmemory setup`` walks a new user through provider, model, embedding
model, and container. ``contextmemory setup --auto`` detects Ollama and its
best chat + embedding models automatically, saves ``AppConfig``, and prints
ready-to-paste MCP client JSON.

Re-running setup is safe: existing values become the defaults.
"""

from __future__ import annotations

import json
import sys

from .config import BUILDING_CHOICES, DEFAULT_BUILDING, AppConfig
from .engine.embedder import detect_ollama_embed_model
from .integrations import mcp_config_snippet

_OLLAMA_DEFAULT = "http://localhost:11434"
_EMBED_HINTS = ("bge", "nomic-embed", "mxbai-embed", "all-minilm", "embed", "e5-")


def _prompt(text: str, default: str = "") -> str:
    hint = f" [{default}]" if default else ""
    try:
        raw = input(f"{text}{hint}: ").strip()
    except EOFError:
        return default
    return raw or default


def _choose_numbered(title: str, options: list[str], default_idx: int = 0) -> int:
    print(f"\n{title}")
    for i, opt in enumerate(options):
        mark = " (current)" if i == default_idx else ""
        print(f"  {i + 1}) {opt}{mark}")
    while True:
        raw = _prompt(f"Pick 1-{len(options)}", str(default_idx + 1))
        try:
            idx = int(raw) - 1
        except ValueError:
            print("Enter a number.", file=sys.stderr)
            continue
        if 0 <= idx < len(options):
            return idx
        print(f"Enter 1-{len(options)}.", file=sys.stderr)


def _probe_ollama(base_url: str, timeout: float = 2.0) -> list[str]:
    """Return model names from an Ollama server, or [] when unreachable."""
    import urllib.request

    try:
        with urllib.request.urlopen(
            base_url.rstrip("/") + "/api/tags", timeout=timeout
        ) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []
    models = []
    for m in data.get("models", []) or []:
        name = m.get("name") or m.get("model")
        if name:
            models.append(name)
    return models


def _pick_chat_model(models: list[str], *, edge: bool = False) -> str:
    chat = [m for m in models if not any(h in m.lower() for h in _EMBED_HINTS)]
    if not chat:
        return ""
    prefs = (
        (
            "gemma4:e2b",
            "qwen3.5:2b",
            "gemma4:e4b",
            "qwen3.5:4b",
            "qwen2.5:1.5b",
            "gemma3:4b",
            "qwen3:4b",
            "gemma3:1b",
        )
        if edge
        else ("qwen2.5:7b", "qwen3:4b", "gemma3:4b", "qwen2.5:1.5b")
    )
    for pref in prefs:
        if pref in chat:
            return pref
    return chat[0]


def run_setup(*, auto: bool = False, edge: bool = False) -> int:
    print("ContextMemory setup — local-first memory for your model.\n")
    cfg = AppConfig.load()
    base_url = cfg.base_url or _OLLAMA_DEFAULT

    if auto or edge:
        found = _probe_ollama(base_url)
        embed_model = detect_ollama_embed_model(base_url) or "" if found else ""
        chat_model = _pick_chat_model(found, edge=edge) if found else ""
        provider = "ollama" if found else ""
        mode = "edge" if edge else "auto"
        cfg.complete_onboarding(
            building=cfg.building or DEFAULT_BUILDING,
            provider=provider,
            model=chat_model,
            extract_model="" if edge else chat_model,
            embed_model=embed_model,
            base_url=base_url,
            container=cfg.container or "brain",
            mode=mode,
        )
        print(f"Auto-configured ContextMemory (mode={mode}):")
        print(f"  provider:    {provider or 'offline (Ollama not reachable)'}")
        print(f"  mode:        {mode}" + (
            " (zero-LLM EdgeExtractor + SQ8 SIMD)" if edge else ""
        ))
        print(f"  model:       {chat_model or '(none)'}")
        print(f"  embed_model: {embed_model or '(lexical-only)'}")
        print(f"  container:   {cfg.container}")
        print("\nMCP client snippet (Claude Code / Cursor / OpenCode):")
        print(json.dumps(mcp_config_snippet(cfg.container), indent=2))
        return 0

    # 1. What are you building?
    keys = list(BUILDING_CHOICES)
    labels = list(BUILDING_CHOICES.values())
    try:
        cur_building = keys.index(cfg.building)
    except ValueError:
        cur_building = 0
    building = keys[
        _choose_numbered("What are you building?", labels, cur_building)
    ]

    # 2. Provider.
    providers = ["ollama (local, recommended)", "offline (no model)"]
    cur_prov = 0 if cfg.provider in ("", "ollama") else 1
    provider_choice = _choose_numbered("Model provider?", providers, cur_prov)

    model = cfg.model
    embed_model = cfg.embed_model
    if provider_choice == 0:
        base_url = _prompt("Ollama base URL", base_url)
        print("Probing Ollama…")
        found = _probe_ollama(base_url)
        if found:
            print(f"Ollama reachable ({len(found)} model(s)).")
            chat_models = [
                m for m in found if not any(h in m.lower() for h in _EMBED_HINTS)
            ] or found
            default_idx = chat_models.index(model) if model in chat_models else 0
            model = chat_models[
                _choose_numbered(
                    "Which chat/extraction model?", chat_models, default_idx
                )
            ]
            detected_embed = detect_ollama_embed_model(base_url) or ""
            embed_model = _prompt(
                "Embedding model (empty = lexical-only)",
                detected_embed or embed_model,
            )
            provider = "ollama"
        else:
            print(
                f"Ollama not reachable at {base_url}. "
                "Setup continues; start it later with `ollama serve` "
                "and re-run `contextmemory setup` to pick a model.",
                file=sys.stderr,
            )
            model = _prompt(
                "Model name (e.g. qwen3:4b, empty = auto-detect later)", model
            )
            embed_model = _prompt(
                "Embedding model (e.g. bge-base-en-v1.5, empty = auto)", embed_model
            )
            provider = "ollama"
    else:
        provider = ""
        model = ""
        embed_model = ""

    # 3. Container.
    container = _prompt("Memory container tag", cfg.container or "brain")

    cfg.complete_onboarding(
        building=building or DEFAULT_BUILDING,
        provider=provider,
        model=model,
        extract_model=model,
        embed_model=embed_model,
        base_url=base_url,
        container=container or "brain",
    )
    print("\nSaved configuration:")
    print(f"  building:    {cfg.resolve_building_label()}")
    print(f"  provider:    {provider or 'offline'}")
    print(f"  model:       {model or '(automatic)'}")
    print(f"  embed_model: {embed_model or '(lexical-only)'}")
    print(f"  container:   {cfg.container}")
    print("\nNext steps:")
    print("  contextmemory doctor          # verify your install")
    print("  contextmemory demo            # watch the brain work")
    if provider == "ollama":
        print(
            f"  contextmemory chat --model {model or '<model>'}  # talk with memory"
        )
    print("\nMCP client snippet:")
    print(json.dumps(mcp_config_snippet(cfg.container), indent=2))
    return 0


def show_config() -> int:
    cfg = AppConfig.load()
    print(f"onboarded:   {cfg.onboarded}")
    print(f"building:    {cfg.resolve_building_label()} ({cfg.building})")
    print(f"mode:        {cfg.mode or 'auto'}")
    print(f"provider:    {cfg.provider or 'offline'}")
    print(f"model:       {cfg.model or '(automatic)'}")
    print(f"embed_model: {cfg.embed_model or '(automatic)'}")
    print(f"base_url:    {cfg.base_url}")
    print(f"container:   {cfg.container}")
    return 0
