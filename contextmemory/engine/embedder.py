"""Embedder interface and plug-and-play semantic embedders.

Embeddings feed the dense vector retrieval channel and write-time semantic
graph linking. Providers supported out of the box (zero extra dependencies,
``httpx`` only):

* :class:`OllamaEmbedder` — native ``/api/embed`` (with ``/api/embeddings``
  fallback) for local models (``bge-base-en-v1.5``, ``nomic-embed-text``,
  ``mxbai-embed-large``, etc.).
* :class:`OpenAICompatEmbedder` — ``/v1/embeddings`` for OpenAI, vLLM,
  LM Studio, Together, and any compatible server.
* :func:`auto_embedder` — zero-config probe that picks the best available
  real embedding model and returns ``None`` offline (NEVER silently injects
  random hash vectors).

:class:`DeterministicHashEmbedder` exists ONLY for unit tests and
deterministic micro-benchmarks.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Protocol

import httpx

_EMBED_PATTERNS = (
    "bge",
    "nomic-embed",
    "mxbai-embed",
    "all-minilm",
    "snowflake-arctic-embed",
    "gte-",
    "e5-",
    "embed",
)
_PREFERRED_EMBED_ORDER = (
    "bge-base",
    "bge-m3",
    "bge-large",
    "nomic-embed",
    "mxbai-embed",
    "bge",
    "all-minilm",
    "snowflake-arctic-embed",
    "embed",
)


class Embedder(Protocol):
    """Maps text to dense vectors."""

    @property
    def dim(self) -> int:
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class DeterministicHashEmbedder:
    """Pseudo-random but reproducible embeddings derived from text hashes.

    Not semantically meaningful — only deterministic. Use for integration
    tests and the deterministic latency bench, not for real retrieval quality.
    """

    def __init__(self, dim: int = 64, seed: int = 42) -> None:
        self._dim = dim
        self._seed = seed

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(f"{self._seed}:{text}".encode()).digest()
        vec = []
        for i in range(self._dim):
            b = digest[i % len(digest)]
            v = ((b / 255.0) - 0.5) * 2.0  # ~[-1, 1]
            vec.append(v)
        # Normalize.
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class OllamaEmbedder:
    """Local semantic embedder backed by Ollama's ``/api/embed`` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        keep_alive: str = "10m",
        dim: int = 0,
    ) -> None:
        self._model = model
        self._keep_alive = keep_alive
        self._dim = dim
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self._client = httpx.Client(
            base_url=root,
            timeout=timeout,
            headers=headers,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.post(
            "/api/embed",
            json={
                "model": self._model,
                "input": texts,
                "keep_alive": self._keep_alive,
            },
        )
        if resp.status_code == 404:
            # Older Ollama fallback: one prompt per request on /api/embeddings.
            out: list[list[float]] = []
            for text in texts:
                r = self._client.post(
                    "/api/embeddings",
                    json={
                        "model": self._model,
                        "prompt": text,
                        "keep_alive": self._keep_alive,
                    },
                )
                r.raise_for_status()
                vec = [float(x) for x in r.json()["embedding"]]
                out.append(vec)
            if out and self._dim == 0:
                self._dim = len(out[0])
            return out
        resp.raise_for_status()
        data = resp.json()
        raw = data.get("embeddings") or []
        vecs = [[float(x) for x in row] for row in raw]
        if len(vecs) != len(texts):
            raise RuntimeError(
                f"embedder returned {len(vecs)} vectors for {len(texts)} inputs"
            )
        if vecs and self._dim == 0:
            self._dim = len(vecs[0])
        return vecs

    def close(self) -> None:
        self._client.close()


class OpenAICompatEmbedder:
    """OpenAI-compatible ``/v1/embeddings`` client (OpenAI, vLLM, LM Studio)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
        dim: int = 0,
    ) -> None:
        self._model = model
        self._dim = dim
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        self._client = httpx.Client(
            base_url=root,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.post(
            "/v1/embeddings",
            json={"model": self._model, "input": texts},
        )
        resp.raise_for_status()
        rows = sorted(resp.json().get("data", []), key=lambda r: r.get("index", 0))
        vecs = [[float(x) for x in r["embedding"]] for r in rows]
        if len(vecs) != len(texts):
            raise RuntimeError(
                f"embedder returned {len(vecs)} vectors for {len(texts)} inputs"
            )
        if vecs and self._dim == 0:
            self._dim = len(vecs[0])
        return vecs

    def close(self) -> None:
        self._client.close()


def detect_ollama_embed_model(
    base_url: str = "http://localhost:11434",
    timeout: float = 1.5,
) -> str | None:
    """Return the best installed Ollama embedding model, or ``None``."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    try:
        resp = httpx.get(f"{root}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return None
        models = [
            str(m.get("name") or m.get("model") or "")
            for m in (resp.json().get("models") or [])
        ]
    except (httpx.HTTPError, OSError, ValueError):
        return None
    candidates = [
        name for name in models
        if name and any(pat in name.lower() for pat in _EMBED_PATTERNS)
    ]
    if not candidates:
        return None

    def _rank(name: str) -> tuple[int, str]:
        ln = name.lower()
        for idx, pat in enumerate(_PREFERRED_EMBED_ORDER):
            if pat in ln:
                return (idx, name)
        return (len(_PREFERRED_EMBED_ORDER), name)

    candidates.sort(key=_rank)
    return candidates[0]


def auto_embedder(
    base_url: str = "http://localhost:11434",
    api_key: str = "",
    model: str = "",
    *,
    timeout: float = 60.0,
) -> Embedder | None:
    """Zero-config factory returning a real semantic embedder, or ``None``.

    Order:
    1. Explicit ``model`` argument or ``CONTEXTMEMORY_EMBED_MODEL`` env var.
    2. Local Ollama auto-detection (``/api/tags`` -> best embed model).
    3. OpenAI-compatible ``/v1/embeddings`` when a non-Ollama endpoint + model
       are explicitly configured.

    Returns ``None`` when no real embedding backend is available.
    """
    chosen = (model or os.environ.get("CONTEXTMEMORY_EMBED_MODEL", "")).strip()
    root = (base_url or "http://localhost:11434").rstrip("/")
    probe_root = root[: -len("/v1")] if root.endswith("/v1") else root

    # Probe Ollama native endpoint first.
    ollama_up = False
    try:
        resp = httpx.get(f"{probe_root}/api/tags", timeout=1.0)
        ollama_up = resp.status_code == 200
    except (httpx.HTTPError, OSError):
        ollama_up = False

    if ollama_up:
        embed_name = chosen or detect_ollama_embed_model(probe_root, timeout=1.0)
        if embed_name:
            return OllamaEmbedder(
                probe_root,
                embed_name,
                api_key=api_key or None,
                timeout=timeout,
            )
        return None

    is_remote = "localhost" not in probe_root and "127.0.0.1" not in probe_root
    if chosen and (api_key or is_remote):
        return OpenAICompatEmbedder(
            probe_root,
            api_key or "EMPTY",
            chosen,
            timeout=timeout,
        )
    return None