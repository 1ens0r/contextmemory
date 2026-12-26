"""Lightweight high-performance HTTP & observability server for ContextMemory.

Provides real-time endpoints for the 3D Web Observatory UI and any HTTP
client (agents, apps, curl):

    GET  /v1/health          - System telemetry and engine status
    GET  /v1/openapi.json    - OpenAPI 3.1 specification
    GET  /v1/graph           - Real-time memory nodes, real edges & clusters
    GET  /v1/metrics         - Live cell counts and MEASURED latency
    GET  /v1/events          - Stream of real-time memory events
    GET  /v1/profile         - Static + dynamic profile (?space_id=brain)
    GET  /v1/timeline        - Version history (?subject=...&predicate=...)
    POST /v1/ask             - Answer with reader (or honest retrieval_only)
    POST /v1/recall          - Ranked hits + sufficiency + tokens
    POST /v1/memories        - Store conversation or direct cell
    POST /v1/forget          - Persist forgetting a memory by id
    POST /v1/memories/{id}/forget - Web UI forget route
"""

from __future__ import annotations

import hmac
import json
import os
import re
import socket
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Any
from urllib.parse import parse_qs, urlparse

from contextmemory.api import MemoryClient
from contextmemory.core import WORLD, kind_name, status_name
from contextmemory.engine.memory import format_evidence
from contextmemory.eval.protocol import Session, Turn

_MAX_BODY_BYTES = 4 * 1024 * 1024  # 4 MB request cap
_FORGET_PATH_RE = re.compile(r"^/v1/memories/(\d+)/forget$")
_EDGE_NAMES = {0: "updates", 1: "extends", 2: "derives", 3: "causal", 4: "related"}

_CLIENTS: dict[str, MemoryClient] = {}
_EVENT_LOG: list[dict[str, Any]] = []
_EVENT_SEQ = 0
_LOCK = threading.Lock()

# Runtime server configuration (set by configure_server / CLI serve).
_SERVER_CONFIG: dict[str, Any] = {
    "auto_connect": False,
    "offline": True,
    "api_key": "",
    "model": None,
    "embed_model": None,
    "base_url": None,
}


def configure_server(
    *,
    auto_connect: bool = False,
    offline: bool = True,
    api_key: str = "",
    model: str | None = None,
    embed_model: str | None = None,
    base_url: str | None = None,
) -> None:
    """Configure how the HTTP server builds clients and enforces auth."""
    with _LOCK:
        _SERVER_CONFIG.update({
            "auto_connect": auto_connect,
            "offline": offline,
            "api_key": api_key or os.environ.get("CONTEXTMEMORY_API_KEY", ""),
            "model": model,
            "embed_model": embed_model,
            "base_url": base_url,
        })
        _CLIENTS.clear()


def _version() -> str:
    try:
        from contextmemory import __version__

        return __version__
    except Exception:
        return "0.1.0"


def get_client(space_id: str = "brain") -> MemoryClient:
    tag = space_id or "brain"
    with _LOCK:
        if tag not in _CLIENTS:
            if _SERVER_CONFIG["auto_connect"] and not _SERVER_CONFIG["offline"]:
                _CLIENTS[tag] = MemoryClient.connect(
                    tag,
                    model=_SERVER_CONFIG["model"],
                    embed_model=_SERVER_CONFIG["embed_model"],
                    base_url=_SERVER_CONFIG["base_url"],
                )
            else:
                _CLIENTS[tag] = MemoryClient(tag)
        return _CLIENTS[tag]


def push_event(event_type: str, data: dict[str, Any]) -> None:
    global _EVENT_SEQ
    with _LOCK:
        _EVENT_SEQ += 1
        evt = {
            "id": f"evt_{int(time.time()*1000)}_{_EVENT_SEQ}",
            "type": event_type,
            "timestamp": int(time.time() * 1000),
            "data": data,
        }
        _EVENT_LOG.append(evt)
        if len(_EVENT_LOG) > 1000:
            del _EVENT_LOG[: len(_EVENT_LOG) - 1000]


def _measured_latency() -> dict[str, Any]:
    """p50/p95 over recent measured query_executed events."""
    with _LOCK:
        samples = [
            float(e["data"].get("latency_ms", 0.0))
            for e in _EVENT_LOG
            if e.get("type") == "query_executed"
            and isinstance(e.get("data"), dict)
            and "latency_ms" in e["data"]
        ][-200:]
    if not samples:
        return {"p50_ms": None, "p95_ms": None, "avg_ms": None, "n": 0}
    ordered = sorted(samples)
    n = len(ordered)
    p50 = ordered[min(int(0.50 * n), n - 1)]
    p95 = ordered[min(int(0.95 * n), n - 1)]
    return {
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "avg_ms": round(sum(samples) / n, 3),
        "n": n,
    }


def _openapi_spec() -> dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "ContextMemory API",
            "version": _version(),
            "description": (
                "Fast, local-first temporal memory layer with deterministic "
                "bounded retrieval and bi-temporal state projections."
            ),
        },
        "paths": {
            "/v1/health": {"get": {"summary": "Health and cell count"}},
            "/v1/graph": {"get": {"summary": "Memory nodes, real edges, and clusters"}},
            "/v1/metrics": {"get": {"summary": "Counts and measured latency"}},
            "/v1/events": {"get": {"summary": "Recent telemetry events"}},
            "/v1/profile": {"get": {"summary": "Static + dynamic user profile"}},
            "/v1/timeline": {
                "get": {"summary": "Version history for subject/predicate"}
            },
            "/v1/memories": {
                "post": {"summary": "Store a conversation or direct cell"}
            },
            "/v1/recall": {
                "post": {"summary": "Retrieve ranked hits and sufficiency"}
            },
            "/v1/ask": {
                "post": {"summary": "Recall evidence and answer (if reader set)"}
            },
            "/v1/forget": {
                "post": {"summary": "Forget a memory cell by id (persisted)"}
            },
            "/v1/memories/{id}/forget": {
                "post": {"summary": "Forget a memory cell by URL id"}
            },
        },
    }


def build_graph_response(space_id: str = "brain") -> dict[str, Any]:
    client = get_client(space_id)
    store = client.engine.store
    all_hits = store.list_cells(limit=200, include_inactive=True)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    clusters: list[dict[str, Any]] = []

    seen_nodes: set[str] = set()
    entity_map: dict[str, list[str]] = {}

    for hit in all_hits:
        nid = str(hit.cell_id)
        if nid in seen_nodes:
            continue
        seen_nodes.add(nid)

        node = {
            "id": nid,
            "space_id": space_id,
            "cell_id": hit.cell_id,
            "text": hit.text,
            "subject": hit.subject or "Memory",
            "predicate": hit.predicate or "relates",
            "object": hit.object or "Fact",
            "kind": kind_name(hit.kind),
            "status": status_name(hit.status),
            "confidence": hit.confidence,
            "salience": hit.salience,
            "observed_at": hit.observed_at or hit.valid_from,
            "valid_from": hit.valid_from,
            "valid_until": hit.valid_until,
            "root_id": str(hit.root_id),
            "parent_id": str(hit.parent_id),
            "tags": list(hit.tags),
            "entities": [hit.subject, hit.object] if hit.subject and hit.object else [],
            "created_at": hit.observed_at or hit.valid_from,
            "updated_at": hit.observed_at or hit.valid_from,
        }
        nodes.append(node)

        subj = (hit.subject or "").strip()
        if subj:
            entity_map.setdefault(subj, []).append(nid)

    # Pull REAL edges from the C++ ETMC store first.
    raw_edges = store.list_edges(limit=1000)
    for re_edge in raw_edges:
        frm = str(re_edge["from_id"])
        to = str(re_edge["to_id"])
        if frm in seen_nodes and to in seen_nodes:
            edges.append({
                "id": f"e_{re_edge['id']}",
                "from": frm,
                "to": to,
                "type": _EDGE_NAMES.get(int(re_edge["type"]), "related"),
                "derived": False,
            })

    # Entity clusters (and derived fallback edges only when store has no edges).
    edge_idx = 1
    for ent, member_nids in entity_map.items():
        if len(member_nids) > 1:
            if not edges:
                for i in range(len(member_nids) - 1):
                    edges.append({
                        "id": f"de_{edge_idx}",
                        "from": member_nids[i],
                        "to": member_nids[i + 1],
                        "type": "entity",
                        "derived": True,
                    })
                    edge_idx += 1
            clusters.append({
                "id": f"c_{ent.lower()}",
                "type": "entity",
                "label": ent,
                "member_ids": member_nids,
                "count": len(member_nids),
            })

    if not nodes:
        now_ts = int(time.time() * 1000)
        nodes.append({
            "id": "root_0",
            "space_id": space_id,
            "cell_id": 0,
            "text": (
                "ContextMemory Neural Core Online - Awaiting long-term memory inputs."
            ),
            "subject": "System",
            "predicate": "status",
            "object": "Online",
            "kind": "world",
            "status": "active",
            "confidence": 1.0,
            "salience": 1.0,
            "observed_at": now_ts,
            "valid_from": now_ts,
            "valid_until": 2**62,
            "root_id": "root_0",
            "parent_id": "",
            "tags": ["system", "core"],
            "entities": ["System"],
            "created_at": now_ts,
            "updated_at": now_ts,
        })

    return {
        "space_id": space_id,
        "generation": int(time.time()),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
        "clusters": clusters,
    }


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class RequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass  # Suppress default HTTP console spam

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def _json(self, status_code: int, payload: dict[str, Any]) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def _authorized(self) -> bool:
        expected = _SERVER_CONFIG.get("api_key") or os.environ.get(
            "CONTEXTMEMORY_API_KEY", ""
        )
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        supplied = auth[len("Bearer "):].strip()
        return hmac.compare_digest(supplied, expected)

    def _forget_id(self, space_id: str, mid: int) -> None:
        if mid <= 0:
            self._json(400, {"error": "id must be positive"})
            return
        client = get_client(space_id)
        if client.forget(mid):
            push_event("memory_forgotten", {"cell_id": mid})
            self._json(200, {"status": "ok", "forgot": mid})
            return
        self._json(404, {"error": f"memory {mid} not found"})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path == "/v1/health":
            client = get_client("brain")
            return self._json(200, {
                "status": "ok",
                "service": "contextmemory",
                "version": _version(),
                "mode": "local",
                "uptime_ms": int(time.time() * 1000),
                "cell_count": client.engine.store.cell_count,
            })

        if parsed.path == "/v1/openapi.json":
            return self._json(200, _openapi_spec())

        if not self._authorized():
            return self._json(401, {"error": "Unauthorized"})

        if parsed.path == "/v1/graph":
            space_id = qs.get("space_id", ["brain"])[0]
            return self._json(200, build_graph_response(space_id))

        if parsed.path == "/v1/metrics":
            space_id = qs.get("space_id", ["brain"])[0]
            client = get_client(space_id)
            store = client.engine.store
            active_cnt = len(
                store.list_cells(limit=100_000, include_inactive=False)
            )
            return self._json(200, {
                "health": {
                    "status": "ok",
                    "service": "contextmemory",
                    "version": _version(),
                },
                "stats": {
                    "spaces": len(_CLIENTS) or 1,
                    "memories": store.cell_count,
                    "active": active_cnt,
                    "episodes": store.episode_count,
                    "edges": store.edge_count,
                    "generation": int(time.time()),
                },
                "latency": _measured_latency(),
                "counts": {
                    "active": active_cnt,
                    "total": store.cell_count,
                    "episodes": store.episode_count,
                    "spaces": len(_CLIENTS) or 1,
                },
            })

        if parsed.path == "/v1/events":
            with _LOCK:
                return self._json(200, {"events": list(_EVENT_LOG)})

        if parsed.path == "/v1/profile":
            space_id = qs.get("space_id", ["brain"])[0]
            client = get_client(space_id)
            prof = client.profile()
            return self._json(200, {
                "static": [
                    {"id": str(h.cell_id), "text": h.text,
                     "subject": h.subject, "predicate": h.predicate,
                     "confidence": h.confidence}
                    for h in prof.static_facts[:20]
                ],
                "dynamic": [
                    {"id": str(h.cell_id), "text": h.text,
                     "subject": h.subject, "predicate": h.predicate}
                    for h in prof.dynamic_facts[:20]
                ],
            })

        if parsed.path == "/v1/timeline":
            space_id = qs.get("space_id", ["brain"])[0]
            subject = qs.get("subject", [""])[0].strip()
            predicate = qs.get("predicate", [""])[0].strip()
            if not subject or not predicate:
                return self._json(
                    400, {"error": "subject and predicate query params required"}
                )
            client = get_client(space_id)
            proj = client.projection(subject, predicate)
            active_id = proj.active_cell if proj else 0
            chain = client.timeline(subject, predicate)
            return self._json(200, {
                "subject": subject,
                "predicate": predicate,
                "versions": [
                    {
                        "id": str(h.cell_id),
                        "text": h.text,
                        "object": h.object,
                        "status": (
                            "current"
                            if h.cell_id == active_id
                            else status_name(h.status)
                        ),
                        "valid_from": h.valid_from,
                        "valid_until": h.valid_until,
                    }
                    for h in chain
                ],
            })

        return self._json(404, {"error": "Not Found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not self._authorized():
            return self._json(401, {"error": "Unauthorized"})

        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._json(400, {"error": "Invalid Content-Length"})
        if content_length < 0 or content_length > _MAX_BODY_BYTES:
            return self._json(413, {"error": "Request body too large (max 4 MB)"})

        body_bytes = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            body = json.loads(body_bytes.decode("utf-8"))
            if not isinstance(body, dict):
                body = {}
        except Exception:
            return self._json(400, {"error": "Invalid JSON body"})

        m_forget = _FORGET_PATH_RE.match(parsed.path)
        if m_forget:
            space_id = str(body.get("space_id", body.get("container", "brain")))
            return self._forget_id(space_id, int(m_forget.group(1)))

        if parsed.path == "/v1/ask":
            query = str(body.get("query", "")).strip()
            space_id = str(body.get("space_id", "brain"))

            start_t = time.perf_counter()
            client = get_client(space_id)
            mode = "retrieval_only"
            if client.reader is not None:
                answer, recall_rep = client.ask(query)
                mode = "reader"
            else:
                recall_rep = client.recall(query, top_k=6)
                if recall_rep.hits:
                    top_preview = recall_rep.hits[0].text
                    answer = (
                        f"Retrieval-only mode (no LLM reader configured). "
                        f"Top match of {len(recall_rep.hits)}: {top_preview}"
                    )
                else:
                    answer = "No matching memories found for this query."
            latency_ms = round((time.perf_counter() - start_t) * 1000, 2)

            hits = [
                {
                    "id": str(h.cell_id),
                    "text": h.text,
                    "score": h.score,
                    "subject": h.subject,
                    "predicate": h.predicate,
                    "object": h.object,
                    "salience": h.salience,
                    "kind": kind_name(h.kind),
                }
                for h in recall_rep.hits
            ]
            evidence = format_evidence(recall_rep.pack) if recall_rep.pack else ""
            tokens = recall_rep.pack.tokens if recall_rep.pack else 0
            push_event("query_executed", {
                "query": query,
                "hits": hits,
                "latency_ms": latency_ms,
                "tokens": tokens,
            })

            return self._json(200, {
                "trace_id": f"tr_{int(time.time()*1000)}",
                "query": query,
                "mode": mode,
                "answer": answer,
                "evidence": evidence,
                "sufficient": recall_rep.sufficient,
                "hits": hits,
                "candidates": hits,
                "trace": {"latency_ms": latency_ms, "route": recall_rep.time_mode_name},
                "tokens": tokens,
            })

        if parsed.path == "/v1/memories":
            content = str(body.get("content", "")).strip()
            if not content:
                return self._json(400, {"error": "content is required"})
            container = str(body.get("container", body.get("space_id", "brain")))
            client = get_client(container)

            subject = str(body.get("subject", "") or "").strip()
            predicate = str(body.get("predicate", "") or "").strip()
            obj = str(body.get("object", "") or "").strip()
            if subject and predicate:
                cid = client.add(
                    content,
                    subject=subject,
                    predicate=predicate,
                    object=obj,
                    kind=int(body.get("kind", WORLD)),
                    tags=list(body.get("tags", []) or []),
                    entities=list(body.get("entities", []) or []),
                )
                cells_added = 1 if cid else 0
            else:
                session = Session(
                    session_id=f"web_{int(time.time()*1000)}",
                    timestamp=datetime.now(UTC),
                    turns=[Turn(role="user", content=content)],
                )
                rep = client.session(session)
                cells_added = rep.new_cells

            push_event("memory_created", {
                "content": content,
                "cells_added": cells_added,
                "total_cells": client.engine.store.cell_count,
            })

            return self._json(200, {
                "status": "ok",
                "cells_added": cells_added,
                "total_cells": client.engine.store.cell_count,
            })

        if parsed.path == "/v1/recall":
            query = str(body.get("query", "")).strip()
            if not query:
                return self._json(400, {"error": "query is required"})
            space_id = str(body.get("space_id", body.get("container", "brain")))
            try:
                top_k = max(1, min(32, int(body.get("top_k", 6))))
            except (TypeError, ValueError):
                top_k = 6
            start_t = time.perf_counter()
            client = get_client(space_id)
            recall_rep = client.recall(query, top_k=top_k)
            latency_ms = round((time.perf_counter() - start_t) * 1000, 2)
            hits = [
                {
                    "id": str(h.cell_id), "text": h.text, "score": h.score,
                    "subject": h.subject, "predicate": h.predicate,
                    "object": h.object, "kind": kind_name(h.kind),
                    "status": status_name(h.status),
                }
                for h in recall_rep.hits
            ]
            push_event("query_executed", {
                "query": query, "hits": hits, "latency_ms": latency_ms,
            })
            return self._json(200, {
                "query": query,
                "hits": hits,
                "sufficient": recall_rep.sufficient,
                "tokens": recall_rep.pack.tokens if recall_rep.pack else 0,
                "latency_ms": latency_ms,
            })

        if parsed.path == "/v1/forget":
            try:
                mid = int(body.get("id", 0))
            except (TypeError, ValueError):
                return self._json(400, {"error": "id must be an integer"})
            space_id = str(body.get("space_id", body.get("container", "brain")))
            return self._forget_id(space_id, mid)

        return self._json(404, {"error": "Not Found"})


def is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_server(
    port: int = 8765,
    host: str = "127.0.0.1",
) -> HTTPServer | None:
    if is_port_open(port):
        return None

    server = ThreadedHTTPServer((host, port), RequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


if __name__ == "__main__":
    print("Starting ContextMemory Observatory Server on http://127.0.0.1:8765")
    server = ThreadedHTTPServer(("127.0.0.1", 8765), RequestHandler)
    server.serve_forever()
