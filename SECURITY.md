# Security Policy

## Security Posture

ContextMemory is designed to be **local-first and auditable**:

- The C++20 memory core has **zero third-party runtime dependencies** and makes **no outbound network calls**.
- Memory journals are stored locally per container tag (isolated on disk) with CRC32 record framing, `fsync`/`_commit` durability, cross-process file locking, and timestamped backup of corrupt files rather than silent truncation.
- `forget()` marks memories as `Forgotten` and immediately compacts them out of active retrieval and projections across restarts.
- Optional LLM / embedding backends (Ollama, OpenAI-compatible APIs) are only contacted when explicitly configured.

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.5.x` | Yes |
| `< 0.5.0` | No (upgrade to latest) |

## Reporting a Vulnerability

Please do **not** open a public issue with exploit details for security vulnerabilities.

Instead, report vulnerabilities privately via **GitHub Security Advisories** (`https://github.com/1ens0r/contextmemory/security/advisories/new`). Include:

- A clear description of the issue and affected component (`core/`, `server/`, `mcp.py`, etc.).
- Minimal reproduction steps or proof-of-concept.
- Potential impact (data leak across containers, path traversal, journal corruption, memory safety, etc.).

We will acknowledge reports promptly and coordinate a fix before public disclosure.
