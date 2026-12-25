"""Structured extraction — the write path's only LLM use.

The architecture constraint: the write path performs a single-pass extraction
per session (Qwen3 non-thinking mode), then hands compact CellInput records to
the C++ core's deterministic reconcile. Extraction must prefer an empty list
over invented facts and must distinguish user statements, assistant claims,
tool observations, plans, and speculation.

The extractor is model-agnostic: any OpenAI-compatible endpoint works (frontier
APIs, Ollama, llama.cpp, vLLM, LM Studio).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Protocol

from ..core import WORLD, CellInput, to_ms
from ..eval.protocol import ReaderClient, Session

_KINDS = {"world": WORLD, "preference": 1, "opinion": 2, "experience": 3,
          "procedure": 4}

_SCHEMA = {
    "type": "object",
    "properties": {
        "cells": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                    "kind": {"type": "string",
                             "enum": ["world", "preference", "opinion",
                                      "experience", "procedure"]},
                    "confidence": {"type": "number", "minimum": 0,
                                   "maximum": 1},
                    "salience": {"type": "number", "minimum": 0, "maximum": 1},
                    "event_date": {"type": "string", "description":
                                   "ISO date of when the statement became "
                                   "true; empty if unknown"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "evidence_span": {"type": "string"},
                },
                "required": ["text"],
            },
        }
    },
    "required": ["cells"],
}

_PROMPT = """Extract durable facts, events, preferences, and concrete \
details from this conversation for a long-term memory system.

<conversation>
{transcript}
</conversation>

Return ONLY a JSON object with a "cells" array. Each cell is one \
self-contained factual statement with:
- "text": one concise, self-contained fact (resolve pronouns, keep exact names)
- "subject": canonical entity the fact is about — use "user" for the primary \
user, or the person/tool's lowercase name in multi-speaker or technical chats \
(e.g. "alice", "bob", "service_x")
- "predicate": canonical normalized attribute — prefer one of: \
"location", "employer", "job_title", "name", "preference", "hobby", "pet", \
"plan", "skill", "project", "relationship", "education", "health", \
"possession", "service", "schedule", "algorithm", "deadline", "event", "fact".
- "object": the normalized value (e.g. "Seattle", "Globex", "OAuth2")
- "kind": "world" | "preference" | "opinion" | "experience" | "procedure"
- "confidence": 0..1 (opinions only; 1.0 for stated facts)
- "salience": 0..1 how important this is for future answers
- "event_date": ISO date when the fact/event occurred (resolve relative words \
like "yesterday", "last week", or month/day mentions against session date \
{today}); empty if unknown
- "tags": 1-4 short routing tags, lowercase with underscores
- "entities": proper-noun entity names (people, orgs, cities, tools, shops)
- "evidence_span": the exact quoted source phrase supporting the fact

Rules:
- Emit ONE atomic cell per distinct attribute (e.g. if someone states both a
  name and a city, or an employer and a job title, or multiple inherited/bought
  items, emit separate cells so updating or retrieving one never hides another).
- Capture EVERY explicit number, date, time, duration, item, shop/place,
  favorite food/ingredient, and named entity stated by the user or named
  speakers — casual "by the way" remarks are often asked about later.
- Also capture concrete factual answers, schedules, or tool mappings stated by
  the assistant when they answer a specific user question (skip generic advice
  or boilerplate tutorials).
- In multi-speaker dialogues (e.g. "Alice: ...", "Bob: ..."), attribute
  each fact strictly to the exact speaker or person it describes — never swap
  speakers or merge one speaker's plans/realizations onto the other.
- Skip small talk, greetings, and generic filler.
- If the conversation has no durable facts, return {{"cells": []}}.
- NEVER invent a fact. If unsure, omit it.
- Respond with ONLY the JSON object. No thinking, no explanation, no markdown.

Example response shape (do not copy these facts):
{{"cells": [
  {{"text": "The user's name is Alex.", "subject": "user",
    "predicate": "name", "object": "Alex", "kind": "world",
    "confidence": 1.0, "salience": 0.9, "event_date": "",
    "tags": ["identity"], "entities": ["Alex"],
    "evidence_span": "My name is Alex."}},
  {{"text": "The user lives in Seattle.", "subject": "user",
    "predicate": "location", "object": "Seattle", "kind": "world",
    "confidence": 1.0, "salience": 0.8, "event_date": "",
    "tags": ["location"], "entities": ["Seattle"],
    "evidence_span": "I moved to Seattle."}}
]}}
"""

_EXTRACTION_MAX_TOKENS = 1536
_WINDOW_CHARS = 8000
_ASSISTANT_COMPACT_THRESHOLD = 1200

_MONTH_NUMS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_WORD_NUMS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "couple": 2, "few": 3,
}
_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_NAMED_SPEAKER_RE = re.compile(r"^[A-Z][a-zA-Z0-9_ -]{1,22}:\s")
_SIGNAL_LINE_RE = re.compile(
    r"\d|:\s*\S|\b(?:shift|sunday|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|algorithm|implemented|tool|schedule|assigned)\b",
    re.IGNORECASE,
)


class Extractor(Protocol):
    """Turn a session into a small set of structured cells."""

    def extract(self, session: Session) -> list[CellInput]:
        ...


def _safe_dt(year: int, month: int, day: int) -> int:
    if not (1 <= month <= 12 and 1 <= day <= 31 and 1900 <= year <= 2100):
        return 0
    try:
        return to_ms(datetime(year, month, day))
    except ValueError:
        return 0


def _word_or_int(tok: str) -> int:
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return _WORD_NUMS.get(t, 0)


def _last_weekday(reference: datetime, target_wd: int) -> datetime:
    """Most recent occurrence of ``target_wd`` strictly before ``reference``."""
    ref_d = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    delta = (ref_d.weekday() - target_wd) % 7
    if delta == 0:
        delta = 7
    return ref_d - timedelta(days=delta)


def _next_weekday(reference: datetime, target_wd: int) -> datetime:
    ref_d = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    delta = (target_wd - ref_d.weekday()) % 7
    if delta == 0:
        delta = 7
    return ref_d + timedelta(days=delta)


def _shift_month(reference: datetime, months: int) -> datetime:
    total = (reference.year * 12 + (reference.month - 1)) + months
    yr, mo0 = divmod(total, 12)
    mo = mo0 + 1
    day = min(reference.day, 28)
    return datetime(yr, mo, day)


def _parse_date(value: str, reference: datetime) -> int:
    """Best-effort ISO / explicit / relative date parsing to epoch ms."""
    if not value:
        return 0
    v = value.strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return to_ms(datetime.strptime(v[:10], fmt))
        except ValueError:
            continue
    lv = v.lower()
    ref_day_dt = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    ref_day = to_ms(ref_day_dt)
    try:
        if "day before yesterday" in lv:
            return ref_day - 2 * 86_400_000
        if re.search(r"\byesterday\b", lv):
            return ref_day - 86_400_000
        if re.search(r"\btomorrow\b", lv):
            return ref_day + 86_400_000
        if lv in ("today", "now"):
            return ref_day

        # Numeric or word-number "N days/weeks/months/years ago"
        m = re.search(
            r"\b(\d{1,2}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
            r"a\s+couple(?:\s+of)?|a\s+few)\s+"
            r"(days?|weeks?|months?|years?)\s+ago\b",
            lv,
        )
        if m:
            raw_n = m.group(1)
            n = (
                2
                if "couple" in raw_n
                else (3 if "few" in raw_n else _word_or_int(raw_n))
            )
            unit = m.group(2)
            if n > 0:
                if unit.startswith("day"):
                    return ref_day - n * 86_400_000
                if unit.startswith("week"):
                    return ref_day - n * 7 * 86_400_000
                if unit.startswith("month"):
                    return to_ms(_shift_month(ref_day_dt, -n))
                if unit.startswith("year"):
                    return _safe_dt(
                        ref_day_dt.year - n,
                        ref_day_dt.month,
                        min(ref_day_dt.day, 28),
                    )

        # "last / this past <weekday>" and "next <weekday>"
        m_wd = re.search(
            r"\b(last|this\s+past|past|next)\s+"
            r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
            lv,
        )
        if m_wd:
            wd = _WEEKDAYS[m_wd.group(2)]
            dt = (
                _next_weekday(ref_day_dt, wd)
                if m_wd.group(1) == "next"
                else _last_weekday(ref_day_dt, wd)
            )
            return to_ms(dt)

        if re.search(r"\blast\s+weekend\b", lv):
            return to_ms(_last_weekday(ref_day_dt, 5))
        if re.search(r"\blast\s+week\b", lv):
            return ref_day - 7 * 86_400_000
        if re.search(r"\bnext\s+week\b", lv):
            return ref_day + 7 * 86_400_000
        if re.search(r"\blast\s+month\b", lv):
            return to_ms(_shift_month(ref_day_dt, -1))
        if re.search(r"\bnext\s+month\b", lv):
            return to_ms(_shift_month(ref_day_dt, 1))
        if re.search(r"\blast\s+year\b", lv):
            return _safe_dt(ref_day_dt.year - 1, 6, 15)
        if re.search(r"\bnext\s+year\b", lv):
            return _safe_dt(ref_day_dt.year + 1, 6, 15)

        # Explicit "March 15th", "May 7, 2023", "7 May 2023"
        # Skip publication/edition dates ("the March 15th issue of...") so
        # reading an older magazine issue today keeps today's event timestamp.
        m_md = re.search(
            r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
            r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
            r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+"
            r"(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?\b"
            r"(?!\s+(?:issue|edition|release|cover|magazine|volume|version|report)\b)",
            lv,
        )
        if m_md:
            mo = _MONTH_NUMS[m_md.group(1)]
            day = int(m_md.group(2))
            yr = int(m_md.group(3)) if m_md.group(3) else reference.year
            if not m_md.group(3) and (mo, day) > (reference.month, reference.day):
                yr -= 1
            ts = _safe_dt(yr, mo, day)
            if ts:
                return ts

        m_dm = re.search(
            r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
            r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
            r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
            r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
            r"(?:,?\s*(\d{4}))?\b",
            lv,
        )
        if m_dm:
            day = int(m_dm.group(1))
            mo = _MONTH_NUMS[m_dm.group(2)]
            yr = int(m_dm.group(3)) if m_dm.group(3) else reference.year
            if not m_dm.group(3) and (mo, day) > (reference.month, reference.day):
                yr -= 1
            ts = _safe_dt(yr, mo, day)
            if ts:
                return ts

        # Explicit "on 3/22" or "on 2/5"
        m_slash = re.search(r"\bon\s+(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", lv)
        if m_slash:
            mo = int(m_slash.group(1))
            day = int(m_slash.group(2))
            yr_s = m_slash.group(3)
            yr = (
                (2000 + int(yr_s) if len(yr_s) == 2 else int(yr_s))
                if yr_s
                else reference.year
            )
            if not yr_s and (mo, day) > (reference.month, reference.day):
                yr -= 1
            ts = _safe_dt(yr, mo, day)
            if ts:
                return ts
    except (ValueError, OverflowError):
        return 0
    return 0


def resolve_relative_dates(text: str, reference: datetime) -> list[str]:
    """Deterministically resolve relative temporal phrases in ``text`` against
    ``reference`` into human-readable concrete calendar hints.

    Returns concise annotations like ``"yesterday=2023-05-07"``,
    ``"last year=2022"``, ``"next month=June 2023"``,
    ``"last Saturday=2023-05-20"`` so both small edge models and frontier
    readers answer temporal questions accurately without mental calendar math.
    """
    if not text:
        return []
    lt = text.lower()
    ref_d = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    notes: list[str] = []
    seen: set[str] = set()

    def _add(label: str, val: str) -> None:
        key = label.lower()
        if key not in seen:
            seen.add(key)
            notes.append(f"{label}={val}")

    if "day before yesterday" in lt:
        _add("day before yesterday", (ref_d - timedelta(days=2)).strftime("%Y-%m-%d"))
    elif re.search(r"\byesterday\b", lt):
        _add("yesterday", (ref_d - timedelta(days=1)).strftime("%Y-%m-%d"))
    if re.search(r"\btomorrow\b", lt):
        _add("tomorrow", (ref_d + timedelta(days=1)).strftime("%Y-%m-%d"))
    if re.search(r"\blast\s+year\b", lt):
        _add("last year", str(ref_d.year - 1))
    if re.search(r"\bnext\s+year\b", lt):
        _add("next year", str(ref_d.year + 1))
    if re.search(r"\blast\s+month\b", lt):
        _add("last month", _shift_month(ref_d, -1).strftime("%B %Y"))
    if re.search(r"\bnext\s+month\b", lt):
        _add("next month", _shift_month(ref_d, 1).strftime("%B %Y"))
    if re.search(r"\blast\s+week\b", lt):
        lo = (ref_d - timedelta(days=7)).strftime("%Y-%m-%d")
        _add("last week", f"week of {lo} (week before {ref_d.strftime('%Y-%m-%d')})")
    if re.search(r"\bnext\s+week\b", lt):
        hi = (ref_d + timedelta(days=7)).strftime("%Y-%m-%d")
        _add("next week", f"week of {hi}")
    if re.search(r"\blast\s+weekend\b", lt):
        sat = _last_weekday(ref_d, 5)
        sun = sat + timedelta(days=1)
        _add(
            "last weekend",
            f"{sat.strftime('%Y-%m-%d')} to {sun.strftime('%Y-%m-%d')}",
        )
    if re.search(r"\bthis\s+weekend\b", lt):
        sat = _next_weekday(ref_d, 5)
        sun = sat + timedelta(days=1)
        _add(
            "this weekend",
            f"{sat.strftime('%Y-%m-%d')} to {sun.strftime('%Y-%m-%d')}",
        )

    for m in re.finditer(
        r"\b(last|this\s+past|past|next)\s+"
        r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        lt,
    ):
        qual, wd_name = m.group(1), m.group(2)
        wd = _WEEKDAYS[wd_name]
        dt = _next_weekday(ref_d, wd) if qual == "next" else _last_weekday(ref_d, wd)
        _add(f"{qual} {wd_name.title()}", dt.strftime("%Y-%m-%d"))

    for m in re.finditer(
        r"\b(\d{1,2}|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(days?|weeks?|months?|years?)\s+ago\b",
        lt,
    ):
        n = _word_or_int(m.group(1))
        unit = m.group(2)
        if n <= 0:
            continue
        phrase = f"{m.group(1)} {unit} ago"
        if unit.startswith("day"):
            _add(phrase, (ref_d - timedelta(days=n)).strftime("%Y-%m-%d"))
        elif unit.startswith("week"):
            _add(phrase, (ref_d - timedelta(days=n * 7)).strftime("%Y-%m-%d"))
        elif unit.startswith("month"):
            _add(phrase, _shift_month(ref_d, -n).strftime("%B %Y"))
        elif unit.startswith("year"):
            _add(phrase, str(ref_d.year - n))

    return notes[:4]


def _compact_assistant_for_extraction(content: str) -> str:
    """Trim generic multi-paragraph assistant essays while keeping high-signal lines.

    User turns and named-speaker dialogue turns are NEVER compacted here, and
    the C++ EpisodeSpan index always captures 100% of the uncut transcript.
    """
    if len(content) <= _ASSISTANT_COMPACT_THRESHOLD:
        return content
    if _NAMED_SPEAKER_RE.match(content):
        return content
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if len(lines) <= 3:
        return content[:900] + " ... " + content[-250:]
    kept: list[str] = [lines[0][:450]]
    budget = 700
    for ln in lines[1:-1]:
        if budget <= 0:
            break
        if _SIGNAL_LINE_RE.search(ln):
            piece = ln[:220]
            kept.append(piece)
            budget -= len(piece)
    tail = lines[-1][:220]
    if tail not in kept:
        kept.append(tail)
    return "\n".join(kept)


def parse_cells(
    payload: str,
    default_ts: int,
    reference: datetime,
    *,
    session_id: str = "",
) -> list[CellInput]:
    """Tolerantly parse the model's JSON into CellInput records."""
    text = payload.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find('"cells"')
        if start == -1:
            return []
        brace = text.find("[", start)
        end = text.rfind("]")
        if brace == -1 or end == -1 or end <= brace:
            return []
        try:
            data = json.loads(text[brace:end + 1])
            data = {"cells": data}
        except json.JSONDecodeError:
            return []
    cells = data.get("cells", []) if isinstance(data, dict) else data
    if not isinstance(cells, list):
        return []
    out: list[CellInput] = []
    for item in cells:
        if not isinstance(item, dict) or not item.get("text"):
            continue
        entities = item.get("entities") or []
        tags = item.get("tags") or []
        if not isinstance(entities, list):
            entities = []
        if not isinstance(tags, list):
            tags = []
        entities = [str(e) for e in entities if str(e)]
        tags = [str(t).lower().replace(" ", "_") for t in tags if str(t)]
        kind = _KINDS.get(str(item.get("kind", "")).lower(), WORLD)
        confidence = _clamp_float(item.get("confidence", 1.0), 1.0)
        salience = _clamp_float(item.get("salience", 0.5), 0.5)
        span_str = str(item.get("evidence_span", "") or "")
        text_str = str(item["text"]).strip()
        event_ts = _parse_date(str(item.get("event_date", "")), reference)
        if not event_ts and span_str:
            event_ts = _parse_date(span_str, reference)
        if not event_ts:
            event_ts = _parse_date(text_str, reference)
        out.append(
            CellInput(
                text=text_str,
                subject=str(item.get("subject", "") or "").strip(),
                predicate=str(item.get("predicate", "") or "").strip(),
                object=str(item.get("object", "") or "").strip(),
                kind=kind,
                observed_at=default_ts,
                valid_from=event_ts or default_ts,
                confidence=confidence,
                salience=salience,
                source_ref=span_str or session_id,
                tags=tags,
                entities=entities,
            )
        )
    return out


def _clamp_float(value, default: float) -> float:
    try:
        f = float(value)
        return max(0.0, min(1.0, f))
    except (TypeError, ValueError):
        return default


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split().__repr__()


class LLMExtractor:
    """Single-pass-per-window structured LLM extraction (model-agnostic).

    One completion per window, temperature 0, strict JSON guidance. The
    returned cells are reconciled and stored by the memory engine.

    A session longer than ``window_chars`` is split on turn boundaries into
    several windows, each extracted independently and merged. The split is
    deterministic and lossless (every turn appears in exactly one window),
    which is what fixes recall on long sessions.
    """

    def __init__(
        self, client: ReaderClient, *, window_chars: int = _WINDOW_CHARS
    ) -> None:
        self._client = client
        self._window_chars = max(1000, window_chars)

    def extract(self, session: Session) -> list[CellInput]:
        default_ts = to_ms(session.timestamp)
        cells: list[CellInput] = []
        for transcript in self._windows(session):
            prompt = _PROMPT.format(
                transcript=transcript,
                today=session.timestamp.date().isoformat(),
            )
            payload = self._client.complete(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=_EXTRACTION_MAX_TOKENS,
                json_mode=True,
            )
            cells.extend(
                parse_cells(
                    payload,
                    default_ts,
                    session.timestamp,
                    session_id=session.session_id,
                )
            )
        return _dedupe_cells(cells)

    def _windows(self, session: Session) -> list[str]:
        """Split the session transcript on turn boundaries.

        Each turn is never split across windows, so no fact is lost at a
        boundary. Huge generic assistant monologues are compacted so user
        facts are never drowned out (full uncut turns remain in C++
        EpisodeSpans).
        """
        rendered = [
            (
                f"{turn.role}: {_compact_assistant_for_extraction(turn.content)}"
                if turn.role == "assistant"
                else f"{turn.role}: {turn.content}"
            )
            for turn in session.turns
        ]
        windows: list[str] = []
        current: list[str] = []
        size = 0
        for line in rendered:
            # A single huge turn (a pasted document, a log) still has to be
            # extracted, so it becomes its own window rather than blowing
            # the budget and never being seen.
            if current and size + len(line) > self._window_chars:
                windows.append("\n".join(current))
                current, size = [], 0
            current.append(line)
            size += len(line) + 1
        if current:
            windows.append("\n".join(current))
        return windows or [""]


def _dedupe_cells(cells: list[CellInput]) -> list[CellInput]:
    """Drop repeated cells produced by overlapping windows.

    Order is preserved: the first mention wins, so a fact stated early in
    the session keeps its original (earlier) timestamp.
    """
    seen: set[str] = set()
    out: list[CellInput] = []
    for cell in cells:
        key = _normalize(cell.text)
        if key in seen:
            continue
        seen.add(key)
        out.append(cell)
    return out


class NullExtractor:
    """Deterministic no-LLM extractor for tests, latency baselines, and the
    offline demo.

    Stores each turn verbatim as an experience cell with the session timestamp.
    This is the "raw capture, no distillation" floor: it exercises the full C++
    reconcile/retrieval path deterministically.
    """

    def extract(self, session: Session) -> list[CellInput]:
        ts = to_ms(session.timestamp)
        cells: list[CellInput] = []
        for turn in session.turns:
            content = turn.content.strip()
            if not content:
                continue
            cells.append(
                CellInput(
                    text=content,
                    kind=EXPERIENCE,
                    observed_at=ts,
                    valid_from=ts,
                    salience=0.5,
                    source_ref=session.session_id or "",
                )
            )
        return cells


EXPERIENCE = 3  # local alias to keep the NullExtractor dependency-light


def __getattr__(name: str):
    if name == "EdgeExtractor":
        from .edge_extractor import EdgeExtractor

        return EdgeExtractor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")