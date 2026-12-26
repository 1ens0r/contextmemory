"""Official-protocol benchmark runs on the local 1B rig (qwen2.5:1.5b).

Suites (all head-to-head on one rig, identical reader model):

* ``beam`` — official BEAM-100K conversations (Mohammadta/BEAM, ICLR 2026),
  all 10 ability categories, official unified nugget-judge prompt replicated
  verbatim (judge model: qwen2.5:1.5b, disclosed substitution for GPT).
* ``longmemeval`` — official oracle instances, official answer-check judge
  prompts (see ``contextmemory.eval.scoring``), deterministic + judged scores.
* ``locomo`` — official locomo10.json conversations, full QA sets.

Systems: ``contextmemory`` (C++ ETMC + LLM extraction) vs ``full-history``
vs ``recency`` baselines. At BEAM scale (130K tokens/convo) full-history
cannot fit a 1B local reader, so BEAM uses a ``recency-8k`` baseline instead
(disclosed below and in the report).

Checkpoints are appended as JSONL per answer, so aborted runs keep evidence.

Usage:
    uv run python benchmarks/run_official.py beam --convos 0 1
    uv run python benchmarks/run_official.py longmemeval --n 30
    uv run python benchmarks/run_official.py locomo --convos 0 1 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contextmemory.engine.embedder import auto_embedder
from contextmemory.engine.extractor import LLMExtractor
from contextmemory.engine.ollama import OllamaChatClient
from contextmemory.eval.data import load_longmemeval
from contextmemory.eval.dimensions import is_abstention
from contextmemory.eval.protocol import Session, Turn
from contextmemory.eval.scoring import (
    deterministic_match,
    judge_results,
    score_deterministic,
)
from contextmemory.eval.systems import (
    CoreMemorySystem,
    EdgeMemorySystem,
    FrontierMemorySystem,
    FullHistorySystem,
    HybridRagSystem,
    RecencyCharsSystem,
    RecencyWindowSystem,
)

MODEL = "qwen2.5:1.5b"
BASE_URL = "http://localhost:11434"
RESULTS = Path("benchmarks/results")

def make_third_party(name: str, reader, container_tag: str):
    """Build a third-party contender or exit (fail closed, never scored).

    Third parties run through the SAME replay runner, SAME reader model,
    and SAME judge as every local system. Only retrieval/storage is theirs.
    Import is lazy so the stdlib path never hard-depends on vendor SDKs.
    """
    if name == "supermemory":
        from benchmarks.adapters import SkipError, SupermemorySystem

        try:
            return SupermemorySystem(reader, container_tag=container_tag)
        except SkipError as exc:
            raise SystemExit(
                f"supermemory skipped (fail closed, not scored): {exc}"
            ) from exc
    raise SystemExit(f"unknown third-party system {name!r} "
                     f"(known: supermemory)")


# Explicit lineup resolution. Unknown names exit LOUDLY: the old code
# silently mapped any typo to a recency baseline, which could print a
# misleading system label next to recency numbers. No silent fallbacks.
BASELINES = {"full-history", "hybrid-rag", "recency", "recency-2", "recency-8k"}


class _CachingEmbedder:
    """Thread-safe SQLite + memory embedding cache across benchmark contenders."""

    def __init__(self, inner, cache_path: str = "/tmp/cm_bench_embeds.sqlite") -> None:
        self._inner = inner
        self._model = getattr(inner, "model", "default")
        self._cache: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeds (k TEXT PRIMARY KEY, v BLOB)"
        )
        self._db.commit()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._model}\x00{text}".encode()).hexdigest()

    @property
    def dim(self) -> int:
        return self._inner.dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        unique = list(dict.fromkeys(texts))
        missing: list[str] = []
        with self._lock:
            for t in unique:
                if t in self._cache:
                    continue
                k = self._key(t)
                row = self._db.execute(
                    "SELECT v FROM embeds WHERE k = ?", (k,)
                ).fetchone()
                if row is not None:
                    blob = row[0]
                    n = len(blob) // 4
                    self._cache[t] = list(struct.unpack(f"<{n}f", blob))
                else:
                    missing.append(t)
        if missing:
            for i in range(0, len(missing), 64):
                batch = missing[i : i + 64]
                vecs = self._inner.embed(batch)
                rows = [
                    (self._key(t), struct.pack(f"<{len(v)}f", *v))
                    for t, v in zip(batch, vecs, strict=True)
                ]
                with self._lock:
                    for t, v in zip(batch, vecs, strict=True):
                        self._cache[t] = v
                    self._db.executemany(
                        "INSERT OR IGNORE INTO embeds (k, v) VALUES (?, ?)", rows
                    )
                    self._db.commit()
        with self._lock:
            return [self._cache[t] for t in texts]


def make_embedder(base_url: str, model: str = ""):
    if (model or "").strip().lower() == "none":
        return None
    emb = auto_embedder(base_url, model=model)
    return _CachingEmbedder(emb) if emb is not None else None


def resolve_baseline(
    name: str,
    reader,
    *,
    chars: bool,
    embed_model: str = "",
    base_url: str = BASE_URL,
    embedder=None,
):
    if name == "full-history":
        return FullHistorySystem(reader)
    if name == "hybrid-rag":
        return HybridRagSystem(
            reader,
            embedder=embedder
            if embedder is not None
            else auto_embedder(base_url, model=embed_model),
        )
    if name in ("recency", "recency-8k"):
        return RecencyCharsSystem(reader, max_chars=8000)
    if name == "recency-2":
        return RecencyWindowSystem(reader, window=2)
    raise SystemExit(
        f"unknown system {name!r} "
        f"(known: contextmemory, contextmemory-edge, contextmemory-frontier, "
        f"supermemory, {sorted(BASELINES)})")


def parse_locomo_datetime(raw: str | None, index: int) -> datetime:
    """Parse LoCoMo date strings like ``1:56 pm on 8 May, 2023``."""
    fallback = datetime(2023, 5, 1) + timedelta(days=index * 7)
    if not raw:
        return fallback
    s = re.sub(r"\s+", " ", raw.strip().replace(",", ""))
    m = re.match(
        r"^(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$",
        s,
        re.IGNORECASE,
    )
    if m:
        hh, mm, ampm, day_s, mon_s, yr_s = m.groups()
        hour = int(hh) % 12
        if ampm.lower() == "pm":
            hour += 12
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                d = datetime.strptime(f"{int(day_s):02d} {mon_s} {yr_s}", fmt)
                return d.replace(hour=hour, minute=int(mm))
            except ValueError:
                continue
    for fmt in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return fallback

# --- official BEAM unified judge prompt (replicated from the BEAM repo's
# src/prompts.py; only the model is substituted: qwen2.5:1.5b for GPT). ---
BEAM_JUDGE_PROMPT = """You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.

## EVALUATION INPUTS
- RUBRIC CRITERION (what to check): <rubric_item>
- QUESTION: <question>
- RESPONSE TO EVALUATE: <llm_response>

## EVALUATION RUBRIC:
The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate.

**IMPORTANT**: Pay careful attention to whether the rubric specifies:
- **Positive requirements** (things the response SHOULD include/do)
- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by "no", "not", "avoid", "absent")

## RESPONSIVENESS REQUIREMENT
A compliant response must be **on-topic** and attempt to answer it.
- If the response does not address the QUESTION, score **0.0** and stop.
- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.

## SEMANTIC TOLERANCE RULES:
Judge by meaning, not exact wording.
- Accept **paraphrases** and **synonyms** that preserve intent.
- **Case/punctuation/whitespace** differences must be ignored.
- **Numbers/currencies/dates** may appear in equivalent forms. Treat them as equal when numerically equivalent.

## STYLE NEUTRALITY (prevents style contamination):
Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure.
- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.
- Only evaluate format when the rubric **explicitly** mandates it.

## SCORING SCALE:
- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.
- **0.5 (Partial Compliance)**: Partially complies (minor inaccuracies/incomplete execution).
- **0.0 (No Compliance)**: Fails to comply (required element missing/incorrect, prohibited element present, or non-responsive).

Respond with ONLY a JSON object in exactly this shape:
{
   "score": [your score: 1.0, 0.5, or 0.0],
   "reason": "[detailed explanation]"
}

NOTE: ONLY output the json object, without any explanation before or after that"""


def beam_judge_score(
    reader: OllamaChatClient,
    question: str,
    rubric_item: str,
    response: str,
) -> float:
    """Score one rubric item 0/0.5/1 with the official BEAM judge prompt."""
    prompt = (
        BEAM_JUDGE_PROMPT.replace("<rubric_item>", rubric_item)
        .replace("<question>", question)
        .replace("<llm_response>", response[:2000])
    )
    raw = ""
    try:
        raw = reader.complete(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=256,
            json_mode=True,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        m_obj = re.search(r"\{[\s\S]*\}", cleaned)
        data = json.loads(m_obj.group(0) if m_obj else cleaned)
        score = float(data.get("score", 0.0))
    except Exception:
        score = 0.0
        try:
            m = re.search(r'"score"\s*:\s*([01](?:\.[05])?)', raw) or re.search(
                r"\b(1\.0|0\.5|0\.0|1|0)\b", raw
            )
            score = float(m.group(1)) if m else 0.0
        except Exception:
            score = 0.0
    return min(1.0, max(0.0, score))


def _parse_anchor(value: str, fallback: datetime) -> datetime:
    try:
        return datetime.strptime(value.strip(), "%B-%d-%Y")
    except (ValueError, AttributeError):
        return fallback


def load_beam_convo(bucket_file: str, idx: int):
    """Load one BEAM conversation: (sessions, probes).

    Sessions chunk the time-ordered chat into ~10-turn blocks so LLM
    extraction runs bounded per call; probes cover all 10 abilities.
    """
    import pandas as pd

    df = pd.read_parquet(bucket_file)
    row = df.iloc[idx]
    batches = list(row["chat"])
    turns = [t for b in batches for t in (list(b) if not isinstance(b, dict) else [b])]
    base = datetime(2024, 3, 1)
    sessions: list[Session] = []
    for s, i in enumerate(range(0, len(turns), 10)):
        block = turns[i : i + 10]
        anchor = base
        for t in block:
            if isinstance(t, dict) and t.get("time_anchor"):
                anchor = _parse_anchor(t["time_anchor"], anchor)
                break
        sessions.append(
            Session(
                session_id=f"beam-{row['conversation_id']}-s{s}",
                timestamp=anchor + timedelta(hours=s),
                turns=[
                    Turn(
                        role="user" if t.get("role") == "user" else "assistant",
                        content=str(t.get("content", ""))[:2000],
                    )
                    for t in block
                    if isinstance(t, dict) and t.get("content")
                ],
            )
        )
    pq = row["probing_questions"]
    if isinstance(pq, str):
        import ast as _ast

        pq = _ast.literal_eval(pq)
    probes: list[dict] = []
    for ability, items in pq.items():
        for it in items:
            gold = (
                it.get("answer") or it.get("ideal_answer")
                or it.get("ideal_response") or it.get("ideal_summary")
                or it.get("expected_compliance") or ""
            )
            probes.append({
                "ability": ability,
                "question": it.get("question", ""),
                "gold": str(gold),
                "rubric": list(it.get("rubric", []) or []),
            })
    qdate = base + timedelta(days=120)
    return sessions, probes, qdate, str(row["conversation_id"])


class OpencodeChatClient:
    """Frontier LLM client backed by ``opencode run`` (reader or judge)."""

    _DEFAULT_PREFIX = (
        "You are an automated benchmark assistant. Do NOT invoke any tools, "
        "shell commands, or file reads. Respond strictly based on the text "
        "below.\n\n"
    )
    _JUDGE_PREFIX = (
        "You are an automated benchmark judge. Do NOT invoke any tools, "
        "shell commands, or file reads. Evaluate ONLY the text below and "
        "answer strictly as instructed.\n\n"
    )

    def __init__(
        self, model: str, *, timeout: float = 180.0, judge_mode: bool = False
    ) -> None:
        self._model = model
        self._timeout = timeout
        self._prefix = self._JUDGE_PREFIX if judge_mode else self._DEFAULT_PREFIX

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = m.get("content", "")
                break
        if not user_text and messages:
            user_text = messages[-1].get("content", "")
        prompt = self._prefix + user_text
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                proc = subprocess.run(
                    [
                        "opencode", "run",
                        "--model", self._model,
                        "--agent", "plan",
                        "--archived",
                        "--format", "json",
                        prompt,
                    ],
                    cwd="/tmp",
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                    check=True,
                )
                chunks: list[str] = []
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("type") == "text":
                        part = ev.get("part") or {}
                        text = part.get("text")
                        if isinstance(text, str):
                            chunks.append(text)
                out = "".join(chunks).strip()
                if out:
                    return out
                last_err = RuntimeError(
                    f"opencode returned empty text (attempt {attempt + 1})"
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(
            f"opencode client failed for model={self._model!r}: {last_err}"
        ) from last_err

    def close(self) -> None:
        pass


OpencodeJudgeClient = OpencodeChatClient


class AgyChatClient:
    """Frontier LLM client backed by Google Antigravity CLI (``agy -p``)."""

    _DEFAULT_PREFIX = (
        "You are an automated benchmark assistant. Do NOT invoke any tools, "
        "shell commands, or file reads. Respond strictly based on the text "
        "below.\n\n"
    )
    _JUDGE_PREFIX = (
        "You are an automated benchmark judge. Do NOT invoke any tools, "
        "shell commands, or file reads. Evaluate ONLY the text below and "
        "answer strictly as instructed.\n\n"
    )

    def __init__(
        self, model: str, *, timeout: float = 180.0, judge_mode: bool = False
    ) -> None:
        self._model = model
        self._timeout = timeout
        self._prefix = self._JUDGE_PREFIX if judge_mode else self._DEFAULT_PREFIX

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = m.get("content", "")
                break
        if not user_text and messages:
            user_text = messages[-1].get("content", "")
        prompt = self._prefix + user_text
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                cmd = [
                    "agy",
                    "--disable-slash-commands",
                    "--output-format",
                    "json",
                ]
                if self._model:
                    cmd.extend(["--model", self._model])
                cmd.append(f"-p={prompt}")
                proc = subprocess.run(
                    cmd,
                    cwd="/tmp",
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                    check=True,
                )
                # agy may emit a warning line before the JSON object.
                payload = None
                for line in reversed(proc.stdout.splitlines()):
                    s = line.strip()
                    if s.startswith("{") and s.endswith("}"):
                        try:
                            payload = json.loads(s)
                            break
                        except ValueError:
                            continue
                if payload is None:
                    last_err = RuntimeError(
                        f"agy returned non-JSON stdout: {proc.stdout[:200]!r}"
                    )
                elif payload.get("status") != "SUCCESS":
                    last_err = RuntimeError(
                        f"agy status={payload.get('status')!r}: "
                        f"{payload.get('error') or ''}"
                    )
                else:
                    out = str(payload.get("response") or "").strip()
                    if out:
                        return out
                    last_err = RuntimeError(
                        f"agy returned empty response (attempt {attempt + 1})"
                    )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
            time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(
            f"agy client failed for model={self._model!r}: {last_err}"
        ) from last_err

    def close(self) -> None:
        pass


def _is_hosted_cli_model(model: str) -> bool:
    return model.startswith(("opencode:", "agy:"))


def make_reader(
    num_ctx: int = 2048,
    model: str | None = None,
    *,
    base_url: str | None = None,
    think: bool = False,
):
    m = model or MODEL
    if m.startswith("opencode:"):
        return OpencodeChatClient(m.removeprefix("opencode:"), judge_mode=False)
    if m.startswith("agy:"):
        return AgyChatClient(m.removeprefix("agy:"), judge_mode=False)
    ml = m.lower()
    max_toks = (
        1024
        if any(tag in ml for tag in ("gemma4", "qwen3.5", "qwen3"))
        else 256
    )
    r = OllamaChatClient(
        base_url or BASE_URL,
        m,
        timeout=300.0,
        max_tokens=max_toks,
        num_ctx=num_ctx,
        think=think,
    )
    r.warm()
    return r


def make_judge(
    jmodel: str | None,
    jbase: str,
    rmodel: str,
    rbase: str,
    reader,
):
    """Build a judge client (Ollama, ``opencode:<model>``, or ``agy:<model>``)."""
    if not jmodel:
        return reader
    if jmodel.startswith("opencode:"):
        return OpencodeChatClient(jmodel.removeprefix("opencode:"), judge_mode=True)
    if jmodel.startswith("agy:"):
        return AgyChatClient(jmodel.removeprefix("agy:"), judge_mode=True)
    if jmodel != rmodel or jbase != rbase:
        return make_reader(num_ctx=4096, model=jmodel, base_url=jbase, think=False)
    return reader


def make_extractor(extract_model: str) -> OllamaChatClient:
    """Write-path client (extraction) — may differ from the reader model.

    Rig fairness rule: the SAME model drives the write path of EVERY
    contender (contextmemory's LLMExtractor and third parties' extraction
    pipeline). On CPU-only rigs the reader stays small/fast while the
    write path gets the strongest local model both sides can share.
    """
    m = extract_model or MODEL
    r = OllamaChatClient(BASE_URL, m, timeout=900.0, max_tokens=1536,
                         num_ctx=8192)
    if m != MODEL:
        r.warm()
    return r


def _preflight(reader, model: str = MODEL, base_url: str = BASE_URL) -> None:
    """Ping the reader before a costly official run (fail fast, no traceback)."""
    try:
        reader.complete([{"role": "user", "content": "ping"}],
                        temperature=0.0, max_tokens=8)
    except Exception as exc:
        raise SystemExit(
            f"reader unreachable: model={model!r} base={base_url}\n"
            f"  cause: {exc}\n"
            f"  fix local:  ollama serve  # new terminal\n"
            f"              ollama pull {model}\n"
            f"  fix hosted: edit BASE_URL/MODEL in benchmarks/run_official.py "
            f"or set OPENAI_API_KEY"
        ) from exc


def ckpt(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")


def cmd_beam(args: argparse.Namespace) -> int:
    bucket = f"benchmarks/data/beam/data/{args.bucket}-00000-of-00001.parquet"
    rmodel = getattr(args, "reader_model", None) or MODEL
    rbase = getattr(args, "reader_base_url", None) or BASE_URL
    jmodel = getattr(args, "judge_model", None)
    jbase = getattr(args, "judge_base_url", None) or BASE_URL
    ebase = getattr(args, "embed_base_url", None) or (
        BASE_URL if _is_hosted_cli_model(rmodel) else rbase
    )
    emodel = getattr(args, "embed_model", None) or ""
    embedder = make_embedder(ebase, model=emodel)
    reader = make_reader(num_ctx=8192, model=rmodel, base_url=rbase)
    _preflight(reader, model=rmodel, base_url=rbase)
    judge_client = make_judge(jmodel, jbase, rmodel, rbase, reader)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS / f"beam{args.bucket}_{ts}.jsonl"
    systems = args.systems
    summary: dict = {}

    for ci in args.convos:
        try:
            sessions, probes, qdate, cid = load_beam_convo(bucket, ci)
        except (IndexError, KeyError, ValueError) as exc:
            print(f"convo index {ci} unavailable in {args.bucket}: {exc} "
                  f"— skipped", flush=True)
            continue
        max_probes = getattr(args, "max_probes", 0) or 0
        if max_probes > 0 and len(probes) > max_probes:
            by_ab: dict[str, list[dict]] = {}
            for pr in probes:
                by_ab.setdefault(pr["ability"], []).append(pr)
            per = max(1, max_probes // max(1, len(by_ab)))
            sel: list[dict] = []
            for ab in sorted(by_ab):
                sel.extend(by_ab[ab][:per])
            probes = sel[:max_probes]
        print(f"convo {cid}: {len(sessions)} sessions, {len(probes)} probes",
              flush=True)
        for name in systems:
            if name == "contextmemory":
                sys_obj = CoreMemorySystem(
                    reader, extractor=LLMExtractor(
                        make_extractor(getattr(args, "extract_model", None))),
                    embedder=embedder,
                    container_tag=f"beam-{cid}",
                )
            elif name == "contextmemory-edge":
                sys_obj = EdgeMemorySystem(
                    reader,
                    embedder=embedder,
                    container_tag=f"edge-beam-{cid}",
                )
            elif name == "contextmemory-frontier":
                sys_obj = FrontierMemorySystem(
                    reader,
                    embedder=embedder,
                    container_tag=f"frontier-beam-{cid}",
                )
            elif name == "supermemory":
                sys_obj = make_third_party(name, reader, f"sm-beam-{cid}")
            else:
                sys_obj = resolve_baseline(
                    name, reader, chars=True, embedder=embedder
                )
            t0 = time.perf_counter()
            for s in sessions:
                sys_obj.ingest(s)
            ingest_s = time.perf_counter() - t0
            scores: list[float] = []
            by_ab_scores: dict[str, list[float]] = {}
            workers = max(1, int(getattr(args, "workers", 1) or 1))

            def _eval_beam_probe(
                p: dict,
                _sys=sys_obj,
                _qdate=qdate,
                _cid=cid,
                _name=name,
                _ingest_s=ingest_s,
            ) -> dict:
                t1 = time.perf_counter()
                try:
                    hyp = _sys.answer(p["question"], _qdate)
                except Exception as exc:  # noqa: BLE001
                    hyp = f"[error: {exc}]"
                ans_s = time.perf_counter() - t1
                item_scores = []
                for rub in p["rubric"]:
                    try:
                        item_scores.append(
                            beam_judge_score(judge_client, p["question"], rub, hyp)
                        )
                    except Exception:
                        item_scores.append(0.0)
                if not item_scores:
                    item_scores = [0.0]
                mean_s = sum(item_scores) / max(1, len(item_scores))
                det = deterministic_match(hyp, p["gold"][:500])
                return {
                    "convo": _cid, "system": _name, "ability": p["ability"],
                    "q": p["question"], "gold": p["gold"][:500],
                    "hyp": hyp[:800], "judge": round(mean_s, 3), "det": det,
                    "ingest_s": round(_ingest_s, 1), "answer_s": round(ans_s, 2),
                }

            if workers > 1 and name != "supermemory":
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    rows = list(pool.map(_eval_beam_probe, probes))
            else:
                rows = [_eval_beam_probe(p) for p in probes]
            for row in rows:
                scores.append(row["judge"])
                by_ab_scores.setdefault(row["ability"], []).append(row["judge"])
                ckpt(out, row)
            avg = sum(scores) / max(1, len(scores))
            ab_avg = {
                k: round(sum(v) / max(1, len(v)), 3)
                for k, v in sorted(by_ab_scores.items())
            }
            summary[f"{cid}/{name}"] = {
                "overall": round(avg, 4),
                "ingest_s": round(ingest_s, 1),
                "per_ability": ab_avg,
            }
            print(f"  {name}: judge {avg:.3f} (ingest {ingest_s:.1f}s) {ab_avg}",
                  flush=True)
    print(json.dumps(summary, indent=1))
    print(f"checkpoint: {out}")
    if judge_client is not reader:
        judge_client.close()
    reader.close()
    return 0


def cmd_longmemeval(args: argparse.Namespace) -> int:
    ds_name = getattr(args, "dataset", "oracle") or "oracle"
    ds_path = (
        "benchmarks/data/longmemeval_s_cleaned.json"
        if ds_name == "s"
        else "benchmarks/data/longmemeval_oracle.json"
    )
    instances = load_longmemeval(ds_path)
    # Stratified spread across question types (deterministic, no RNG).
    by_type: dict[str, list] = {}
    for i in instances:
        by_type.setdefault(i.question_type, []).append(i)
    subset = []
    per = max(1, args.n // max(1, len(by_type)))
    for qtype in sorted(by_type):
        pool = by_type[qtype]
        step = max(1, len(pool) // per)
        subset.extend(pool[j * step] for j in range(min(per, len(pool))))
    subset = subset[: args.n]
    print(f"{len(subset)} instances ({ds_name}: {ds_path})", flush=True)

    rmodel = getattr(args, "reader_model", None) or MODEL
    rbase = getattr(args, "reader_base_url", None) or BASE_URL
    jbase = getattr(args, "judge_base_url", None) or BASE_URL
    ebase = getattr(args, "embed_base_url", None) or (
        BASE_URL if _is_hosted_cli_model(rmodel) else rbase
    )
    use_think = bool(getattr(args, "think", False))
    reader = make_reader(num_ctx=8192, model=rmodel, base_url=rbase, think=use_think)
    _preflight(reader, model=rmodel, base_url=rbase)
    jmodel = getattr(args, "judge_model", None)
    judge_client = (
        make_judge(jmodel, jbase, rmodel, rbase, reader)
        if args.judge
        else reader
    )
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"longmemeval_{ds_name}_{ts}" if ds_name != "oracle" else f"longmemeval_{ts}"
    out = RESULTS / f"{tag}.json"
    emodel = getattr(args, "embed_model", None) or ""
    embedder = make_embedder(ebase, model=emodel)
    sm_instances: list = []

    def factory(name: str):
        if name == "contextmemory":
            return CoreMemorySystem(
                reader, extractor=LLMExtractor(
                    make_extractor(getattr(args, "extract_model", None) or rmodel)),
                embedder=embedder,
                container_tag="eval-official")
        if name == "contextmemory-edge":
            return EdgeMemorySystem(
                reader,
                embedder=embedder,
                container_tag="eval-edge")
        if name == "contextmemory-frontier":
            return FrontierMemorySystem(
                reader,
                embedder=embedder,
                container_tag="eval-frontier")
        if name == "supermemory":
            sys_obj = make_third_party(
                name, reader, f"sm-eval-{ts}-{uuid.uuid4().hex[:8]}"
            )
            sm_instances.append(sys_obj)
            return sys_obj
        return resolve_baseline(
            name, reader, chars=False, embed_model=emodel, base_url=ebase,
            embedder=embedder,
        )

    report: dict = {}
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    from contextmemory.eval.runner import replay_instance

    for name in args.systems:
        sm_instances.clear()
        sys_ckpt = RESULTS / f"{tag}_{name}.jsonl"
        done_cnt = 0
        cnt_lock = threading.Lock()

        def _run_one(inst, n=name, _lock=cnt_lock):
            nonlocal done_cnt
            res = replay_instance(inst, factory(n))
            with _lock:
                done_cnt += 1
                if done_cnt % 5 == 0 or done_cnt == len(subset):
                    print(
                        f"    [{n}] {done_cnt}/{len(subset)} "
                        f"(last ing={res.timing.ingest_s:.1f}s ans={res.timing.answer_s:.1f}s)",
                        flush=True,
                    )
            return res

        if workers > 1 and name != "supermemory":
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_run_one, subset))
        else:
            results = [_run_one(inst) for inst in subset]
        # Checkpoint raw replay evidence BEFORE scoring so a later crash
        # (judge, scoring) never loses the LLM work.
        for r in results:
            ckpt(sys_ckpt, {"qid": r.question_id, "type": r.question_type,
                            "q": r.question, "gold": str(r.answer),
                            "hyp": r.hypothesis,
                            "ingest_s": round(r.timing.ingest_s, 2),
                            "answer_s": round(r.timing.answer_s, 2)})
        det = score_deterministic(results)
        entry: dict = {
            "dataset": ds_name,
            "n": len(results),
            "reader_model": rmodel,
            "judge_model": (jmodel or rmodel) if args.judge else None,
            "det_overall": round(det.overall, 4),
            "det_per_type": {k: round(v, 4) for k, v in det.per_type.items()},
            "answer_s": round(sum(r.timing.answer_s for r in results), 1),
            "ingest_s": round(sum(r.timing.ingest_s for r in results), 1),
        }
        if name == "supermemory":
            entry["ingest_failed"] = sum(
                getattr(s, "ingest_failed", 0) for s in sm_instances
            )
            entry["ingest_timeouts"] = sum(
                getattr(s, "ingest_timeouts", 0) for s in sm_instances
            )
        if args.judge:
            if workers > 1:
                from contextmemory.eval.runner import ReplayResult
                from contextmemory.eval.scoring import (
                    _aggregate,
                    _judge_yes,
                    build_anscheck_prompt,
                )

                def _judge_one(r: ReplayResult) -> ReplayResult:
                    jp = build_anscheck_prompt(
                        r.question_type,
                        r.question,
                        r.answer,
                        r.hypothesis,
                        r.is_abstention,
                    )
                    try:
                        resp = judge_client.complete(
                            [{"role": "user", "content": jp}], temperature=0.0
                        )
                        lbl: bool | None = _judge_yes(resp)
                    except Exception:
                        lbl = None
                    return ReplayResult(
                        question_id=r.question_id,
                        question_type=r.question_type,
                        question=r.question,
                        answer=r.answer,
                        hypothesis=r.hypothesis,
                        is_abstention=r.is_abstention,
                        timing=r.timing,
                        judged=lbl,
                    )

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    labeled = list(pool.map(_judge_one, results))
                judged = _aggregate(
                    [(r.question_type, r.judged) for r in labeled if r.judged is not None]
                )
            else:
                judged, labeled = judge_results(results, judge_client)
            entry["judged_n"] = sum(1 for r in labeled if r.judged is not None)
            entry["judge_overall"] = round(judged.overall, 4)
            entry["judge_per_type"] = {
                k: round(v, 4) for k, v in judged.per_type.items()}
            entry["hyps"] = [
                {"qid": r.question_id, "type": r.question_type,
                 "gold": r.answer, "hyp": r.hypothesis[:600],
                 "judged": r.judged} for r in labeled
            ]
        report[name] = entry
        print(f"  {name}: det {det.overall:.3f} " +
              (f"judge {entry.get('judge_overall')}" if args.judge else ""),
              flush=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {out}")
    if judge_client is not reader:
        judge_client.close()
    reader.close()
    return 0


def cmd_locomo(args: argparse.Namespace) -> int:
    locomo_path = Path("benchmarks/data/locomo10.json")
    if not locomo_path.exists():
        locomo_path = Path(
            "benchmarks/memorybench/data/benchmarks/locomo/locomo10.json"
        )
    with open(locomo_path, encoding="utf-8") as fh:
        data = json.load(fh)
    rmodel = getattr(args, "reader_model", None) or MODEL
    rbase = getattr(args, "reader_base_url", None) or BASE_URL
    jbase = getattr(args, "judge_base_url", None) or BASE_URL
    ebase = getattr(args, "embed_base_url", None) or (
        BASE_URL if _is_hosted_cli_model(rmodel) else rbase
    )
    use_think = bool(getattr(args, "think", False))
    # num_ctx 12K so the full-history baseline sees the whole ~9K-token convo.
    reader = make_reader(num_ctx=12288, model=rmodel, base_url=rbase, think=use_think)
    _preflight(reader, model=rmodel, base_url=rbase)
    jmodel = getattr(args, "judge_model", None)
    judge_client = (
        make_judge(jmodel, jbase, rmodel, rbase, reader)
        if jmodel
        else None
    )
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS / f"locomo_{ts}.jsonl"
    summary: dict = {}
    emodel = getattr(args, "embed_model", None) or ""
    embedder = make_embedder(ebase, model=emodel)

    for ci in args.convos:
        try:
            convo = data[ci]
        except IndexError:
            print(f"convo index {ci} unavailable in locomo10 "
                  f"({len(data)} convos) — skipped", flush=True)
            continue
        conv = convo["conversation"]
        import re as _re

        keys = sorted(
            (int(m.group(1)), k) for k in conv
            for m in [_re.fullmatch(r"session_(\d+)", k)]
            if m and isinstance(conv[k], list))
        def _fmt_locomo_turn(t: dict) -> str:
            txt = f"{t['speaker']}: {t['text']}"
            cap = (t.get("blip_caption") or "").strip()
            if cap:
                txt += f" [shared photo: {cap}]"
            return txt

        sessions = [
            Session(
                session_id=f"locomo{ci}-s{n}",
                timestamp=parse_locomo_datetime(conv.get(f"{k}_date_time"), n),
                turns=[Turn(
                    role="user" if t["speaker"] == conv.get("speaker_a")
                    else "assistant",
                    content=_fmt_locomo_turn(t)) for t in conv[k]])
            for n, k in keys
        ]
        qdate = (
            max(s.timestamp for s in sessions) + timedelta(days=1)
            if sessions
            else datetime(2023, 12, 1)
        )
        qa_list = convo["qa"]
        max_q = getattr(args, "max_q", 0) or 0
        if max_q > 0 and len(qa_list) > max_q:
            by_c: dict[int, list[dict]] = {}
            for q in qa_list:
                by_c.setdefault(int(q.get("category") or 0), []).append(q)
            per = max(1, max_q // max(1, len(by_c)))
            sel_q: list[dict] = []
            for c in sorted(by_c):
                pool = by_c[c]
                step = max(1, len(pool) // per)
                sel_q.extend(pool[j * step] for j in range(min(per, len(pool))))
            qa_list = sel_q[:max_q]
        for name in args.systems:
            if name == "contextmemory":
                sys_obj = CoreMemorySystem(
                    reader, extractor=LLMExtractor(
                        make_extractor(getattr(args, "extract_model", None) or rmodel)),
                    embedder=embedder,
                    container_tag=f"locomo-{ci}")
            elif name == "contextmemory-edge":
                sys_obj = EdgeMemorySystem(
                    reader,
                    embedder=embedder,
                    container_tag=f"edge-locomo-{ci}")
            elif name == "contextmemory-frontier":
                sys_obj = FrontierMemorySystem(
                    reader,
                    embedder=embedder,
                    container_tag=f"frontier-locomo-{ci}")
            elif name == "supermemory":
                sys_obj = make_third_party(name, reader, f"sm-locomo-{ci}")
            else:
                sys_obj = resolve_baseline(
                    name, reader, chars=False, embed_model=emodel, base_url=ebase,
                    embedder=embedder,
                )
            t0 = time.perf_counter()
            for s in sessions:
                sys_obj.ingest(s)
            ingest_s = time.perf_counter() - t0
            correct, total = 0, 0
            judged_ok = 0
            cat_ok: dict[int, list[bool]] = {}
            cat_j: dict[int, list[bool]] = {}
            workers = max(1, int(getattr(args, "workers", 1) or 1))

            def _eval_locomo_q(
                q: dict,
                _sys=sys_obj,
                _qdate=qdate,
                _ci=ci,
                _name=name,
            ) -> dict:
                cat = int(q.get("category") or 0)
                try:
                    hyp = _sys.answer(q["question"], _qdate)
                except Exception as exc:  # noqa: BLE001
                    hyp = f"[error: {exc}]"
                is_abs = "answer" not in q
                if not is_abs:
                    ok = deterministic_match(hyp, str(q["answer"]))
                    gold = str(q["answer"])
                else:
                    ok = is_abstention(hyp)
                    gold = f"<abstain; trap={q.get('adversarial_answer')}>"
                j_ok = ok
                if judge_client is not None:
                    from contextmemory.eval.scoring import (
                        _judge_yes,
                        build_anscheck_prompt,
                    )

                    qtype = "temporal-reasoning" if cat == 2 else "multi-session"
                    ans_for_judge = (
                        "This question is unanswerable or based on a false "
                        f"premise (adversarial trap: {q.get('adversarial_answer', '')}). "
                        "The model is correct if it abstains, says there is not "
                        "enough information, or corrects the false premise."
                        if is_abs
                        else gold
                    )
                    jp = build_anscheck_prompt(
                        qtype,
                        q["question"],
                        ans_for_judge,
                        hyp,
                        is_abs,
                    )
                    try:
                        j_ok = _judge_yes(
                            judge_client.complete(
                                [{"role": "user", "content": jp}], temperature=0.0
                            )
                        )
                    except Exception:
                        j_ok = ok
                return {
                    "convo": _ci, "system": _name, "cat": cat,
                    "q": q["question"], "gold": gold, "hyp": hyp[:500],
                    "ok": ok, "judged": j_ok if judge_client else None,
                }

            if workers > 1 and name != "supermemory":
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    q_rows = list(pool.map(_eval_locomo_q, qa_list))
            else:
                q_rows = [_eval_locomo_q(q) for q in qa_list]
            for row in q_rows:
                cat = row["cat"]
                correct += int(bool(row["ok"]))
                judged_ok += int(bool(row["judged"] if judge_client else row["ok"]))
                total += 1
                cat_ok.setdefault(cat, []).append(bool(row["ok"]))
                cat_j.setdefault(cat, []).append(
                    bool(row["judged"] if judge_client else row["ok"])
                )
                ckpt(out, row)
            acc = correct / max(1, total)
            mh_vals = [v for k, vs in cat_ok.items() if k != 5 for v in vs]
            adv_vals = cat_ok.get(5, [])
            mh_acc = sum(mh_vals) / max(1, len(mh_vals))
            adv_acc = sum(adv_vals) / max(1, len(adv_vals))
            entry_str = (
                f"det {correct}/{total}={acc:.3f} "
                f"(qa {mh_acc:.3f}, adv {adv_acc:.3f})"
            )
            if judge_client is not None:
                j_acc = judged_ok / max(1, total)
                jmh_vals = [v for k, vs in cat_j.items() if k != 5 for v in vs]
                jadv_vals = cat_j.get(5, [])
                entry_str += (
                    f" | judge {judged_ok}/{total}={j_acc:.3f} "
                    f"(qa {sum(jmh_vals)/max(1,len(jmh_vals)):.3f}, "
                    f"adv {sum(jadv_vals)/max(1,len(jadv_vals)):.3f})"
                )
            summary[f"{ci}/{name}"] = entry_str
            print(f"  convo {ci} {name}: {entry_str} "
                  f"(ingest {ingest_s:.0f}s)", flush=True)
    print(json.dumps(summary, indent=1))
    print(f"checkpoint: {out}")
    if judge_client is not None:
        judge_client.close()
    reader.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Official benchmark runs (1B rig)")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("beam", help="BEAM-100K subset, official judge prompt")
    b.add_argument("--bucket", default="100K")
    b.add_argument("--convos", nargs="+", type=int, default=[0, 1])
    b.add_argument("--workers", type=int, default=1)
    b.add_argument("--max-probes", type=int, default=0,
                   help="optional stratified cap on probes per convo (0 = all)")
    b.add_argument("--systems", nargs="+",
                   default=["contextmemory", "recency"])
    b.add_argument("--reader-model", default=None)
    b.add_argument("--reader-base-url", default=None)
    b.add_argument("--judge-model", default=None)
    b.add_argument("--judge-base-url", default=None)
    b.add_argument("--embed-base-url", default=None)
    b.add_argument("--extract-model", default=None,
                   help="write-path model for every contender's extraction "
                        "(default: the reader model)")
    b.add_argument("--embed-model", default=None,
                   help="embedding model for contextmemory (default: auto)")
    b.set_defaults(func=cmd_beam)

    lv = sub.add_parser("longmemeval", help="official oracle/S replay + judge")
    lv.add_argument("--dataset", choices=["oracle", "s"], default="oracle",
                    help="oracle (~2 sessions/Q) or s (~48 sessions / 115K tokens/Q)")
    lv.add_argument("--n", type=int, default=30)
    lv.add_argument("--workers", type=int, default=1,
                    help="parallel workers for answering/judging (use with hosted readers)")
    lv.add_argument("--systems", nargs="+",
                    default=["contextmemory", "full-history", "recency-2"])
    lv.add_argument("--judge", action="store_true")
    lv.add_argument("--reader-model", default=None,
                    help="reader model for ALL contenders (default: qwen2.5:1.5b)")
    lv.add_argument("--reader-base-url", default=None,
                    help="Ollama base URL for reader/embedder (default: localhost:11434)")
    lv.add_argument("--judge-model", default=None,
                    help="LLM judge model (default: reader model)")
    lv.add_argument("--judge-base-url", default=None,
                    help="Ollama base URL for judge (default: localhost:11434)")
    lv.add_argument("--embed-base-url", default=None,
                    help="Ollama base URL for embedder (default: reader-base-url or localhost:11434)")
    lv.add_argument("--think", action="store_true",
                    help="opt in to adaptive bounded thinking on supporting readers")
    lv.add_argument("--extract-model", default=None,
                    help="write-path model for every contender's extraction "
                         "(default: the reader model)")
    lv.add_argument("--embed-model", default=None,
                    help="embedding model for contextmemory (default: auto)")
    lv.set_defaults(func=cmd_longmemeval)

    m = sub.add_parser("locomo", help="official locomo10 full-QA replay")
    m.add_argument("--convos", nargs="+", type=int, default=[0, 1, 2])
    m.add_argument("--workers", type=int, default=1)
    m.add_argument("--max-q", type=int, default=0,
                   help="optional stratified cap on QAs per convo (0 = all)")
    m.add_argument("--systems", nargs="+",
                   default=["contextmemory", "full-history", "recency-2"])
    m.add_argument("--reader-model", default=None,
                   help="reader model for ALL contenders (default: qwen2.5:1.5b)")
    m.add_argument("--reader-base-url", default=None,
                   help="Ollama base URL for reader/embedder (default: localhost:11434)")
    m.add_argument("--judge-model", default=None,
                   help="optional LLM judge model in addition to det containment")
    m.add_argument("--judge-base-url", default=None,
                   help="Ollama base URL for judge (default: localhost:11434)")
    m.add_argument("--embed-base-url", default=None)
    m.add_argument("--think", action="store_true",
                   help="opt in to adaptive bounded thinking on supporting readers")
    m.add_argument("--extract-model", default=None,
                   help="write-path model for every contender's extraction "
                        "(default: the reader model)")
    m.add_argument("--embed-model", default=None,
                   help="embedding model for contextmemory (default: auto)")
    m.set_defaults(func=cmd_locomo)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
