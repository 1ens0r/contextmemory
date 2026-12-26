"""Zero-LLM deterministic bi-temporal memory compiler for Edge AI CPU hosts.

``EdgeExtractor`` replaces multi-second-per-window LLM extraction on CPU-only
edge devices with deterministic English linguistic + structural compilation:

* Atomic sentence splitting so distinct attributes (e.g. ``name`` and
  ``location``, ``employer`` and ``job_title``) produce independent cells and
  never overwrite each other.
* Multi-speaker prefix routing (``Alice: ...``, ``Bob: ...``) with strict
  per-speaker subject attribution.
* Canonical slot extraction (``name``, ``location``, ``employer``,
  ``job_title``, ``personal_best``, ``service``, ``preference``, ``education``,
  ``pet``, ``hobby``, ``plan``, ``health``, ``relationship``, ``possession``)
  so the C++ ETMC core builds bi-temporal ``StateProjection`` chains, closes
  validity windows, links ``Updates`` edges, and activates SleepGate - all in
  microseconds with ZERO LLM calls.
* Assistant boilerplate filtering: generic essays are skipped (verbatim text
  still lives in C++ ``EpisodeSpan``s), while high-signal structured lines
  (tables, schedule/rotation rows, colon-mapped specs, explicit technical
  definitions) are compiled into compact ``WORLD`` / ``PROCEDURE`` cells.
* Deterministic event-date resolution via ``extractor._parse_date``.
"""

from __future__ import annotations

import re

from ..core import EXPERIENCE, PREFERENCE, PROCEDURE, WORLD, CellInput, to_ms
from ..eval.protocol import Session
from .extractor import _parse_date

_GENERIC_ROLES = {"user", "assistant", "system", "tool"}

_NAMED_SPEAKER_RE = re.compile(r"^([A-Z][a-zA-Z0-9_-]{1,20}):\s+(.*)$")

# Sentence boundary splitter preserving decimals (3.5), times (25:50), and
# abbreviations like "St.", "Mr.", "Dr.", "vs.", "e.g.", "i.e.".
_SENT_SPLIT_RE = re.compile(
    r"(?<!\bSt)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bDr)(?<!\bJr)(?<!\bSr)"
    r"(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)(?<!\d)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)

_META_CHATTER_RE = re.compile(
    r"^(?:that'?s\s+(?:a\s+)?(?:great|awesome|helpful|good|interesting|nice)|"
    r"i'?ll\s+(?:definitely\s+)?(?:check\s+out|try|keep|look\s+into|consider)|"
    r"i'?m\s+(?:glad|happy)\s+you\s+helped|"
    r"i'?m\s+looking\s+for\s+(?:some\s+)?(?:new\s+)?"
    r"(?:advice|tips|ideas|recommendations|suggestions)|"
    r"(?:can|could|would)\s+you\s+(?:help\s+me|give\s+me|suggest|recommend)|"
    r"do\s+you\s+(?:have|know)\s+(?:any\s+)?"
    r"(?:recommendations|suggestions|tips|advice|ideas))\b",
    re.IGNORECASE,
)

_FACT_SIGNAL_RE = re.compile(
    r"(?:\$\d|\d+:\d+|\d+%|\b\d+\s*(?:minutes?|mins?|hours?|days?|weeks?|"
    r"months?|years?|people|miles?|km|dollars?|bucks?|stars?|items?)\b|"
    r"\b(?:bought|purchased|downloaded|spent|visited|went\s+to|attended|"
    r"finished|signed|inherited|received|ordered|made|baked|read|watched|"
    r"ran|exchanged|returned|completed|joined|graduated|adopted|switched|"
    r"serviced|repaired|replaced|loves?|prefers?|favorite|favourite)\b)",
    re.IGNORECASE,
)
_FILLER_RE = re.compile(
    r"^(?:hi+|hello+|hey+|thanks?(?:\s+(?:a lot|so much|again))?|"
    r"thank\s+you(?:\s+(?:so much|very much))?|ok(?:ay)?|sure|sounds?\s+good|"
    r"got\s+it|great|cool|nice|awesome|wow|bye|goodbye|see\s+you|"
    r"good\s+(?:morning|afternoon|evening|night)|you'?re\s+welcome|"
    r"no\s+problem|of\s+course|glad\s+(?:i\s+could\s+help|to\s+help)|"
    r"long\s+time\s+no\s+(?:talk|see)|good\s+to\s+(?:see|hear\s+from)\s+you|"
    r"just\s+wanted\s+to\s+say\s+hi|take\s+a\s+look(?:\s+at\s+this)?|"
    r"show\s+me\s+when\s+you\s+can|glad\s+you\s+like\s+it|"
    r"yeah[,]?\s+it'?s\s+true|and\s+you'?re\s+part\s+of\s+that|"
    r"you'?re\s+an\s+inspiration(?:\s+to\s+us\s+all)?|"
    r"(?:hey|hi|hello|yeah|thanks|wow)[,!\s]+[A-Z][a-z]+)"
    r"[.!,?]*$",
    re.IGNORECASE,
)

_PHATIC_STOPWORDS = frozenset({
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself",
    "we", "us", "our", "they", "them", "their", "he", "him", "his", "she",
    "her", "it", "its", "this", "that", "these", "those", "a", "an", "the",
    "and", "or", "but", "so", "for", "of", "to", "in", "on", "at", "by",
    "with", "from", "up", "out", "is", "am", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "can",
    "could", "would", "should", "will", "just", "very", "really", "too",
    "also", "well", "now", "here", "there", "yeah", "yes", "no", "oh",
    "hey", "hi", "hello", "wow", "thanks", "thank", "sure", "okay", "ok",
    "cool", "nice", "great", "awesome", "good", "glad", "true", "all",
    "lot", "much", "more", "some", "any", "how", "what", "when", "where",
    "who", "why", "look", "see", "talk", "say", "part", "take", "show",
    "like", "love", "sounds", "feels", "hope", "doing", "going",
    "im", "youre", "thats", "dont", "cant", "ill", "ive",
})


def _substantive_token_count(sentence: str, speaker: str = "") -> int:
    spk = speaker.strip().lower()
    toks = re.findall(r"[a-z0-9]+", sentence.lower())
    return sum(
        1 for t in toks
        if len(t) >= 3 and t not in _PHATIC_STOPWORDS and t != spk
    )


def _is_phatic_chatter(sentence: str, speaker: str = "") -> bool:
    if "[" in sentence:
        return False
    if _FILLER_RE.match(sentence.strip()):
        return True
    if any(ch.isdigit() for ch in sentence):
        return False
    if _FACT_SIGNAL_RE.search(sentence):
        return False
    return _substantive_token_count(sentence, speaker) < 3

# High-signal structured assistant lines worth compiling into atomic cells.
_ASSISTANT_STRUCTURED_RE = re.compile(
    r"(?:"
    r"^\s*\|.+\|\s*$|"
    r"\b(?:is|are|was|were)\s+(?:implemented|built|written|powered|defined|used|"
    r"assigned|scheduled|located|supported)\s+(?:in|by|with|on|at|to|for)\b|"
    r"\b(?:uses|implements|supports|requires|runs on|maps to|stands for)\b|"
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b.{0,40}\d|"
    r"\b(?:shift|rotation|schedule|agent\s*\d+)\b"
    r")",
    re.IGNORECASE,
)

_ASSISTANT_BOILERPLATE_RE = re.compile(
    r"^(?:certainly|sure|of\s+course|here\s+(?:are|is)|i'?d\s+be\s+happy|"
    r"let\s+me\s+know|feel\s+free|hope\s+this\s+helps|good\s+luck|"
    r"in\s+summary|overall|to\s+summarize|great\s+question)",
    re.IGNORECASE,
)

# Common capitalized non-entity sentence-initial tokens.
_NON_ENTITY_WORDS = {
    "I", "The", "A", "An", "My", "Your", "Our", "Their", "His", "Her", "Its",
    "We", "You", "They", "He", "She", "It", "This", "That", "These", "Those",
    "Yes", "No", "Sure", "Okay", "Well", "Actually", "Recently", "Yesterday",
    "Today", "Tomorrow", "Last", "Next", "Also", "Plus", "Anyway", "However",
    "Therefore", "Because", "Since", "After", "Before", "When", "Where", "What",
    "Which", "Who", "How", "Why", "Just", "Still", "Now", "Then", "Here",
    "There", "Some", "Many", "Much", "Most", "Very", "Really", "Oh", "Hey",
    "Hi", "Hello", "Thanks", "Thank", "Sorry", "Please", "Maybe", "Perhaps",
    "Fortunately", "Unfortunately", "Finally", "First", "Second", "Third",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
}

_PROPER_NOUN_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9_+-]*(?:\s+[A-Z][a-zA-Z0-9_+-]*){0,2})\b"
)

# Canonical slot extraction patterns (ordered most specific -> general).
# Tuple: (predicate, kind, salience, tags, regex, object_group)
# Note: matched against the stripped declarative sentence.
_SLOT_RULES: tuple[
    tuple[str, int, float, tuple[str, ...], re.Pattern[str], int], ...
] = (
    (
        "name",
        WORLD,
        0.90,
        ("identity", "name"),
        re.compile(
            r"\b(?:my\s+name\s+is|i'?m\s+called|call\s+me)\s+"
            r"([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "personal_best",
        WORLD,
        0.88,
        ("metric", "personal_best"),
        re.compile(
            r"\b(?:personal\s+best|new\s+(?:pr|pb|record)|fastest\s+time|"
            r"best\s+time)\b[^.!?\n]{0,65}?\b(?:with\s+a\s+time\s+of|"
            r"finished\s+in|improved\s+to|is|of|to|at|was|hit|ran|clocked)\s+"
            r"(\d{1,3}:\d{2}(?::\d{2})?|\d+(?:\.\d+)?\s*"
            r"(?:minutes?|mins?|seconds?|secs?|hours?|hrs?|miles?|km|lbs?|kg))",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "service",
        WORLD,
        0.86,
        ("service", "location"),
        re.compile(
            r"\b(?:got|had|took|brought|take|bring)\s+(?:my|our|the)\s+"
            r"[a-z][a-z0-9 -]{1,28}?\s+"
            r"(?:serviced|repaired|fixed|tuned|maintained|checked|replaced)\s+"
            r"(?:at|by|from)\s+([^.,;!?]+)",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "service",
        WORLD,
        0.86,
        ("service", "update"),
        re.compile(
            r"\b(?:switched|changed|moved)\s+(?:to|over\s+to)\s+"
            r"([^.,;!?]+?)\s+for\s+(?:my|our|the)\s+[a-z][a-z0-9 -]{1,28}",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "location",
        WORLD,
        0.86,
        ("location",),
        re.compile(
            r"\b(?:(?:i|we)\s+(?:currently\s+)?(?:live|reside|stay)\s+in|"
            r"(?:i|we)(?:'ve|\s+have)\s+been\s+living\s+in|"
            r"(?:i|we)\s+(?:just\s+|recently\s+)?(?:moved|relocated)\s+to|"
            r"(?:i|we)\s+(?:am|are|'m|'re)\s+(?:now\s+)?(?:living|based|located|moving|relocating)\s+(?:in|to)|"
            r"(?:i|we)\s+(?:arrived)\s+in)\s+"
            r"([^.,;!?\n]{2,48})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "job_title",
        WORLD,
        0.85,
        ("work", "role"),
        re.compile(
            r"\b(?:i\s+work\s+as\s+(?:a|an)\s+|"
            r"i\s+(?:was\s+)?promoted\s+to\s+(?:a|an)?\s*|"
            r"my\s+(?:new\s+|current\s+)?(?:role|title|position|job)\s+is\s+"
            r"(?:a|an)?\s*|"
            r"i'?m\s+(?:now\s+)?working\s+as\s+(?:a|an)\s+)"
            r"([^.,;!?\n]{2,48})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "employer",
        WORLD,
        0.85,
        ("work", "employer"),
        re.compile(
            r"\b(?:(?:i|we)\s+(?:currently\s+|now\s+)?work\s+(?:at|for)|"
            r"(?:i|we)\s+(?:just\s+)?joined|"
            r"(?:i|we)\s+started\s+(?:working\s+)?(?:at|for)|"
            r"(?:i|we)(?:'m|'re|\s+am|\s+are)\s+(?:now\s+)?employed\s+(?:at|by|with)|"
            r"(?:^|(?<=[,;]\s)|i\s+)got\s+(?:a\s+job|hired)\s+(?:at|by|with))\s+"
            r"([^.,;!?\n]{2,48})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "education",
        WORLD,
        0.82,
        ("education",),
        re.compile(
            r"\b(?:graduated\s+(?:with\s+(?:a\s+)?(?:degree\s+in\s+)?|from\s+)|"
            r"majored\s+in|degree\s+in|studied)\s+([^.,;!?\n]{2,56})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "preference",
        PREFERENCE,
        0.82,
        ("preference",),
        re.compile(
            r"\b(?:my\s+favo(?:u)?rite\s+[a-z0-9 -]{2,24}\s+is|"
            r"i\s+(?:really\s+)?(?:love|prefer|like|enjoy)|"
            r"i\s+(?:have\s+)?been\s+using|"
            r"i'?m\s+(?:really\s+)?(?:into|learning|focused\s+on))\s+"
            r"([^.!?\n]{2,72})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "pet",
        WORLD,
        0.78,
        ("pet",),
        re.compile(
            r"\b(?:my|our|i\s+have\s+a|i\s+adopted\s+a)\s+"
            r"(?:dog|cat|puppy|kitten|pet|bird|rabbit|hamster)\b"
            r"(?:[^.!?\n]{0,40}?\b(?:named|called)\s+([A-Z][a-zA-Z'-]+))?",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "hobby",
        PREFERENCE,
        0.76,
        ("hobby",),
        re.compile(
            r"\b(?:my\s+hobb(?:y|ies)\s+(?:is|are|include)|"
            r"i\s+(?:recently\s+)?started\s+(?:doing|practicing|learning)|"
            r"in\s+my\s+free\s+time\s+i)\s+([^.,;!?\n]{2,60})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "plan",
        EXPERIENCE,
        0.76,
        ("plan",),
        re.compile(
            r"\b(?:i'?m\s+planning\s+to|i\s+plan\s+to|we'?re\s+planning\s+to|"
            r"going\s+to\s+visit|heading\s+to|trip\s+to)\s+([^.!?\n]{2,64})",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "health",
        WORLD,
        0.78,
        ("health",),
        re.compile(
            r"\b(?:i'?m\s+allergic\s+to|diagnosed\s+with|i\s+have\s+an?\s+allergy\s+to|"
            r"vegetarian|vegan|gluten[- ]free|lactose[- ]intolerant)\b"
            r"(?:\s+([^.,;!?\n]{2,48}))?",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "relationship",
        WORLD,
        0.76,
        ("relationship",),
        re.compile(
            r"\b(?:my\s+(?:wife|husband|partner|spouse|sister|brother|mother|mom|"
            r"father|dad|daughter|son|friend|cousin|aunt|uncle|grandm(?:a|other)|"
            r"grandp(?:a|ather))\s+(?:is\s+|named\s+)?)([A-Z][a-zA-Z'-]+)",
            re.IGNORECASE,
        ),
        1,
    ),
    (
        "possession",
        WORLD,
        0.75,
        ("possession",),
        re.compile(
            r"\b(?:i\s+(?:just\s+)?(?:bought|purchased|inherited|acquired|picked\s+up|"
            r"ordered|got)\s+(?:a|an|some|my\s+new)?\s*)([^.,;!?\n]{2,64})",
            re.IGNORECASE,
        ),
        1,
    ),
)

_CLEAN_OBJ_TAIL_RE = re.compile(
    r"\s+(?:because|since|so\s+that|which|where|when|last\s+\w+|yesterday|"
    r"today|tomorrow|this\s+\w+|next\s+\w+|recently)\b.*$",
    re.IGNORECASE,
)


def _clean_object(raw: str) -> str:
    obj = raw.strip().strip("\"'`.,;:!?")
    obj = _CLEAN_OBJ_TAIL_RE.sub("", obj).strip().strip("\"'`.,;:!?")
    if len(obj) > 64:
        obj = obj[:64].rsplit(" ", 1)[0].strip()
    return obj


def _extract_entities(text: str, extra: str = "") -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    if extra:
        key = extra.lower()
        seen.add(key)
        out.append(extra)
    for m in _PROPER_NOUN_RE.finditer(text):
        cand = m.group(1).strip()
        if not cand:
            continue
        words = cand.split()
        # Strip leading stopword-like capitalized word (e.g. "The Acme Corp").
        while words and words[0] in _NON_ENTITY_WORDS:
            words.pop(0)
        if not words:
            continue
        clean = " ".join(words)
        if len(clean) < 2:
            continue
        lk = clean.lower()
        if lk in seen:
            continue
        seen.add(lk)
        out.append(clean)
        if len(out) >= 12:
            break
    return out


def _split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = _SENT_SPLIT_RE.split(s)
        for p in parts:
            ps = p.strip()
            if ps:
                out.append(ps)
    return out


_PERSONAL_CUE_RE = re.compile(
    r"\b(?:my|i've|i'm|i'd|i\s+(?:have|had|made|did|went|bought|got|prefer|"
    r"like|love|enjoy|use|used|live|work|visited|attended|inherited|finished))\b",
    re.IGNORECASE,
)

# Leading or early anaphoric pronoun referencing the previous sentence in the
# same turn (e.g. "I inherited it recently, along with...").
_ANAPHORA_RE = re.compile(
    r"^(?:(?:i|we|he|she|they)\s+\w+(?:\s+\w+)?\s+(?:it|them|this|that|those|these)\b|"
    r"(?:it|its|it's|that|that's|this|they|they're|them|their|these|those|he|she)\b)",
    re.IGNORECASE,
)


def _is_bare_question(sentence: str) -> bool:
    if not sentence.endswith("?"):
        return False
    # Never drop questions that carry personal context/preferences/facts
    # (e.g. "Any suggestions for a lemon cake, like my lemon poppyseed cake?").
    if _PERSONAL_CUE_RE.search(sentence) and len(sentence.split()) >= 8:
        return False
    return len(sentence.split()) <= 16


_FUNCTIONAL_SLOTS = {
    "name", "location", "employer", "job_title", "personal_best", "service",
}


def _merge_coreferent_sentences(
    sentences: list[str], speaker: str = ""
) -> list[str]:
    """Coalesce intra-turn context cleanly while keeping functional slots atomic.

    1. Always attach trailing bracketed annotations (e.g. ``[shared photo: ...]``)
       to the preceding sentence so media descriptions are never orphaned.
    2. Merge anaphoric follow-up sentences AND short adjacent non-functional
       sentences within the same turn (up to 360 chars) so multi-sentence turns
       retain full context instead of fragmenting into tiny BM25/cosine traps.
    3. Never merge across functional state slots (``name``, ``location``,
       ``employer``, ``job_title``, ``personal_best``, ``service``) so
       bi-temporal StateProjections remain strictly atomic.
    """
    if len(sentences) <= 1:
        return sentences
    merged: list[str] = []
    for sent in sentences:
        if not merged:
            merged.append(sent)
            continue
        # Always attach standalone bracketed media/caption annotations to the
        # sentence they accompany, even if the preceding sentence was a slot.
        if (
            sent.startswith("[")
            and sent.endswith("]")
            and len(merged[-1]) + 1 + len(sent) <= 520
        ):
            merged[-1] = f"{merged[-1]} {sent}"
            continue
        prev_slot = _match_slot(merged[-1])
        cur_slot = _match_slot(sent)
        prev_func = prev_slot is not None and prev_slot[0] in _FUNCTIONAL_SLOTS
        cur_func = cur_slot is not None and cur_slot[0] in _FUNCTIONAL_SLOTS
        if not prev_func and not cur_func:
            prev_phatic = prev_slot is None and _is_phatic_chatter(
                merged[-1], speaker
            )
            cur_phatic = cur_slot is None and _is_phatic_chatter(sent, speaker)
            if prev_phatic and not cur_phatic:
                merged[-1] = sent
                continue
            if cur_phatic:
                # Never glue trailing phatic chatter onto another sentence
                # (whether substantive or phatic).
                continue
            max_len = 460 if _ANAPHORA_RE.search(sent) else 360
            if len(merged[-1]) + 1 + len(sent) <= max_len:
                merged[-1] = f"{merged[-1]} {sent}"
                continue
        merged.append(sent)
    return merged


def _match_slot(
    sentence: str,
) -> tuple[str, str, int, float, tuple[str, ...]] | None:
    """Return (predicate, object, kind, salience, tags) or None."""
    for pred, kind, salience, tags, pat, grp in _SLOT_RULES:
        m = pat.search(sentence)
        if not m:
            continue
        raw_obj = ""
        if grp and m.lastindex and grp <= m.lastindex and m.group(grp):
            raw_obj = m.group(grp)
        elif pred == "health":
            raw_obj = m.group(0)
        obj = _clean_object(raw_obj)
        # Skip overly noisy matches for location/employer ending in pronouns.
        if pred in ("location", "employer", "job_title") and not obj:
            continue
        if pred == "location":
            lo = obj.lower()
            if lo in ("here", "there", "this", "that", "it", "the city", "town"):
                continue
            generic_pfx = ("a ", "an ", "the ", "my ", "our ", "this ", "that ")
            has_cap = any(w[:1].isupper() for w in obj.split()[1:])
            if lo.startswith(generic_pfx) and not has_cap:
                continue
        if pred == "employer" and obj.lower() in (
            "a company", "the office", "home", "remote", "remotely",
        ):
            continue
        return (pred, obj, kind, salience, tags)
    return None


def _is_procedure_like(sentence: str) -> bool:
    ls = sentence.lower()
    return bool(
        re.search(
            r"\b(?:step\s+\d+|how\s+to|make\s+sure\s+to|always\s+|never\s+|"
            r"must\s+|should\s+use|run\s+`)\b",
            ls,
        )
    )


class EdgeExtractor:
    """Zero-LLM deterministic bi-temporal extractor for Edge CPU-only devices.

    Compiles each conversation session in microseconds into atomic
    ``CellInput`` records with canonical ``(subject, predicate, object)``,
    resolved event timestamps, speaker attribution, and entity seeds.
    """

    def __init__(self, *, max_cells_per_session: int = 120) -> None:
        self._max_cells = max(8, max_cells_per_session)

    def extract(self, session: Session) -> list[CellInput]:
        default_ts = to_ms(session.timestamp)
        source_ref = session.session_id or ""
        out: list[CellInput] = []
        seen: set[str] = set()

        def emit(cell: CellInput) -> None:
            if len(out) >= self._max_cells:
                return
            key = re.sub(r"[^a-z0-9]+", " ", cell.text.lower()).strip()
            if not key or key in seen:
                return
            seen.add(key)
            out.append(cell)

        for turn in session.turns:
            content = (turn.content or "").strip()
            if not content:
                continue

            # Detect multi-speaker dialogue prefix ("Alice: I moved to Berlin.").
            speaker_display = ""
            speaker_subject = "user" if turn.role == "user" else "assistant"
            body = content
            m_spk = _NAMED_SPEAKER_RE.match(content)
            if m_spk:
                cand_name = m_spk.group(1).strip()
                if cand_name.lower() not in _GENERIC_ROLES:
                    speaker_display = cand_name
                    speaker_subject = cand_name.lower()
                    body = m_spk.group(2).strip()
            elif turn.role == "user":
                speaker_subject = "user"

            is_generic_assistant = (
                turn.role == "assistant" and not speaker_display
            )

            if is_generic_assistant:
                # Preserve only structured factual / table / schedule lines;
                # verbatim assistant explanations remain in C++ EpisodeSpans.
                for line in body.splitlines():
                    ls = line.strip()
                    if len(ls) < 12 or len(ls) > 420:
                        continue
                    if _ASSISTANT_BOILERPLATE_RE.match(ls):
                        continue
                    if not _ASSISTANT_STRUCTURED_RE.search(ls):
                        continue
                    ev_ts = _parse_date(ls, session.timestamp)
                    is_table = ls.startswith("|")
                    emit(
                        CellInput(
                            text=ls,
                            subject="assistant",
                            predicate="schedule" if "shift" in ls.lower()
                            or "rotation" in ls.lower() else "fact",
                            object="",
                            kind=PROCEDURE if is_table else WORLD,
                            observed_at=default_ts,
                            valid_from=ev_ts or default_ts,
                            confidence=0.95,
                            salience=0.65,
                            source_ref=source_ref,
                            tags=["assistant", "structured"],
                            entities=_extract_entities(ls),
                        )
                    )
                continue

            # User or named-speaker turn: coalesce non-functional turn context
            # and attach media captions while keeping functional slots atomic.
            for sent in _merge_coreferent_sentences(
                _split_sentences(body), speaker=speaker_display
            ):
                if len(sent) < 4 or _FILLER_RE.match(sent):
                    continue
                if _is_bare_question(sent):
                    continue
                ev_ts = _parse_date(sent, session.timestamp)
                slot = _match_slot(sent)
                text = (
                    f"{speaker_display}: {sent}"
                    if speaker_display
                    else sent
                )
                entities = _extract_entities(sent, extra=speaker_display)
                body_entities = [
                    e for e in entities
                    if e.lower() != speaker_display.lower()
                ]
                if slot is not None:
                    pred, obj, kind, sal, tags = slot
                    # Multi-speaker sentences containing "I live in ..." map
                    # cleanly onto speaker_subject ("alice"), not "user".
                    emit(
                        CellInput(
                            text=text,
                            subject=speaker_subject,
                            predicate=pred,
                            object=obj,
                            kind=kind,
                            observed_at=default_ts,
                            valid_from=ev_ts or default_ts,
                            confidence=1.0,
                            salience=sal,
                            source_ref=source_ref,
                            tags=list(tags),
                            entities=entities,
                        )
                    )
                elif len(sent) >= 14:
                    # Drop phatic greetings and generic meta-chatter with no
                    # substantive body entities or concrete factual signals so
                    # real facts aren't crowded out of BM25 / dense top-K.
                    has_fact_sig = bool(_FACT_SIGNAL_RE.search(sent))
                    if (
                        _is_phatic_chatter(sent, speaker_display)
                        and not body_entities
                    ):
                        continue
                    if (
                        _META_CHATTER_RE.match(sent)
                        and not has_fact_sig
                        and not body_entities
                    ):
                        continue
                    kind = PROCEDURE if _is_procedure_like(sent) else EXPERIENCE
                    sal = 0.76 if (has_fact_sig or len(body_entities) >= 1) else 0.45
                    emit(
                        CellInput(
                            text=text,
                            subject=speaker_subject,
                            predicate="fact",
                            object="",
                            kind=kind,
                            observed_at=default_ts,
                            valid_from=ev_ts or default_ts,
                            confidence=0.95,
                            salience=sal,
                            source_ref=source_ref,
                            tags=["dialogue"] if speaker_display else [],
                            entities=entities,
                        )
                    )

        return out


__all__ = ["EdgeExtractor"]
