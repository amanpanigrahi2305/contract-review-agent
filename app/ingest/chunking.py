"""Section-aware chunking with exact character offsets.

1. Split the text into units: paragraphs (blank-line separated). Paragraphs longer than
   the chunk size are split into sentences, and very long sentences into token windows.
2. Pack units into chunks of about `max_tokens`. A heading (e.g. "12. GOVERNING LAW",
   "Section 4.2", "ARTICLE IV") starts a new chunk once the current one is big enough,
   so chunks follow the contract's sections.
3. Inside a long section, the next chunk repeats the last units of the previous one
   (about `overlap_tokens`), so a clause cut at a boundary is whole in one of them.

Every chunk is a contiguous slice: `text[chunk.start:chunk.end] == chunk.text`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingest.text import Document
from app.ingest.tokens import count_tokens

_PARA_BREAK = re.compile(r"\n[ \t\f]*\n")
_SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+(?=[\"'(\[A-Z0-9])")
_HEADING = re.compile(
    r"""^\s*(
        (ARTICLE|Article|SECTION|Section|SCHEDULE|Schedule|EXHIBIT|Exhibit)\s+[0-9IVXLC]+[A-Z]?\b
      | \(?[0-9]{1,2}(\.[0-9]{1,2}){0,3}\)?\.?\s+[A-Z][A-Za-z]
      | [A-Z][A-Z0-9 ,&/\-()']{3,80}$
    )""",
    re.VERBOSE,
)
_HEADING_TITLE_MAX = 90


@dataclass(frozen=True)
class Chunk:
    idx: int
    start: int
    end: int
    text: str
    heading: str | None
    page_start: int
    page_end: int
    n_tokens: int


@dataclass(frozen=True)
class _Unit:
    start: int
    end: int
    tokens: int
    heading: str | None  # set when this unit starts a section


_NUMBERING = re.compile(
    r"^((ARTICLE|Article|SECTION|Section)\s+[0-9IVXLC]+[A-Z]?"
    r"|\(?[0-9]{1,2}(\.[0-9]{1,2}){0,3}\)?)\.?\s*"
)
_NOT_HEADINGS = ("CONFIDENTIAL", "EXECUTION", "PAGE ", "[***]", "***")


def _heading_of(par: str) -> str | None:
    first_line = par.strip().split("\n", 1)[0].strip()
    if not first_line or not _HEADING.match(first_line):
        return None
    if first_line.upper().startswith(_NOT_HEADINGS):
        return None
    # "6.4 Taxes. Distributor will..." -> "6.4 Taxes."; "4. GOVERNING LAW" -> as is
    m = _NUMBERING.match(first_line)
    prefix = first_line[: m.end()] if m else ""
    rest = first_line[len(prefix) :]
    stop = re.search(r"[.:](\s|$)", rest)
    title = rest[: stop.end()] if stop and stop.start() > 0 else rest
    return " ".join((prefix + title).split())[:_HEADING_TITLE_MAX]


def _split_long(text: str, start: int, end: int, max_tokens: int) -> list[tuple[int, int]]:
    """Split [start, end) into pieces of at most max_tokens, at sentence ends if possible."""
    pieces: list[tuple[int, int]] = []
    s = start
    for m in _SENTENCE_END.finditer(text, start, end):
        pieces.append((s, m.start()))
        s = m.end()
    pieces.append((s, end))
    out: list[tuple[int, int]] = []
    for a, b in pieces:
        if count_tokens(text[a:b]) <= max_tokens:
            out.append((a, b))
            continue
        # no usable sentence break: cut by characters (about 4 chars per token)
        step = max_tokens * 4
        for x in range(a, b, step):
            out.append((x, min(x + step, b)))
    return [(a, b) for a, b in out if text[a:b].strip()]


def _units(text: str, max_tokens: int) -> list[_Unit]:
    units: list[_Unit] = []
    pos = 0
    bounds: list[tuple[int, int]] = []
    for m in _PARA_BREAK.finditer(text):
        bounds.append((pos, m.start()))
        pos = m.end()
    bounds.append((pos, len(text)))
    for a, b in bounds:
        par = text[a:b]
        if not par.strip():
            continue
        # trim surrounding whitespace but keep exact offsets
        a += len(par) - len(par.lstrip())
        b -= len(par) - len(par.rstrip())
        heading = _heading_of(text[a:b])
        n = count_tokens(text[a:b])
        if n <= max_tokens:
            units.append(_Unit(a, b, n, heading))
            continue
        for i, (x, y) in enumerate(_split_long(text, a, b, max_tokens)):
            units.append(_Unit(x, y, count_tokens(text[x:y]), heading if i == 0 else None))
    return units


def chunk_document(doc: Document, max_tokens: int = 400, overlap_tokens: int = 60) -> list[Chunk]:
    text = doc.text
    units = _units(text, max_tokens)
    min_section_tokens = max_tokens // 4

    # section heading in force at each unit
    heading_at: dict[int, str | None] = {}
    last: str | None = None
    for u in units:
        if u.heading is not None:
            last = u.heading
        heading_at[u.start] = last

    groups: list[list[_Unit]] = []
    cur: list[_Unit] = []
    cur_tokens = 0
    for u in units:
        new_section = bool(cur) and u.heading is not None and cur_tokens >= min_section_tokens
        too_big = bool(cur) and cur_tokens + u.tokens > max_tokens
        if new_section:
            groups.append(cur)
            cur, cur_tokens = [], 0
        elif too_big:
            groups.append(cur)
            # overlap: carry the tail of the previous chunk into the next one
            tail: list[_Unit] = []
            t = 0
            for prev in reversed(cur):
                if t + prev.tokens > overlap_tokens:
                    break
                tail.insert(0, prev)
                t += prev.tokens
            cur, cur_tokens = tail, t
        cur.append(u)
        cur_tokens += u.tokens
    if cur:
        groups.append(cur)

    chunks: list[Chunk] = []
    for us in groups:
        s, e = us[0].start, us[-1].end
        body = text[s:e]
        chunks.append(
            Chunk(
                idx=len(chunks),
                start=s,
                end=e,
                text=body,
                heading=heading_at[us[0].start],
                page_start=doc.page_at(s),
                page_end=doc.page_at(max(e - 1, s)),
                n_tokens=count_tokens(body),
            )
        )
    return chunks
