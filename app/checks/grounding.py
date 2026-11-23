"""Deterministic quote-grounding check (no model).

A quote passes only if, after whitespace and typographic normalization, it occurs in the
contract text. Its character offsets are resolved from the match and verified: the
normalized text at [start, end) must equal the normalized quote. This is the main defense
against invented clauses: an answer whose quote is not in the document is rejected.

Normalization: runs of whitespace -> one space; curly quotes -> straight; dashes -> "-";
non-breaking space -> space; soft hyphen removed; Unicode compatibility forms folded
(NFKC: a Greek question mark U+037E that PDFs use for ";" becomes ";", "ﬁ" becomes "fi").
Case is kept (an exact quote).
Layout filler (a run of 3+ of - _ . * = ~, e.g. "pursuant ------------- hereto" left by
PDF conversion in CUAD texts) counts as whitespace: models drop it when they quote, and it
carries no words, so the check still rejects any invented or changed wording.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_FILLER = re.compile(r"[-_.*=~‐-―]{3,}")

_TRANSLATE = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "′": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "″": '"',
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "−": "-",
        " ": " ",
        "­": "",
    }
)


@dataclass(frozen=True)
class NormalizedText:
    norm: str
    index: list[int]  # position in norm -> position in the original text


def normalize_with_map(text: str) -> NormalizedText:
    out: list[str] = []
    idx: list[int] = []
    filler = bytearray(len(text))
    for m in _FILLER.finditer(text):
        filler[m.start() : m.end()] = b"\x01" * (m.end() - m.start())
    prev_space = True  # drops leading whitespace
    for i, raw in enumerate(text):
        if filler[i]:
            mapped = " "
        elif raw < "\x80":
            mapped = raw
        else:  # compatibility forms: U+037E -> ";", "ﬁ" -> "fi", fullwidth -> ASCII
            mapped = unicodedata.normalize("NFKC", raw).translate(_TRANSLATE)
        for ch in mapped:
            if ch.isspace():
                if prev_space:
                    continue
                out.append(" ")
                idx.append(i)
                prev_space = True
            else:
                out.append(ch)
                idx.append(i)
                prev_space = False
    if out and out[-1] == " ":
        out.pop()
        idx.pop()
    return NormalizedText("".join(out), idx)


def normalize_ws(text: str) -> str:
    return normalize_with_map(text).norm


@dataclass(frozen=True)
class Grounding:
    passed: bool
    start: int | None
    end: int | None
    reason: str  # ok | empty_quote | not_found | offset_mismatch
    in_window: bool | None = None


class GroundingChecker:
    """Locates and verifies quotes in one contract. Build once per contract."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._nt = normalize_with_map(text)

    def locate(self, quote: str, window: tuple[int, int] | None = None) -> Grounding:
        q = normalize_ws(quote)
        if not q:
            return Grounding(False, None, None, "empty_quote")
        norm, index = self._nt.norm, self._nt.index
        first: int | None = None
        chosen: int | None = None
        pos = norm.find(q)
        while pos != -1:
            if first is None:
                first = pos
            if window is not None:
                s, e = index[pos], index[pos + len(q) - 1] + 1
                if s >= window[0] and e <= window[1]:
                    chosen = pos
                    break
            else:
                break
            pos = norm.find(q, pos + 1)
        if first is None:
            return Grounding(False, None, None, "not_found")
        p = chosen if chosen is not None else first
        start, end = index[p], index[p + len(q) - 1] + 1
        # verify the offsets: the cited slice must say exactly the quote
        if normalize_ws(self.text[start:end]) != q:
            return Grounding(False, start, end, "offset_mismatch")
        in_window = None if window is None else chosen is not None
        return Grounding(True, start, end, "ok", in_window)

    def verify_offsets(self, quote: str, start: int, end: int) -> bool:
        """True if text[start:end] says the quote (after normalization)."""
        if not (0 <= start < end <= len(self.text)):
            return False
        return normalize_ws(self.text[start:end]) == normalize_ws(quote)
