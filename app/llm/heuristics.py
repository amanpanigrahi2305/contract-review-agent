"""Keyword heuristics behind the fake chat model (demo and load test without tokens).

This is not a real extractor. It lets the whole pipeline (retrieval, grounding check,
review queue, UI, CSV) run end to end with no API key.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from app.clauses import CLAUSE_KEYS
from app.graph.schemas import BaselineExtraction, ClauseExtraction, ClauseFinding, Verification

PATTERNS: dict[str, re.Pattern[str]] = {
    k: re.compile(p, re.IGNORECASE)
    for k, p in {
        "governing_law": r"governed by|governing law|construed in accordance with the laws",
        "expiration_date": r"(shall|will) (continue|remain) in (full )?(force|effect)|initial term"
        r"|term of this agreement shall|shall expire",
        "renewal_term": r"automatically (be )?renew|renewal term|successive (one|two|\d+|\(\d+\))",
        "termination_for_convenience": r"terminate[^.]{0,80}(for any reason|without cause"
        r"|for convenience|at any time)",
        "cap_on_liability": r"in no event shall[^.]{0,60}liabilit|shall not exceed|aggregate "
        r"liability|limitation of liability",
        "uncapped_liability": r"(limitation|exclusion)s? [^.]{0,60}shall not apply",
        "non_compete": r"not[^.]{0,40}\bcompet|non-?compet",
        "exclusivity": r"exclusive (right|distributor|supplier|basis|provider|reseller)"
        r"|exclusively",
        "change_of_control": r"change (of|in) control",
        "anti_assignment": r"(may not|shall not|neither party may|nor)[^.]{0,60}\bassign",
    }.items()
}
_SENT_END = re.compile(r"\.(\s|$)")


def _sentence_at(text: str, pos: int) -> str:
    start = max(text.rfind(". ", 0, pos), text.rfind("\n", 0, pos))
    start = 0 if start < 0 else start + 1
    m = _SENT_END.search(text, pos)
    end = m.start() + 1 if m else len(text)
    return text[start:end].strip()


def find_clause(clause: str, text: str) -> str | None:
    m = PATTERNS[clause].search(text)
    return _sentence_at(text, m.start()) if m else None


def heuristic_answer(schema: type[BaseModel], ctx: dict[str, Any]) -> dict[str, Any]:
    if schema is ClauseExtraction:
        clause = ctx["clause"]
        for w in ctx.get("windows", []):
            quote = find_clause(clause, w["text"])
            if quote:
                return {
                    "present": True,
                    "quote": quote,
                    "excerpt_id": w["id"],
                    "normalized_value": None,
                    "confidence": 0.8,
                    "reason": "keyword match (fake model)",
                }
        return {
            "present": False,
            "quote": "",
            "excerpt_id": None,
            "normalized_value": None,
            "confidence": 0.7,
            "reason": "no keyword match (fake model)",
        }
    if schema is BaselineExtraction:
        text = ctx.get("text", "")
        out: dict[str, Any] = {}
        for k in CLAUSE_KEYS:
            quote = find_clause(k, text)
            out[k] = ClauseFinding(
                present=quote is not None,
                quote=quote or "",
                normalized_value=None,
                confidence=0.8 if quote else 0.7,
                reason="keyword match (fake model)" if quote else "no keyword match (fake model)",
            ).model_dump()
        return out
    if schema is Verification:
        ok = PATTERNS[ctx["clause"]].search(ctx.get("quote", "")) is not None
        return {"reason": "keyword check (fake model)", "establishes_clause": ok, "confidence": 0.7}
    raise TypeError(f"fake model has no heuristic for {schema.__name__}")
