"""The answer for one clause, as stored, shown in the UI and exported."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.checks.grounding import GroundingChecker
from app.clauses import ClauseType

Status = Literal["auto_accepted", "needs_review", "reviewed", "missing"]
Level = Literal["high", "medium", "low"]


class ReviewInfo(BaseModel):
    action: Literal["accept", "edit", "reject"]
    reviewer: str
    at: str  # ISO timestamp


class ClauseAnswer(BaseModel):
    clause: str
    label: str
    present: bool | None
    quote: str | None = None
    start_char: int | None = None
    end_char: int | None = None
    page: int | None = None
    normalized_value: str | None = None
    confidence: float = 0.0
    confidence_level: Level = "low"
    model_confidence: float | None = None
    reason: str | None = None
    flags: list[str] = Field(default_factory=list)
    status: Status = "needs_review"
    attempts: int = 0
    grounded: bool | None = None
    grounded_first_try: bool | None = None
    top_cosine: float | None = None
    model: str | None = None
    error: str | None = None
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    review: ReviewInfo | None = None


def missing_answer(
    clause: ClauseType, error: str, usage: dict[str, Any] | None = None
) -> dict[str, Any]:
    u = usage or {}
    return ClauseAnswer(
        clause=clause.key,
        label=clause.label,
        present=None,
        flags=["missing"],
        status="missing",
        confidence=0.0,
        confidence_level="low",
        error=error,
        attempts=int(u.get("calls", 0)),
        cost_usd=float(u.get("cost_usd", 0.0)),
        prompt_tokens=int(u.get("prompt_tokens", 0)),
        completion_tokens=int(u.get("completion_tokens", 0)),
        latency_ms=float(u.get("latency_ms", 0.0)),
    ).model_dump()


class EditError(ValueError):
    """A reviewer edit that cannot be applied (message is shown to the reviewer)."""


def apply_decision(
    answer: dict[str, Any],
    decision: dict[str, Any],
    checker: GroundingChecker,
    page_at: Any,
) -> dict[str, Any]:
    """Apply a reviewer decision to an answer. Used by the graph and by the API (same code,
    so the DB row and the resumed graph agree)."""
    a = dict(answer)
    action = decision["action"]
    a["review"] = ReviewInfo(
        action=action, reviewer=decision["reviewer"], at=decision["at"]
    ).model_dump()
    a["status"] = "reviewed"
    a["confidence"] = 1.0
    a["confidence_level"] = "high"
    if action == "reject":
        a.update(present=False, quote=None, start_char=None, end_char=None, page=None)
        a["normalized_value"] = None
    elif action == "edit":
        present = decision.get("present")
        if present is None:
            present = bool(a.get("present"))
        quote = decision.get("quote")
        if not present:
            a.update(present=False, quote=None, start_char=None, end_char=None, page=None)
            a["normalized_value"] = None
        else:
            if quote:
                g = checker.locate(quote)
                if not g.passed or g.start is None:
                    raise EditError("The edited quote was not found in the contract text.")
                a.update(quote=checker.text[g.start : g.end], start_char=g.start, end_char=g.end)
                a["page"] = page_at(g.start)
                a["grounded"] = True
            elif not a.get("quote"):
                raise EditError("A present clause needs a quote from the contract.")
            a["present"] = True
            if "normalized_value" in decision:
                a["normalized_value"] = decision.get("normalized_value") or None
    return a
