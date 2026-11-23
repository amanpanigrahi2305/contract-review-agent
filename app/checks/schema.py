"""Schema check on a model extraction, before grounding."""

from __future__ import annotations

from app.checks.grounding import normalize_ws

MIN_QUOTE_CHARS = 12


def schema_problems(
    present: bool, quote: str, excerpt_id: int | None, window_ids: set[int] | None
) -> list[str]:
    """Hard problems that reject the answer (it is retried, like a grounding failure)."""
    problems: list[str] = []
    if present:
        q = normalize_ws(quote)
        if not q:
            problems.append("missing_quote")
        elif len(q) < MIN_QUOTE_CHARS:
            problems.append("quote_too_short")
        if window_ids is not None and excerpt_id is not None and excerpt_id not in window_ids:
            problems.append("unknown_excerpt_id")
    return problems


def clamp_confidence(x: float) -> float:
    if x != x:  # NaN
        return 0.0
    return min(1.0, max(0.0, float(x)))
