"""Confidence = the model's own score, adjusted by rules. Low confidence -> review queue.

Hard flags (any one sends the clause to review):
- ungrounded_quote: the quote failed the grounding check even after the retry
- needed_retry: the first answer failed the check
- low_model_confidence: the model's own score is below MIN
- weak_retrieval: the clause is "present" but the best retrieved excerpt is a weak match
- value_not_normalized: a value clause is present but its value could not be normalized
- conflict:<clause>: the same passage was given for an unrelated clause type
- missing: not processed (cost/time/call cap or model error)
- verifier_rejected: (approach C) the second-opinion model says the passage does not
  establish the clause; the answer becomes "not present" and a person checks it
Soft flags (lower the score, no review on their own):
- quote_outside_excerpt: the quote is in the contract but not in the cited excerpt
- relative_expiration, verify_skipped
"""

from __future__ import annotations

from dataclasses import dataclass

HARD_FLAGS = (
    "ungrounded_quote",
    "needed_retry",
    "low_model_confidence",
    "weak_retrieval",
    "value_not_normalized",
    "conflict",
    "missing",
    "verifier_rejected",
)


@dataclass(frozen=True)
class ConfidenceRules:
    min_model_confidence: float = 0.6
    high_model_confidence: float = 0.85
    weak_retrieval_cosine: float = 0.20


def is_hard(flag: str) -> bool:
    return flag.split(":", 1)[0] in HARD_FLAGS


def score(
    *,
    model_confidence: float,
    present: bool,
    grounded: bool | None,
    attempts: int,
    top_cosine: float | None,
    needs_value: bool,
    has_value: bool,
    quote_in_window: bool | None,
    rules: ConfidenceRules,
) -> tuple[float, list[str]]:
    flags: list[str] = []
    conf = model_confidence
    if attempts > 1:
        flags.append("needed_retry")
        conf *= 0.8
    if present and grounded is False:
        flags.append("ungrounded_quote")
        conf = min(conf, 0.2)
    if model_confidence < rules.min_model_confidence:
        flags.append("low_model_confidence")
    if present and top_cosine is not None and top_cosine < rules.weak_retrieval_cosine:
        flags.append("weak_retrieval")
        conf *= 0.7
    if present and needs_value and not has_value:
        flags.append("value_not_normalized")
        conf *= 0.8
    if present and quote_in_window is False:
        flags.append("quote_outside_excerpt")
        conf *= 0.9
    return round(conf, 4), flags


def level(conf: float, flags: list[str], rules: ConfidenceRules) -> str:
    if any(is_hard(f) for f in flags):
        return "low"
    return "high" if conf >= rules.high_model_confidence else "medium"


# Clause pairs that legitimately share one passage in CUAD (e.g. a liability cap and its
# carve-outs are usually one sentence). Same passage for any other pair is a conflict.
COMPATIBLE_PAIRS = {
    frozenset(p)
    for p in (
        ("cap_on_liability", "uncapped_liability"),
        ("change_of_control", "anti_assignment"),
        ("expiration_date", "renewal_term"),
        ("non_compete", "exclusivity"),
        ("termination_for_convenience", "expiration_date"),
        ("termination_for_convenience", "renewal_term"),
    )
}


def overlap_ratio(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    return inter / min(a[1] - a[0], b[1] - b[0])


def find_conflicts(
    spans: dict[str, tuple[int, int]], min_overlap: float = 0.8
) -> dict[str, set[str]]:
    """clause -> other clauses whose quote is (nearly) the same passage, for unrelated types."""
    out: dict[str, set[str]] = {}
    keys = sorted(spans)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if frozenset((a, b)) in COMPATIBLE_PAIRS:
                continue
            if overlap_ratio(spans[a], spans[b]) >= min_overlap:
                out.setdefault(a, set()).add(b)
                out.setdefault(b, set()).add(a)
    return out
