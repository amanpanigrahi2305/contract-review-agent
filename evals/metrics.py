"""Eval metrics. All rules are listed in the README.

Detection:  per (contract, clause) pair, "present" vs the CUAD lawyer labels.
            precision, recall, F1 (micro over pairs).
Span:       a predicted quote is correct if its token Jaccard with ANY labeled span of
            that clause is >= 0.5 (tokens: lowercase words/numbers, as sets).
            span precision = correct quotes / predicted present
            span recall    = correct quotes / labeled present;  span F1 from those.
Value:      Governing Law and Expiration Date, against the lawyers' normalized answers in
            master_clauses.csv; only contracts whose answer is a full value count.
Grounding:  share of predicted quotes that passed the grounding check on the first try.
Review:     share of clauses sent to human review; auto-accepted precision = detection
            precision on the clauses NOT sent to review.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

SPAN_JACCARD = 0.5
_TOK = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> set[str]:
    return set(_TOK.findall(text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def best_jaccard(pred: str, gold_spans: Sequence[str]) -> float:
    return max((jaccard(pred, g) for g in gold_spans), default=0.0)


def prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = (
        2 * p * r / (p + r)
        if p is not None and r is not None and p + r
        else (0.0 if p is not None and r is not None else None)
    )
    return p, r, f


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation percentile (q in 0..100)."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


@dataclass
class Item:
    """One (contract, clause) prediction compared with the labels."""

    contract: str
    clause: str
    gold_present: bool
    pred_present: bool
    gold_spans: list[str] = field(default_factory=list)
    pred_quote: str | None = None
    reviewed: bool = False  # sent to human review (needs_review or missing)
    grounded_first_try: bool | None = None
    value_gold: str | None = None  # comparable gold value, None if not evaluable
    value_gold_set: list[str] | None = None  # several acceptable values (governing law)
    value_pred: str | None = None

    @property
    def jaccard(self) -> float:
        if not self.pred_present or not self.pred_quote:
            return 0.0
        return best_jaccard(self.pred_quote, self.gold_spans)

    @property
    def span_ok(self) -> bool:
        return self.pred_present and self.gold_present and self.jaccard >= SPAN_JACCARD

    @property
    def value_evaluable(self) -> bool:
        return bool(self.value_gold_set) or self.value_gold is not None

    @property
    def value_ok(self) -> bool:
        if self.value_gold_set:
            return self.value_pred in self.value_gold_set
        return self.value_gold is not None and self.value_pred == self.value_gold


def summarize(items: Iterable[Item]) -> dict[str, Any]:
    items = list(items)
    tp = sum(i.pred_present and i.gold_present for i in items)
    fp = sum(i.pred_present and not i.gold_present for i in items)
    fn = sum(not i.pred_present and i.gold_present for i in items)
    tn = sum(not i.pred_present and not i.gold_present for i in items)
    p, r, f = prf(tp, fp, fn)
    span_ok = sum(i.span_ok for i in items)
    n_pred, n_gold = tp + fp, tp + fn
    sp = span_ok / n_pred if n_pred else None
    sr = span_ok / n_gold if n_gold else None
    sf = (
        2 * sp * sr / (sp + sr)
        if sp and sr
        else (0.0 if sp is not None and sr is not None else None)
    )
    grounded = [
        i.grounded_first_try for i in items if i.pred_present and i.grounded_first_try is not None
    ]
    auto = [i for i in items if not i.reviewed]
    a_tp = sum(i.pred_present and i.gold_present for i in auto)
    a_fp = sum(i.pred_present and not i.gold_present for i in auto)
    value_items = [i for i in items if i.value_evaluable]
    return {
        "n": len(items),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": p,
        "recall": r,
        "f1": f,
        "span_precision": sp,
        "span_recall": sr,
        "span_f1": sf,
        "grounded_first_try": sum(grounded) / len(grounded) if grounded else None,
        "n_quotes": len(grounded),
        "review_rate": sum(i.reviewed for i in items) / len(items) if items else None,
        "auto_accepted": len(auto),
        "auto_precision": a_tp / (a_tp + a_fp) if a_tp + a_fp else None,
        "auto_accuracy": sum(i.pred_present == i.gold_present for i in auto) / len(auto)
        if auto
        else None,
        "value_n": len(value_items),
        "value_accuracy": sum(i.value_ok for i in value_items) / len(value_items)
        if value_items
        else None,
    }


def compute(items: Sequence[Item], clause_keys: Sequence[str]) -> dict[str, Any]:
    return {
        "overall": summarize(items),
        "per_clause": {k: summarize(i for i in items if i.clause == k) for k in clause_keys},
    }
