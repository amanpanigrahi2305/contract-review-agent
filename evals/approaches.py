"""The approaches compared in the evals.

A  Baseline: the full contract (truncated if needed, recorded) in ONE call to the large
   model, all 10 clauses at once. Same grounding check (no retry), normalizers and
   confidence rules, so the comparison is about retrieval + per-clause extraction.
B  RAG: the product graph. Per-clause hybrid retrieval + the small model + grounding check
   with one retry.
C  B plus one change chosen after error analysis on the dev set (see evals/LEDGER.md).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from app.checks.confidence import level, score
from app.checks.grounding import GroundingChecker
from app.checks.normalizers import durations_in, normalize_value
from app.checks.schema import clamp_confidence, schema_problems
from app.clauses import CLAUSES, ClauseType
from app.config import Settings
from app.graph.answer import ClauseAnswer, missing_answer
from app.graph.deps import GraphDeps, Variant
from app.graph.memory import InMemorySink, InMemorySource
from app.graph.prompts import baseline_messages
from app.graph.runner import start_run
from app.graph.schemas import BaselineExtraction
from app.graph.workflow import build_graph, reconcile_answers
from app.ingest.text import Document, clean_text
from app.ingest.tokens import truncate_to_tokens
from app.llm.base import BudgetExceeded, CallMeta, ModelError
from app.llm.factory import Models
from evals.cuad import CuadContract


def contract_id(title: str) -> str:
    return hashlib.sha256(title.encode()).hexdigest()[:16]


@dataclass
class ContractRun:
    title: str
    answers: list[dict[str, Any]]
    cost_usd: float
    latency_ms: float
    stop_reason: str | None = None
    truncated: bool = False
    input_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def _value(clause: ClauseType, value: str | None, quote: str) -> tuple[str | None, list[str]]:
    if clause.value_kind == "none":
        return None, []
    v = normalize_value(clause.value_kind, value, quote)
    if v is None and clause.value_kind == "date":
        durs = durations_in(value or quote)
        if durs:
            return f"{durs[0][1]} after start", ["relative_expiration"]
    return v, []


def run_baseline(c: CuadContract, models: Models, settings: Settings, run_id: str) -> ContractRun:
    cid = contract_id(c.title)
    doc = Document(clean_text(c.text), "txt")
    text, truncated = truncate_to_tokens(doc.text, settings.baseline_max_input_tokens)
    t0 = time.perf_counter()
    try:
        res = models.chat_large.parse(
            messages=baseline_messages(text, truncated),
            schema=BaselineExtraction,
            meta=CallMeta(run_id, cid, "baseline"),
            max_output_tokens=4000,
            context={"text": text},
        )
    except (BudgetExceeded, ModelError) as e:
        reason = e.reason if isinstance(e, BudgetExceeded) else "model_error"
        return ContractRun(
            c.title,
            [missing_answer(cl, reason) for cl in CLAUSES],
            0.0,
            (time.perf_counter() - t0) * 1000,
            stop_reason=reason,
            truncated=truncated,
        )
    latency = (time.perf_counter() - t0) * 1000
    checker = GroundingChecker(doc.text)
    s = settings
    from app.checks.confidence import ConfidenceRules

    rules = ConfidenceRules(
        s.min_model_confidence, s.high_model_confidence, s.weak_retrieval_cosine
    )
    answers = []
    for cl in CLAUSES:
        f = getattr(res.parsed, cl.key)
        present = bool(f.present)
        grounded = start = end = None
        if present:
            ok = not schema_problems(True, f.quote, None, None)
            g = checker.locate(f.quote) if ok else None
            grounded = bool(g and g.passed)
            if g is not None and g.passed:
                start, end = g.start, g.end
        value, extra = _value(cl, f.normalized_value, f.quote) if present else (None, [])
        mc = clamp_confidence(f.confidence)
        conf, flags = score(
            model_confidence=mc,
            present=present,
            grounded=grounded,
            attempts=1,
            top_cosine=None,
            needs_value=cl.value_kind != "none",
            has_value=value is not None,
            quote_in_window=None,
            rules=rules,
        )
        flags += extra
        lvl = level(conf, flags, rules)
        answers.append(
            ClauseAnswer(
                clause=cl.key,
                label=cl.label,
                present=present,
                quote=(doc.text[start:end] if start is not None else f.quote) if present else None,
                start_char=start,
                end_char=end,
                page=1 if start is not None else None,
                normalized_value=value,
                confidence=conf,
                confidence_level=lvl,  # type: ignore[arg-type]
                model_confidence=mc,
                reason=f.reason,
                flags=flags,
                status="needs_review" if lvl == "low" else "auto_accepted",
                attempts=1,
                grounded=grounded,
                grounded_first_try=grounded,
                model=res.model,
            ).model_dump()
        )
    return ContractRun(
        c.title,
        reconcile_answers(answers, rules),
        res.cost_usd,
        latency,
        truncated=truncated,
        input_tokens=res.prompt_tokens,
        extra={"completion_tokens": res.completion_tokens},
    )


def run_graph(
    c: CuadContract, models: Models, settings: Settings, run_id: str, variant: Variant
) -> ContractRun:
    cid = contract_id(c.title)
    source = InMemorySource(models.embedder, settings)
    source.add(cid, Document(clean_text(c.text), "txt"))
    deps = GraphDeps(
        settings=settings,
        chat=models.chat_small,
        chat_large=models.chat_large,
        source=source,
        sink=InMemorySink(),
        variant=variant,
    )
    graph = build_graph(deps, InMemorySaver())
    out = start_run(graph, cid, run_id, f"{run_id}:{cid}")
    chat_cost = sum(float(a.get("cost_usd") or 0) for a in out.answers)
    return ContractRun(
        c.title,
        out.answers,
        chat_cost + source.embed_cost.get(cid, 0.0),
        out.latency_ms,
        stop_reason=out.stop_reason,
        input_tokens=sum(int(a.get("prompt_tokens") or 0) for a in out.answers),
        extra={"model_calls": deps.budget(run_id).calls},
    )


VARIANTS: dict[str, Variant] = {
    "B": Variant(name="B"),
    # C = B + one change: the large model gives a second opinion on every grounded
    # "present" answer (see evals/ERRORS.md and evals/LEDGER.md entry 4)
    "C": Variant(name="C", verify_with="large"),
}
