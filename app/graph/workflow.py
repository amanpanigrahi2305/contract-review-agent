"""The LangGraph workflow.

    ingest -> plan -> [clause x10, in parallel]
        clause:  retrieve -> extract -> check --pass--> finalize
                                          \\--fail, 1st try--> retry (more context) -> retrieve
                                          \\--fail, 2nd try--> finalize (ungrounded -> review)
    -> reconcile (conflicts, statuses) -> save_draft -> review (interrupt per low-confidence
       clause; a reviewer decision resumes the graph) -> save

State holds only JSON-like values, so any checkpointer (memory, Postgres) can store it.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import asdict
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer, Send, interrupt

from app.checks.confidence import ConfidenceRules, find_conflicts, level, score
from app.checks.normalizers import durations_in, normalize_value
from app.checks.schema import clamp_confidence, schema_problems
from app.clauses import CLAUSE_KEYS, CLAUSES_BY_KEY, NOT_THIS
from app.graph.answer import ClauseAnswer, apply_decision, missing_answer
from app.graph.deps import GraphDeps
from app.graph.prompts import FEEDBACK, extract_messages, verify_messages
from app.graph.schemas import ClauseExtraction, Verification
from app.llm.base import BudgetExceeded, CallMeta, ModelError
from app.runlog import step
from app.tracing import set_attrs

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 2
VERIFY_CONTEXT_CHARS = 600  # text shown around the passage to the verifier


class ContractState(TypedDict, total=False):
    contract_id: str
    run_id: str
    clauses: list[str]
    results: Annotated[list[dict[str, Any]], operator.add]
    final: list[dict[str, Any]]
    stop_reason: str | None
    status: str


class ClauseState(TypedDict, total=False):
    contract_id: str
    run_id: str
    clause: str
    attempt: int
    windows: list[dict[str, Any]]
    top_cosine: float | None
    extraction: dict[str, Any] | None
    model: str | None
    check: dict[str, Any] | None
    first_check_passed: bool | None
    verification: dict[str, Any] | None
    error: str | None
    usage: dict[str, float]
    results: Annotated[list[dict[str, Any]], operator.add]


class ClauseOutput(TypedDict):
    results: Annotated[list[dict[str, Any]], operator.add]


def _usage_add(u: dict[str, float] | None, **kv: float) -> dict[str, float]:
    out = dict(u or {})
    for k, v in kv.items():
        out[k] = out.get(k, 0.0) + v
    return out


def build_clause_graph(deps: GraphDeps):
    s = deps.settings
    v = deps.variant

    def retrieve(state: ClauseState) -> dict[str, Any]:
        cid, key = state["contract_id"], state["clause"]
        attempt = state.get("attempt", 1)
        clause = CLAUSES_BY_KEY[key]
        meta = CallMeta(state["run_id"], cid, "retrieve", key, attempt)
        with step(
            "retrieve",
            run_id=state["run_id"],
            contract_id=cid,
            clause=key,
            attempt=attempt,
            kind="RETRIEVER",
        ) as sp:
            r = deps.source.retriever(cid)
            k = (v.retrieval_k or s.retrieval_k) if attempt == 1 else (v.retry_k or s.retry_k)
            hits = r.search(v.query(clause), k, meta)
            idxs = {h.chunk.idx for h in hits}
            if attempt > 1:
                idxs = r.neighbors(idxs)
            windows = r.windows(idxs, hits, deps.source.text(cid))
            cos = [h.cosine for h in hits if h.cosine is not None]
            top = max(cos) if cos else None
            set_attrs(sp, n_hits=len(hits), n_windows=len(windows), top_cosine=top)
        return {"windows": [asdict(w) for w in windows], "top_cosine": top, "attempt": attempt}

    def extract(state: ClauseState) -> dict[str, Any]:
        cid, key, attempt = state["contract_id"], state["clause"], state.get("attempt", 1)
        clause = CLAUSES_BY_KEY[key]
        feedback = None
        prev = state.get("check")
        if attempt > 1 and prev:
            feedback = FEEDBACK.get(prev.get("reason", ""), "the quote failed the check.")
        messages = extract_messages(clause, state["windows"], feedback)
        meta = CallMeta(state["run_id"], cid, "extract", key, attempt)
        budget = deps.budget(state["run_id"])
        with step("extract", run_id=state["run_id"], contract_id=cid, clause=key, attempt=attempt):
            try:
                budget.reserve()
                res = deps.chat.parse(
                    messages=messages,
                    schema=ClauseExtraction,
                    meta=meta,
                    max_output_tokens=600,
                    context={"clause": key, "windows": state["windows"], "attempt": attempt},
                )
            except BudgetExceeded as e:
                return {"extraction": None, "error": e.reason}
            except ModelError as e:
                log.warning("model error on %s/%s: %s", cid, key, e)
                return {"extraction": None, "error": "model_error"}
        budget.record(res.cost_usd)
        usage = _usage_add(
            state.get("usage"),
            calls=1,
            cost_usd=res.cost_usd,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            latency_ms=res.latency_ms,
        )
        return {"extraction": res.parsed.model_dump(), "model": res.model, "usage": usage}

    def route_after_extract(state: ClauseState) -> str:
        return "check" if state.get("extraction") is not None else "finalize"

    def check(state: ClauseState) -> dict[str, Any]:
        ex = state["extraction"] or {}
        attempt = state.get("attempt", 1)
        with step(
            "check",
            run_id=state["run_id"],
            contract_id=state["contract_id"],
            clause=state["clause"],
            attempt=attempt,
        ) as sp:
            if not ex.get("present"):
                result: dict[str, Any] = {"passed": True, "reason": "absent"}
            else:
                windows = {w["id"]: w for w in state.get("windows", [])}
                problems = schema_problems(True, ex["quote"], ex.get("excerpt_id"), set(windows))
                if problems:
                    result = {"passed": False, "reason": problems[0], "problems": problems}
                else:
                    w = windows.get(ex.get("excerpt_id") or -1)
                    span_win = (w["start"], w["end"]) if w else None
                    g = deps.checker(state["contract_id"]).locate(ex["quote"], span_win)
                    result = {
                        "passed": g.passed,
                        "reason": g.reason,
                        "start": g.start,
                        "end": g.end,
                        "in_window": g.in_window,
                    }
            set_attrs(sp, passed=result["passed"], reason=result["reason"])
        first = state.get("first_check_passed")
        if attempt == 1:
            first = bool(result["passed"]) if ex.get("present") else None
        return {"check": result, "first_check_passed": first}

    def route_after_check(state: ClauseState) -> str:
        chk = state.get("check") or {}
        if chk.get("passed"):
            present = bool((state.get("extraction") or {}).get("present"))
            return "verify" if present and v.verify_with else "finalize"
        return "retry" if state.get("attempt", 1) < MAX_ATTEMPTS else "finalize"

    def retry(state: ClauseState) -> dict[str, Any]:
        return {"attempt": state.get("attempt", 1) + 1}

    def verify(state: ClauseState) -> dict[str, Any]:
        """Approach C: an independent second opinion on a grounded "present" answer."""
        cid, key = state["contract_id"], state["clause"]
        clause = CLAUSES_BY_KEY[key]
        chk = state.get("check") or {}
        start, end = int(chk["start"]), int(chk["end"])
        text = deps.source.text(cid)
        messages = verify_messages(
            clause,
            NOT_THIS[key],
            text[max(0, start - VERIFY_CONTEXT_CHARS) : start],
            text[start:end],
            text[end : end + VERIFY_CONTEXT_CHARS],
        )
        model = deps.chat_large if v.verify_with == "large" and deps.chat_large else deps.chat
        budget = deps.budget(state["run_id"])
        meta = CallMeta(state["run_id"], cid, "verify", key, state.get("attempt", 1))
        with step("verify", run_id=state["run_id"], contract_id=cid, clause=key):
            try:
                budget.reserve()
                res = model.parse(
                    messages=messages,
                    schema=Verification,
                    meta=meta,
                    max_output_tokens=300,
                    context={"clause": key, "quote": text[start:end]},
                )
            except BudgetExceeded as e:
                return {"verification": {"error": e.reason}}
            except ModelError:
                return {"verification": {"error": "model_error"}}
        budget.record(res.cost_usd)
        usage = _usage_add(
            state.get("usage"),
            calls=1,
            cost_usd=res.cost_usd,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            latency_ms=res.latency_ms,
        )
        return {"verification": {**res.parsed.model_dump(), "model": res.model}, "usage": usage}

    def finalize(state: ClauseState) -> dict[str, Any]:
        cid, key = state["contract_id"], state["clause"]
        clause = CLAUSES_BY_KEY[key]
        ex = state.get("extraction")
        usage = state.get("usage") or {}
        if ex is None:
            return {"results": [missing_answer(clause, state.get("error") or "error", usage)]}
        chk = state.get("check") or {}
        present = bool(ex["present"])
        grounded = bool(chk.get("passed")) if present else None
        start = chk.get("start") if grounded else None
        end = chk.get("end") if grounded else None
        quote = ex["quote"] if present else None
        if grounded and start is not None and end is not None:
            quote = deps.source.text(cid)[start:end]  # cite the document's own text
        value = None
        extra_flags: list[str] = []
        if present and clause.value_kind != "none":
            value = normalize_value(clause.value_kind, ex.get("normalized_value"), ex["quote"])
            if value is None and clause.value_kind == "date":
                durs = durations_in(ex.get("normalized_value") or ex["quote"])
                if durs:
                    value = f"{durs[0][1]} after start"
                    extra_flags.append("relative_expiration")
        model_conf = clamp_confidence(ex.get("confidence", 0.0))
        conf, flags = score(
            model_confidence=model_conf,
            present=present,
            grounded=grounded,
            attempts=int(state.get("attempt", 1)),
            top_cosine=state.get("top_cosine"),
            needs_value=clause.value_kind != "none",
            has_value=value is not None,
            quote_in_window=chk.get("in_window") if grounded else None,
            rules=deps.rules,
        )
        flags += extra_flags
        if present and not grounded:
            flags.append(f"check:{chk.get('reason')}")
        reason = ex.get("reason")
        ver = state.get("verification")
        if ver and ver.get("error"):
            flags.append("verify_skipped")
        elif ver and ver.get("establishes_clause") is False:
            # The verifier says the passage is a look-alike: report "not present", keep the
            # candidate passage for the reviewer, and send it to the review queue.
            present = False
            value = None
            flags.append("verifier_rejected")
            conf = round(min(conf, 1.0 - clamp_confidence(ver.get("confidence", 0.5))), 4)
            reason = f"{reason} | Verifier: {ver.get('reason')}"
        lvl = level(conf, flags, deps.rules)
        answer = ClauseAnswer(
            clause=key,
            label=clause.label,
            present=present,
            quote=quote,
            start_char=start,
            end_char=end,
            page=deps.source.page_at(cid, start) if start is not None else None,
            normalized_value=value,
            confidence=conf,
            confidence_level=lvl,  # type: ignore[arg-type]
            model_confidence=model_conf,
            reason=reason,
            flags=flags,
            status="needs_review" if lvl == "low" else "auto_accepted",
            attempts=int(state.get("attempt", 1)),
            grounded=grounded,
            grounded_first_try=state.get("first_check_passed"),
            top_cosine=state.get("top_cosine"),
            model=state.get("model"),
            cost_usd=float(usage.get("cost_usd", 0.0)),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=float(usage.get("latency_ms", 0.0)),
        )
        return {"results": [answer.model_dump()]}

    g = StateGraph(ClauseState, output_schema=ClauseOutput)
    g.add_node("retrieve", retrieve)
    g.add_node("extract", extract)
    g.add_node("check", check)
    g.add_node("retry", retry)
    g.add_node("verify", verify)
    g.add_node("finalize", finalize)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "extract")
    g.add_conditional_edges("extract", route_after_extract, ["check", "finalize"])
    g.add_conditional_edges("check", route_after_check, ["finalize", "retry", "verify"])
    g.add_edge("retry", "retrieve")
    g.add_edge("verify", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


def reconcile_answers(
    answers: list[dict[str, Any]], rules: ConfidenceRules
) -> list[dict[str, Any]]:
    """Order by clause, flag conflicting passages, set the review status."""
    by_key = {a["clause"]: dict(a) for a in answers}
    spans = {
        k: (a["start_char"], a["end_char"])
        for k, a in by_key.items()
        if a.get("present") and a.get("start_char") is not None
    }
    for k, others in find_conflicts(spans).items():
        a = by_key[k]
        a["flags"] = [*a["flags"], *(f"conflict:{o}" for o in sorted(others))]
        a["confidence"] = round(a["confidence"] * 0.7, 4)
    for a in by_key.values():
        if a["status"] in ("missing", "reviewed"):
            continue
        a["confidence_level"] = level(a["confidence"], a["flags"], rules)
        a["status"] = "needs_review" if a["confidence_level"] == "low" else "auto_accepted"
    return [by_key[k] for k in CLAUSE_KEYS if k in by_key]


def build_graph(deps: GraphDeps, checkpointer: Checkpointer = None):
    clause_graph = build_clause_graph(deps)

    def ingest(state: ContractState) -> dict[str, Any]:
        cid = state["contract_id"]
        with step("ingest", run_id=state["run_id"], contract_id=cid) as sp:
            try:
                n = deps.source.ensure_indexed(cid, CallMeta(state["run_id"], cid, "ingest"))
            except BudgetExceeded as e:
                return {"stop_reason": e.reason}
            set_attrs(sp, n_chunks=n)
        return {}

    def plan(state: ContractState) -> dict[str, Any]:
        out: dict[str, Any] = {"clauses": list(CLAUSE_KEYS), "status": "extracting"}
        if state.get("stop_reason"):
            reason = state["stop_reason"] or "stopped"
            out["results"] = [missing_answer(CLAUSES_BY_KEY[k], reason) for k in CLAUSE_KEYS]
        return out

    def fan_out(state: ContractState) -> list[Send] | str:
        if state.get("stop_reason"):
            return "reconcile"
        return [
            Send(
                "clause",
                {"contract_id": state["contract_id"], "run_id": state["run_id"], "clause": k},
            )
            for k in state["clauses"]
        ]

    def reconcile(state: ContractState) -> dict[str, Any]:
        final = reconcile_answers(state.get("results", []), deps.rules)
        stop = state.get("stop_reason")
        if stop is None:
            errors = [a["error"] for a in final if a.get("error")]
            stop = errors[0] if errors else None
        return {"final": final, "stop_reason": stop}

    def save_draft(state: ContractState) -> dict[str, Any]:
        deps.sink.save_draft(
            state["contract_id"], state["run_id"], state["final"], state.get("stop_reason")
        )
        return {"status": "awaiting_review"}

    def review(state: ContractState) -> dict[str, Any]:
        final = state["final"]
        pending = [a["clause"] for a in final if a["status"] in ("needs_review", "missing")]
        if not pending:
            return {}
        decisions: dict[str, dict[str, Any]] = {}
        # One interrupt per pending clause, in any order: on resume, LangGraph replays the
        # earlier interrupt() calls with their stored decisions, so this loop is deterministic.
        while len(decisions) < len(pending):
            remaining = [c for c in pending if c not in decisions]
            d = interrupt({"contract_id": state["contract_id"], "pending": remaining})
            if isinstance(d, dict) and d.get("clause") in remaining:
                decisions[d["clause"]] = d
        cid = state["contract_id"]
        checker = deps.checker(cid)
        out = []
        for a in final:
            if a["clause"] in decisions:
                a = apply_decision(
                    a, decisions[a["clause"]], checker, lambda o: deps.source.page_at(cid, o)
                )
            out.append(a)
        return {"final": out}

    def save(state: ContractState) -> dict[str, Any]:
        deps.sink.save_final(
            state["contract_id"], state["run_id"], state["final"], state.get("stop_reason")
        )
        return {"status": "done"}

    g = StateGraph(ContractState)
    g.add_node("ingest", ingest)
    g.add_node("plan", plan)
    g.add_node("clause", clause_graph)
    g.add_node("reconcile", reconcile)
    g.add_node("save_draft", save_draft)
    g.add_node("review", review)
    g.add_node("save", save)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "plan")
    g.add_conditional_edges("plan", fan_out, ["clause", "reconcile"])
    g.add_edge("clause", "reconcile")
    g.add_edge("reconcile", "save_draft")
    g.add_edge("save_draft", "review")
    g.add_edge("review", "save")
    g.add_edge("save", END)
    return g.compile(checkpointer=checkpointer)
