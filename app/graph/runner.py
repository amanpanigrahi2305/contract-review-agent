"""Start, resume and continue graph runs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from app.tracing import set_attrs, span


@dataclass
class RunOutcome:
    answers: list[dict[str, Any]]
    waiting_review: bool
    pending: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    latency_ms: float = 0.0


def graph_config(thread_id: str, max_concurrency: int = 10) -> RunnableConfig:
    return {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": max_concurrency,
        "recursion_limit": 80,
    }


def _outcome(graph: Any, config: RunnableConfig, t0: float) -> RunOutcome:
    snap = graph.get_state(config)
    pending: list[str] = []
    for task in snap.tasks:
        for intr in getattr(task, "interrupts", ()) or ():
            value = getattr(intr, "value", None)
            if isinstance(value, dict):
                pending = list(value.get("pending", []))
    return RunOutcome(
        answers=list(snap.values.get("final", [])),
        waiting_review=bool(snap.next),
        pending=pending,
        stop_reason=snap.values.get("stop_reason"),
        latency_ms=(time.perf_counter() - t0) * 1000,
    )


def start_run(graph: Any, contract_id: str, run_id: str, thread_id: str) -> RunOutcome:
    config = graph_config(thread_id)
    t0 = time.perf_counter()
    with span("contract_run", "AGENT", contract_id=contract_id, run_id=run_id) as sp:
        graph.invoke({"contract_id": contract_id, "run_id": run_id}, config, durability="sync")
        out = _outcome(graph, config, t0)
        set_attrs(sp, waiting_review=out.waiting_review, stop_reason=out.stop_reason)
    return out


def continue_run(graph: Any, thread_id: str) -> RunOutcome:
    """Continue an interrupted or crashed run from its last checkpoint (after a restart)."""
    config = graph_config(thread_id)
    t0 = time.perf_counter()
    snap = graph.get_state(config)
    if snap.next and not any(getattr(t, "interrupts", ()) for t in snap.tasks):
        graph.invoke(None, config, durability="sync")
    return _outcome(graph, config, t0)


def resume_with_decision(graph: Any, thread_id: str, decision: dict[str, Any]) -> RunOutcome:
    config = graph_config(thread_id)
    t0 = time.perf_counter()
    with span(
        "review_resume", "CHAIN", clause=decision.get("clause"), action=decision.get("action")
    ):
        graph.invoke(Command(resume=decision), config, durability="sync")
    return _outcome(graph, config, t0)


def has_checkpoint(graph: Any, thread_id: str) -> bool:
    snap = graph.get_state(graph_config(thread_id))
    return bool(snap.values)
