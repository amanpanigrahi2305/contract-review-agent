"""What the graph needs from the outside world, as small interfaces."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.checks.confidence import ConfidenceRules
from app.checks.grounding import GroundingChecker
from app.clauses import ClauseType
from app.config import Settings
from app.graph.budget import RunBudget
from app.llm.base import CallMeta, ChatModel
from app.retrieval.hybrid import HybridRetriever


class ContractSource(Protocol):
    def text(self, contract_id: str) -> str: ...

    def page_at(self, contract_id: str, offset: int) -> int: ...

    def ensure_indexed(self, contract_id: str, meta: CallMeta) -> int:
        """Chunk and embed the contract if not done yet. Returns the number of chunks."""
        ...

    def retriever(self, contract_id: str) -> HybridRetriever: ...


class ResultSink(Protocol):
    def save_draft(
        self, contract_id: str, run_id: str, answers: list[dict[str, Any]], stop_reason: str | None
    ) -> None:
        """Provisional results, before human review (review items are created here)."""
        ...

    def save_final(
        self, contract_id: str, run_id: str, answers: list[dict[str, Any]], stop_reason: str | None
    ) -> None: ...


@dataclass(frozen=True)
class Variant:
    """Knobs that differ between approaches B and C (one change for C)."""

    name: str = "B"
    query: Callable[[ClauseType], str] = lambda c: c.query
    retrieval_k: int | None = None  # None -> settings.retrieval_k
    retry_k: int | None = None
    # C: a second opinion on every grounded "present" answer ("large" = CHAT_MODEL_LARGE)
    verify_with: str | None = None


@dataclass
class GraphDeps:
    settings: Settings
    chat: ChatModel
    source: ContractSource
    sink: ResultSink
    chat_large: ChatModel | None = None
    variant: Variant = field(default_factory=Variant)
    budgets: dict[str, RunBudget] = field(default_factory=dict)
    _checkers: dict[str, GroundingChecker] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def rules(self) -> ConfidenceRules:
        s = self.settings
        return ConfidenceRules(
            min_model_confidence=s.min_model_confidence,
            high_model_confidence=s.high_model_confidence,
            weak_retrieval_cosine=s.weak_retrieval_cosine,
        )

    def checker(self, contract_id: str) -> GroundingChecker:
        with self._lock:
            if contract_id not in self._checkers:
                self._checkers[contract_id] = GroundingChecker(self.source.text(contract_id))
            return self._checkers[contract_id]

    def budget(self, run_id: str) -> RunBudget:
        with self._lock:
            if run_id not in self.budgets:
                s = self.settings
                self.budgets[run_id] = RunBudget(
                    s.max_model_calls_per_contract, s.contract_timeout_s, s.contract_cost_cap_usd
                )
            return self.budgets[run_id]
