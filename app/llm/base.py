"""Model interfaces. The graph only talks to these, so the fake and OpenAI models swap freely."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel


@dataclass
class CallMeta:
    """Who is calling: written to the run log and the trace for every model call."""

    run_id: str = ""
    contract_id: str = ""
    step: str = ""
    clause: str | None = None
    attempt: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResult[T: BaseModel]:
    parsed: T
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float  # tokens x price, also for cache hits (what the call costs)
    spent_usd: float  # what was actually billed now (0 for cache hits and the fake model)
    latency_ms: float
    cached: bool = False


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    model: str
    tokens: int
    cost_usd: float
    spent_usd: float
    latency_ms: float
    cached: bool = False


class ChatModel(Protocol):
    name: str

    def parse[T: BaseModel](
        self,
        *,
        messages: list[dict[str, str]],
        schema: type[T],
        meta: CallMeta,
        max_output_tokens: int = 800,
        context: dict[str, Any] | None = None,
    ) -> ChatResult[T]:
        """Return a structured answer that validates against `schema`.

        `context` carries non-prompt hints (clause key, excerpts) that only the fake model
        reads; real models see the messages only.
        """
        ...


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str], *, meta: CallMeta) -> EmbedResult: ...


class ModelError(RuntimeError):
    """A model call failed after retries."""


class BudgetExceeded(RuntimeError):
    """A per-contract or global spend/time/call limit was reached."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
