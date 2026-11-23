"""Fake models: no network, no tokens, deterministic.

- FakeEmbedder: feature-hashing vectors (word unigrams + bigrams), L2-normalized.
- FakeChatModel: returns scripted answers (tests) or keyword-heuristic answers (demo,
  fake eval runs, load test).
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from app.llm.base import CallMeta, ChatResult, EmbedResult
from app.retrieval.bm25 import tokenize

FAKE_CHAT = "fake-chat"
FAKE_EMBED = "fake-embed"


class FakeEmbedder:
    name = FAKE_EMBED

    def __init__(self, dim: int = 1536) -> None:
        self.dim = dim
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]
        counts: dict[str, int] = {}
        for f in feats:
            counts[f] = counts.get(f, 0) + 1
        for f, n in counts.items():
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            v[h % self.dim] += sign * (1.0 + math.log(n))
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed(self, texts: Sequence[str], *, meta: CallMeta) -> EmbedResult:
        self.calls += 1
        t0 = time.perf_counter()
        vecs = [self._vec(t) for t in texts]
        return EmbedResult(
            vectors=vecs,
            model=self.name,
            tokens=sum(len(t) // 4 for t in texts),
            cost_usd=0.0,
            spent_usd=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


# Script: given (schema, context, call number) return the answer as a dict or a model.
Script = Callable[[type[BaseModel], dict[str, Any], int], BaseModel | dict[str, Any]]


class FakeChatModel:
    """A chat model that never calls a network.

    With `script`, answers come from the script (tests choose exact outputs, including bad
    ones). Without it, `heuristic_answer` finds clauses by keywords.
    """

    def __init__(self, script: Script | None = None, name: str = FAKE_CHAT) -> None:
        self.name = name
        self.script = script
        self.calls: list[dict[str, Any]] = []

    def parse[T: BaseModel](
        self,
        *,
        messages: list[dict[str, str]],
        schema: type[T],
        meta: CallMeta,
        max_output_tokens: int = 800,
        context: dict[str, Any] | None = None,
    ) -> ChatResult[T]:
        ctx = context or {}
        self.calls.append({"meta": meta, "context": ctx, "messages": messages})
        t0 = time.perf_counter()
        if self.script is not None:
            raw = self.script(schema, ctx, len(self.calls))
        else:
            from app.llm.heuristics import heuristic_answer

            raw = heuristic_answer(schema, ctx)
        parsed = raw if isinstance(raw, schema) else schema.model_validate(raw)
        prompt_tokens = sum(len(m["content"]) for m in messages) // 4
        return ChatResult(
            parsed=parsed,
            model=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(parsed.model_dump_json()) // 4,
            cost_usd=0.0,
            spent_usd=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
