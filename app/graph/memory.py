"""In-memory ContractSource / ResultSink (evals and tests). Same retrieval code as the
product; vectors live in a numpy matrix instead of pgvector."""

from __future__ import annotations

import threading
from typing import Any

from app.config import Settings
from app.ingest.chunking import chunk_document
from app.ingest.text import Document
from app.llm.base import CallMeta, Embedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.index import InMemoryChunkIndex

EMBED_BATCH = 256


def embed_in_batches(
    embedder: Embedder, texts: list[str], meta: CallMeta
) -> tuple[list[list[float]], float]:
    """Vectors for all texts, and their cost in USD (tokens x price, cache hits included)."""
    out: list[list[float]] = []
    cost = 0.0
    for i in range(0, len(texts), EMBED_BATCH):
        res = embedder.embed(texts[i : i + EMBED_BATCH], meta=meta)
        out.extend(res.vectors)
        cost += res.cost_usd
    return out, cost


class InMemorySource:
    def __init__(self, embedder: Embedder, settings: Settings) -> None:
        self.embedder = embedder
        self.settings = settings
        self.docs: dict[str, Document] = {}
        self._retrievers: dict[str, HybridRetriever] = {}
        self._lock = threading.Lock()
        self.embed_cost: dict[str, float] = {}

    def add(self, contract_id: str, doc: Document) -> None:
        self.docs[contract_id] = doc

    def text(self, contract_id: str) -> str:
        return self.docs[contract_id].text

    def page_at(self, contract_id: str, offset: int) -> int:
        return self.docs[contract_id].page_at(offset)

    def ensure_indexed(self, contract_id: str, meta: CallMeta) -> int:
        with self._lock:
            if contract_id in self._retrievers:
                return len(self._retrievers[contract_id].index.chunks())
        s = self.settings
        chunks = chunk_document(self.docs[contract_id], s.chunk_tokens, s.chunk_overlap_tokens)
        vecs, cost = embed_in_batches(self.embedder, [c.text for c in chunks], meta)
        self.embed_cost[contract_id] = cost
        r = HybridRetriever(InMemoryChunkIndex(chunks, vecs), self.embedder, rrf_k=s.rrf_k)
        with self._lock:
            self._retrievers[contract_id] = r
        return len(chunks)

    def retriever(self, contract_id: str) -> HybridRetriever:
        return self._retrievers[contract_id]


class InMemorySink:
    def __init__(self) -> None:
        self.drafts: dict[str, list[dict[str, Any]]] = {}
        self.finals: dict[str, list[dict[str, Any]]] = {}
        self.stop_reasons: dict[str, str | None] = {}

    def save_draft(
        self, contract_id: str, run_id: str, answers: list[dict[str, Any]], stop_reason: str | None
    ) -> None:
        self.drafts[contract_id] = answers
        self.stop_reasons[contract_id] = stop_reason

    def save_final(
        self, contract_id: str, run_id: str, answers: list[dict[str, Any]], stop_reason: str | None
    ) -> None:
        self.finals[contract_id] = answers
        self.stop_reasons[contract_id] = stop_reason
