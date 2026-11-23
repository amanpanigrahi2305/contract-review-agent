"""Chunk stores with vector search: pgvector (product) and in-memory (evals, tests).

Both do exact cosine search over the chunks of one contract. A contract has at most a few
hundred chunks, so an ANN index (HNSW) would add recall risk with per-contract filtering
and no speed benefit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from app.ingest.chunking import Chunk
from app.store.models import ChunkRow


@dataclass(frozen=True)
class StoredChunk:
    idx: int
    start: int
    end: int
    text: str
    heading: str | None
    page_start: int
    page_end: int


class ChunkIndex(Protocol):
    def chunks(self) -> list[StoredChunk]: ...

    def vector_search(self, query_vec: Sequence[float], k: int) -> list[tuple[int, float]]:
        """Top-k (chunk idx, cosine similarity), best first."""
        ...


def _as_stored(c: Chunk) -> StoredChunk:
    return StoredChunk(c.idx, c.start, c.end, c.text, c.heading, c.page_start, c.page_end)


class InMemoryChunkIndex:
    def __init__(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk")
        self._chunks = [_as_stored(c) for c in chunks]
        m = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True) if len(m) else m
        self._m = m / np.where(norms == 0, 1, norms) if len(m) else m

    def chunks(self) -> list[StoredChunk]:
        return self._chunks

    def vector_search(self, query_vec: Sequence[float], k: int) -> list[tuple[int, float]]:
        if not self._chunks:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self._m @ q
        order = np.argsort(-sims, kind="stable")[:k]
        return [(self._chunks[i].idx, float(sims[i])) for i in order]


class PgChunkIndex:
    """Chunks of one contract in Postgres; vector search with pgvector's `<=>` (cosine)."""

    def __init__(self, session_factory: sessionmaker[Session], contract_id: str) -> None:
        self._sf = session_factory
        self._cid = contract_id
        self._cache: list[StoredChunk] | None = None

    def chunks(self) -> list[StoredChunk]:
        if self._cache is None:
            with self._sf() as s:
                rows = s.scalars(
                    select(ChunkRow).where(ChunkRow.contract_id == self._cid).order_by(ChunkRow.idx)
                ).all()
                self._cache = [
                    StoredChunk(
                        r.idx, r.start_char, r.end_char, r.text, r.heading, r.page_start, r.page_end
                    )
                    for r in rows
                ]
        return self._cache

    def vector_search(self, query_vec: Sequence[float], k: int) -> list[tuple[int, float]]:
        vec = "[" + ",".join(f"{float(x):.7g}" for x in query_vec) + "]"
        sql = text(
            "SELECT idx, 1 - (embedding <=> CAST(:q AS vector)) AS sim FROM chunks "
            "WHERE contract_id = :cid AND embedding IS NOT NULL "
            "ORDER BY embedding <=> CAST(:q AS vector), idx LIMIT :k"
        )
        with self._sf() as s:
            rows = s.execute(sql, {"q": vec, "cid": self._cid, "k": k}).all()
        return [(int(r[0]), float(r[1])) for r in rows]
