"""Hybrid search per clause: pgvector (or in-memory) cosine + BM25, merged with RRF."""

from __future__ import annotations

from dataclasses import dataclass

from app.llm.base import CallMeta, Embedder
from app.retrieval.bm25 import BM25Index
from app.retrieval.index import ChunkIndex, StoredChunk
from app.retrieval.rrf import rrf


@dataclass(frozen=True)
class Hit:
    chunk: StoredChunk
    rrf_score: float
    cosine: float | None
    bm25: float | None
    vec_rank: int | None
    bm25_rank: int | None


@dataclass(frozen=True)
class Window:
    """Contiguous text shown to the model: one or more merged, overlapping chunks."""

    id: int
    start: int
    end: int
    text: str
    heading: str | None
    page_start: int
    page_end: int
    best_cosine: float | None


class HybridRetriever:
    def __init__(
        self,
        index: ChunkIndex,
        embedder: Embedder,
        *,
        rrf_k: int = 60,
        candidates: int = 30,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidates = candidates
        self._bm25: BM25Index | None = None
        self._by_idx: dict[int, StoredChunk] = {}
        self._positions: list[int] = []
        self._query_vecs: dict[str, list[float]] = {}

    def _ensure_bm25(self) -> BM25Index:
        if self._bm25 is None:
            chunks = self.index.chunks()
            self._by_idx = {c.idx: c for c in chunks}
            self._positions = [c.idx for c in chunks]
            self._bm25 = BM25Index([c.text for c in chunks])
        return self._bm25

    def _query_vec(self, query: str, meta: CallMeta) -> list[float]:
        if query not in self._query_vecs:
            self._query_vecs[query] = self.embedder.embed([query], meta=meta).vectors[0]
        return self._query_vecs[query]

    def search(self, query: str, k: int, meta: CallMeta) -> list[Hit]:
        bm25 = self._ensure_bm25()
        if not self._by_idx:
            return []
        vec_hits = self.index.vector_search(self._query_vec(query, meta), self.candidates)
        bm_hits = [(self._positions[p], s) for p, s in bm25.search(query, self.candidates)]
        cos = {i: s for i, s in vec_hits}
        bms = {i: s for i, s in bm_hits}
        vrank = {i: r for r, (i, _) in enumerate(vec_hits, start=1)}
        brank = {i: r for r, (i, _) in enumerate(bm_hits, start=1)}
        fused = rrf([[i for i, _ in vec_hits], [i for i, _ in bm_hits]], k=self.rrf_k)
        return [
            Hit(self._by_idx[i], score, cos.get(i), bms.get(i), vrank.get(i), brank.get(i))
            for i, score in fused[:k]
        ]

    def neighbors(self, idxs: set[int]) -> set[int]:
        self._ensure_bm25()
        out = set(idxs)
        for i in idxs:
            out.update(j for j in (i - 1, i + 1) if j in self._by_idx)
        return out

    def windows(self, idxs: set[int], hits: list[Hit], full_text: str) -> list[Window]:
        """Merge selected chunks into contiguous windows (chunks overlap, so neighbours join)."""
        self._ensure_bm25()
        cos = {h.chunk.idx: h.cosine for h in hits}
        spans = sorted((self._by_idx[i] for i in idxs if i in self._by_idx), key=lambda c: c.start)
        merged: list[list[StoredChunk]] = []
        for c in spans:
            if merged and c.start <= merged[-1][-1].end + 2:
                merged[-1].append(c)
            else:
                merged.append([c])
        out: list[Window] = []
        for group in merged:
            s = group[0].start
            e = max(c.end for c in group)
            sims = [v for v in (cos.get(c.idx) for c in group) if v is not None]
            out.append(
                Window(
                    id=len(out) + 1,
                    start=s,
                    end=e,
                    text=full_text[s:e],
                    heading=group[0].heading,
                    page_start=group[0].page_start,
                    page_end=max(c.page_end for c in group),
                    best_cosine=max(sims) if sims else None,
                )
            )
        return out
