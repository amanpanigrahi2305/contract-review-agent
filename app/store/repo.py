"""DB-backed ContractSource / ResultSink for the product, plus queries for the API."""

from __future__ import annotations

import threading
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.graph.memory import embed_in_batches
from app.ingest.chunking import Chunk, chunk_document
from app.ingest.text import Document
from app.llm.base import CallMeta, Embedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.index import InMemoryChunkIndex, PgChunkIndex
from app.store.models import ChunkRow, ClauseResultRow, Contract, ReviewItem, utcnow

RESULT_FIELDS = (
    "present",
    "quote",
    "start_char",
    "end_char",
    "page",
    "normalized_value",
    "confidence",
    "confidence_level",
    "reason",
    "status",
    "flags",
    "attempts",
    "grounded",
    "grounded_first_try",
    "model",
)


def row_to_answer(r: ClauseResultRow) -> dict[str, Any]:
    d: dict[str, Any] = {"clause": r.clause, "label": r.label}
    for f in RESULT_FIELDS:
        d[f] = getattr(r, f)
    return d


class DbSource:
    def __init__(self, sf: sessionmaker[Session], embedder: Embedder, settings: Settings) -> None:
        self.sf = sf
        self.embedder = embedder
        self.settings = settings
        self._docs: dict[str, Document] = {}
        self._lock = threading.RLock()
        self._retrievers: dict[str, HybridRetriever] = {}
        self.embed_cost: dict[str, float] = {}

    def _doc(self, contract_id: str) -> Document:
        with self._lock:
            if contract_id in self._docs:
                return self._docs[contract_id]
        with self.sf() as s:
            c = s.get(Contract, contract_id)
            if c is None:
                raise KeyError(contract_id)
            doc = Document.from_page_map(c.text, c.source_type, c.page_map)  # type: ignore[arg-type]
        with self._lock:
            self._docs[contract_id] = doc
        return doc

    def text(self, contract_id: str) -> str:
        return self._doc(contract_id).text

    def page_at(self, contract_id: str, offset: int) -> int:
        return self._doc(contract_id).page_at(offset)

    def ensure_indexed(self, contract_id: str, meta: CallMeta) -> int:
        with self.sf() as s:
            n = s.scalar(select(func.count()).where(ChunkRow.contract_id == contract_id)) or 0
        if n:
            return n
        st = self.settings
        chunks = chunk_document(self._doc(contract_id), st.chunk_tokens, st.chunk_overlap_tokens)
        vecs, cost = embed_in_batches(self.embedder, [c.text for c in chunks], meta)
        self.embed_cost[contract_id] = cost
        with self.sf() as s:
            s.execute(delete(ChunkRow).where(ChunkRow.contract_id == contract_id))
            s.add_all(_chunk_rows(contract_id, chunks, vecs))
            s.commit()
        return len(chunks)

    def retriever(self, contract_id: str) -> HybridRetriever:
        """One retriever per contract (shared by the 10 parallel clause branches)."""
        with self._lock:
            r = self._retrievers.get(contract_id)
            if r is None:
                r = self._build_retriever(contract_id)
                self._retrievers[contract_id] = r
                while len(self._retrievers) > 64:
                    self._retrievers.pop(next(iter(self._retrievers)))
            return r

    def _build_retriever(self, contract_id: str) -> HybridRetriever:
        if self.sf.kw["bind"].dialect.name == "postgresql":
            index: Any = PgChunkIndex(self.sf, contract_id)
        else:  # SQLite in tests: same math, vectors loaded into memory
            with self.sf() as s:
                rows = s.scalars(
                    select(ChunkRow)
                    .where(ChunkRow.contract_id == contract_id)
                    .order_by(ChunkRow.idx)
                ).all()
                chunks = [
                    Chunk(
                        r.idx,
                        r.start_char,
                        r.end_char,
                        r.text,
                        r.heading,
                        r.page_start,
                        r.page_end,
                        r.n_tokens,
                    )
                    for r in rows
                ]
                index = InMemoryChunkIndex(chunks, [r.embedding or [] for r in rows])
        return HybridRetriever(index, self.embedder, rrf_k=self.settings.rrf_k)


def _chunk_rows(contract_id: str, chunks: list[Chunk], vecs: list[list[float]]) -> list[ChunkRow]:
    return [
        ChunkRow(
            contract_id=contract_id,
            idx=c.idx,
            start_char=c.start,
            end_char=c.end,
            page_start=c.page_start,
            page_end=c.page_end,
            n_tokens=c.n_tokens,
            heading=(c.heading or None) and c.heading[:255],
            text=c.text,
            embedding=v,
        )
        for c, v in zip(chunks, vecs, strict=True)
    ]


def upsert_answers(
    s: Session, contract_id: str, run_id: str, answers: list[dict[str, Any]]
) -> None:
    existing = {
        r.clause: r
        for r in s.scalars(
            select(ClauseResultRow).where(ClauseResultRow.contract_id == contract_id)
        )
    }
    for a in answers:
        r = existing.get(a["clause"])
        if r is None:
            r = ClauseResultRow(
                contract_id=contract_id, clause=a["clause"], label=a["label"], run_id=run_id
            )
            s.add(r)
        r.run_id = run_id
        for f in RESULT_FIELDS:
            v = a.get(f)
            if f == "normalized_value" and v is not None:
                v = str(v)[:255]
            if f == "flags":
                v = list(v or [])
            if f == "attempts":
                v = int(a.get("attempts") or 0)
            setattr(r, f, v)


class DbSink:
    def __init__(self, sf: sessionmaker[Session]) -> None:
        self.sf = sf

    def save_draft(
        self, contract_id: str, run_id: str, answers: list[dict[str, Any]], stop_reason: str | None
    ) -> None:
        with self.sf() as s:
            upsert_answers(s, contract_id, run_id, answers)
            have = set(
                s.scalars(select(ReviewItem.clause).where(ReviewItem.contract_id == contract_id))
            )
            pending = 0
            for a in answers:
                if a["status"] in ("needs_review", "missing"):
                    pending += 1
                    if a["clause"] not in have:
                        s.add(
                            ReviewItem(
                                contract_id=contract_id,
                                clause=a["clause"],
                                reasons=list(a.get("flags") or []),
                            )
                        )
            c = s.get(Contract, contract_id)
            if c is not None:
                c.stop_reason = stop_reason
                if pending:
                    c.status = "needs_review"
            s.commit()

    def save_final(
        self, contract_id: str, run_id: str, answers: list[dict[str, Any]], stop_reason: str | None
    ) -> None:
        with self.sf() as s:
            upsert_answers(s, contract_id, run_id, answers)
            c = s.get(Contract, contract_id)
            if c is not None:
                c.status = "done"
                c.stop_reason = stop_reason
                c.updated_at = utcnow()
            s.commit()
