import pytest
from sqlalchemy import Engine

from app.ingest.chunking import chunk_document
from app.ingest.text import read_txt
from app.llm.base import CallMeta
from app.llm.fake import FakeEmbedder
from app.retrieval.bm25 import BM25Index, tokenize
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.index import InMemoryChunkIndex, PgChunkIndex
from app.retrieval.rrf import rrf
from app.store.db import make_session_factory
from app.store.models import ChunkRow, Contract
from tests.helpers import SAMPLE_CONTRACT

META = CallMeta(run_id="t", contract_id="c", step="retrieve")


def test_rrf_merges_and_orders() -> None:
    # "b" is 2nd in both lists -> 2/(60+2) beats "a" (1st in one list only) -> 1/61
    out = rrf([["a", "b", "c"], ["d", "b", "e"]], k=60)
    keys = [k for k, _ in out]
    assert keys[0] == "b"
    assert out[0][1] == pytest.approx(2 / 62)
    assert set(keys) == {"a", "b", "c", "d", "e"}
    # ties broken by best single rank, then first appearance
    assert keys[1:3] == ["a", "d"]


def test_rrf_small_k_and_empty() -> None:
    assert rrf([], k=60) == []
    out = rrf([["x"], []], k=1)
    assert out == [("x", 0.5)]


def test_bm25_tokenize_and_search() -> None:
    assert tokenize("The Laws of the State of Delaware") == ["laws", "state", "delaware"]
    idx = BM25Index(["payment terms net thirty", "governed by the laws of Delaware", "assignment"])
    hits = idx.search("governing laws delaware", k=2)
    assert hits[0][0] == 1


def test_fake_embedder_is_deterministic_and_similar() -> None:
    e = FakeEmbedder(dim=256)
    a, b, c = e.embed(
        ["governed by the laws of New York", "governed by laws of New York state", "pay invoices"],
        meta=META,
    ).vectors
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    assert dot(a, b) > dot(a, c)
    assert e.embed(["governed by the laws of New York"], meta=META).vectors[0] == a


def _retriever() -> tuple[HybridRetriever, str]:
    doc = read_txt(SAMPLE_CONTRACT.encode())
    chunks = chunk_document(doc, max_tokens=60, overlap_tokens=15)
    emb = FakeEmbedder()
    vecs = emb.embed([c.text for c in chunks], meta=META).vectors
    return HybridRetriever(InMemoryChunkIndex(chunks, vecs), emb), doc.text


def test_hybrid_finds_the_right_section() -> None:
    r, _ = _retriever()
    hits = r.search("governed by and construed in accordance with the laws of the State", 3, META)
    assert "laws of the" in hits[0].chunk.text
    assert hits[0].vec_rank is not None and hits[0].bm25_rank is not None
    hits = r.search("assign this Agreement without prior written consent", 3, META)
    assert "assign" in hits[0].chunk.text


def test_windows_merge_neighbours_into_contiguous_text() -> None:
    r, text = _retriever()
    hits = r.search("terminate for any reason upon prior written notice", 2, META)
    idxs = r.neighbors({hits[0].chunk.idx})
    windows = r.windows(idxs, hits, text)
    assert len(windows) == 1
    w = windows[0]
    assert text[w.start : w.end] == w.text
    assert w.start <= hits[0].chunk.start and w.end >= hits[0].chunk.end


@pytest.mark.pg
def test_pgvector_search_matches_in_memory(pg_engine: Engine) -> None:
    doc = read_txt(SAMPLE_CONTRACT.encode())
    chunks = chunk_document(doc, max_tokens=60, overlap_tokens=15)
    emb = FakeEmbedder()
    vecs = emb.embed([c.text for c in chunks], meta=META).vectors
    sf = make_session_factory(pg_engine)
    with sf() as s:
        contract = Contract(
            sha256="x" * 64,
            filename="c.txt",
            source_type="txt",
            size_bytes=len(doc.text),
            text=doc.text,
            page_map=doc.page_map(),
            n_pages=1,
        )
        s.add(contract)
        s.flush()
        for c, v in zip(chunks, vecs, strict=True):
            s.add(
                ChunkRow(
                    contract_id=contract.id,
                    idx=c.idx,
                    start_char=c.start,
                    end_char=c.end,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    n_tokens=c.n_tokens,
                    heading=c.heading,
                    text=c.text,
                    embedding=v,
                )
            )
        s.commit()
        cid = contract.id
    pg = PgChunkIndex(sf, cid)
    mem = InMemoryChunkIndex(chunks, vecs)
    q = emb.embed(["laws of the State of New York"], meta=META).vectors[0]
    pg_hits = pg.vector_search(q, 5)
    mem_hits = mem.vector_search(q, 5)
    assert [i for i, _ in pg_hits] == [i for i, _ in mem_hits]
    for (_, a), (_, b) in zip(pg_hits, mem_hits, strict=True):
        assert a == pytest.approx(b, abs=1e-4)
    assert [c.idx for c in pg.chunks()] == [c.idx for c in chunks]
