"""Scripted fake-model setups for graph and API tests."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.checks.grounding import normalize_ws
from app.config import Settings
from app.graph.deps import GraphDeps
from app.graph.memory import InMemorySink, InMemorySource
from app.ingest.text import read_txt
from app.llm.fake import FakeChatModel, FakeEmbedder, Script
from tests.helpers import SAMPLE_CONTRACT

# What a perfect model would quote from SAMPLE_CONTRACT (with spaces, not line breaks).
GOLD_QUOTES: dict[str, str] = {
    "governing_law": "This Agreement shall be governed by and construed in accordance with the "
    "laws of the State of New York, without regard to its conflict of laws principles.",
    "expiration_date": "This Agreement shall commence on the Effective Date and shall continue "
    "until December 31, 2022, unless terminated earlier as provided herein.",
    "renewal_term": "This Agreement shall automatically renew for successive one (1) year periods",
    "termination_for_convenience": "Customer may terminate this Agreement for any reason upon "
    "thirty (30) days prior written notice to Supplier.",
    "cap_on_liability": "In no event shall either party's aggregate liability under this "
    "Agreement exceed the total fees paid by Customer in the twelve (12) months preceding the "
    "claim.",
    "anti_assignment": "Neither party may assign this Agreement without the prior written "
    "consent of the other party",
}
VALUES = {"governing_law": "New York", "expiration_date": "2022-12-31", "renewal_term": "1 year"}


def window_with(quote: str, windows: list[dict[str, Any]]) -> int | None:
    q = normalize_ws(quote)
    for w in windows:
        if q in normalize_ws(w["text"]):
            return w["id"]
    return None


def answer(
    clause: str, windows: list[dict[str, Any]], quote: str | None = None, conf: float = 0.95
) -> dict[str, Any]:
    quote = GOLD_QUOTES.get(clause) if quote is None else quote
    if not quote:
        return {
            "present": False,
            "quote": "",
            "excerpt_id": None,
            "normalized_value": None,
            "confidence": conf,
            "reason": "not in excerpts",
        }
    return {
        "present": True,
        "quote": quote,
        "excerpt_id": window_with(quote, windows) or (windows[0]["id"] if windows else None),
        "normalized_value": VALUES.get(clause),
        "confidence": conf,
        "reason": "found",
    }


def perfect_script(schema: type[BaseModel], ctx: dict[str, Any], n: int) -> dict[str, Any]:
    return answer(ctx["clause"], ctx["windows"])


def make_settings(**over: Any) -> Settings:
    base: dict[str, Any] = {
        "model_mode": "fake",
        "openai_api_key": None,
        "database_url": "sqlite+pysqlite:///:memory:",
        "chunk_tokens": 60,
        "chunk_overlap_tokens": 15,
        "retrieval_k": 10,
        "retry_k": 12,
        "weak_retrieval_cosine": 0.0,
        "llm_cache": False,
        "runlog_path": "var/test-runlog.jsonl",
        "verify_with": None,  # scripted answers cover the verifier in its own test
    }
    base.update(over)
    return Settings(**base)


def make_deps(
    script: Script | None = None, settings: Settings | None = None, text: str = SAMPLE_CONTRACT
) -> tuple[GraphDeps, InMemorySource, InMemorySink, str]:
    s = settings or make_settings()
    source = InMemorySource(FakeEmbedder(), s)
    sink = InMemorySink()
    cid = "c1"
    source.add(cid, read_txt(text.encode()))
    deps = GraphDeps(
        settings=s, chat=FakeChatModel(script or perfect_script), source=source, sink=sink
    )
    return deps, source, sink, cid
