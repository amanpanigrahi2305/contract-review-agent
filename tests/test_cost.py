"""Cost meter, spend guard, backoff and the OpenAI wrapper (with a stub client, no network)."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from app import runlog
from app.config import DEFAULT_PRICES
from app.cost import SpendGuard, UnknownPriceError, cost_usd, price_for
from app.graph.schemas import ClauseExtraction
from app.llm.base import BudgetExceeded, CallMeta, ModelError
from app.llm.cache import DiskCache
from app.llm.openai_client import OpenAIChat, OpenAIEmbedder, with_backoff
from tests.fakes import make_settings

META = CallMeta(run_id="r", contract_id="c", step="extract", clause="governing_law", attempt=1)


def test_price_lookup_and_cost_math() -> None:
    assert price_for("gpt-4.1-mini", DEFAULT_PRICES) == (0.40, 1.60)
    # dated snapshot -> base price; longest prefix wins (gpt-4.1-mini, not gpt-4.1)
    assert price_for("gpt-4.1-mini-2025-04-14", DEFAULT_PRICES) == (0.40, 1.60)
    assert price_for("gpt-4.1-2025-04-14", DEFAULT_PRICES) == (2.00, 8.00)
    assert cost_usd("gpt-4.1", 1_000_000, 0, DEFAULT_PRICES) == pytest.approx(2.0)
    assert cost_usd("gpt-4.1-mini", 2000, 500, DEFAULT_PRICES) == pytest.approx(0.0016)
    assert cost_usd("text-embedding-3-small", 10_000, 0, DEFAULT_PRICES) == pytest.approx(0.0002)
    with pytest.raises(UnknownPriceError):
        price_for("gpt-9-mystery", DEFAULT_PRICES)


def test_spend_guard_stops_at_limit(tmp_path: Path) -> None:
    g = SpendGuard(tmp_path / "spend.json", limit_usd=1.0)
    g.check(0.5)
    g.add(0.7, "gpt-4.1", 100, 10)
    g.check(0.2)
    with pytest.raises(BudgetExceeded) as e:
        g.check(0.4)
    assert e.value.reason == "spend_limit"
    # the total survives a new guard object (another process)
    assert SpendGuard(tmp_path / "spend.json", 1.0).total() == pytest.approx(0.7)
    snap = g.snapshot()
    assert snap["by_model"]["gpt-4.1"]["calls"] == 1


def _rate_limit() -> openai.RateLimitError:
    req = httpx.Request("POST", "https://api.openai.com/v1/x")
    resp: Any = httpx.Response(429, request=req)  # the SDK vendors its own httpx types
    return openai.RateLimitError("slow down", response=resp, body=None)


def test_backoff_retries_then_succeeds() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def fn() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise _rate_limit()
        return "ok"

    assert with_backoff(fn, retries=4, base_delay=1.0, sleep=sleeps.append) == "ok"
    assert calls["n"] == 3 and len(sleeps) == 2
    assert sleeps[1] > sleeps[0] * 0.9  # grows


def test_backoff_gives_up() -> None:
    def fn() -> str:
        raise _rate_limit()

    with pytest.raises(ModelError):
        with_backoff(fn, retries=2, sleep=lambda _: None)


class StubCompletions:
    def __init__(self) -> None:
        self.calls = 0

    def parse(self, **kw: Any) -> Any:
        self.calls += 1
        parsed = ClauseExtraction(
            present=True,
            quote="governed by the laws of Delaware",
            excerpt_id=1,
            normalized_value="Delaware",
            confidence=0.9,
            reason="x",
        )
        msg = SimpleNamespace(parsed=parsed, refusal=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100),
            model="gpt-4.1-mini-2025-04-14",
        )


class StubEmbeddings:
    def __init__(self) -> None:
        self.inputs: list[list[str]] = []

    def create(self, model: str, input: list[str]) -> Any:
        self.inputs.append(input)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[float(len(t)), 1.0]) for t in input],
            usage=SimpleNamespace(prompt_tokens=10 * len(input)),
        )


def _client() -> Any:
    return SimpleNamespace(
        chat=SimpleNamespace(completions=StubCompletions()), embeddings=StubEmbeddings()
    )


def test_openai_chat_meters_cost_logs_and_caches(tmp_path: Path) -> None:
    s = make_settings(llm_cache=True)
    runlog.configure(tmp_path / "runs.jsonl")
    spend = SpendGuard(tmp_path / "spend.json", 9.0)
    client = _client()
    chat = OpenAIChat("gpt-4.1-mini", s, client, spend, DiskCache(tmp_path / "cache"))
    msgs = [{"role": "user", "content": "find governing law"}]
    r1 = chat.parse(messages=msgs, schema=ClauseExtraction, meta=META)
    assert r1.cost_usd == pytest.approx((1000 * 0.40 + 100 * 1.60) / 1e6)
    assert r1.spent_usd == r1.cost_usd and not r1.cached
    r2 = chat.parse(messages=msgs, schema=ClauseExtraction, meta=META)
    assert r2.cached and r2.spent_usd == 0 and r2.cost_usd == pytest.approx(r1.cost_usd)
    assert client.chat.completions.calls == 1  # second call from cache
    assert spend.total() == pytest.approx(r1.cost_usd)
    lines = [json.loads(x) for x in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert [x["cached"] for x in lines] == [False, True]
    assert all("sk-" not in json.dumps(x) for x in lines)
    runlog.configure(None)


def test_openai_chat_refuses_when_spend_limit_reached(tmp_path: Path) -> None:
    s = make_settings(llm_cache=False)
    spend = SpendGuard(tmp_path / "spend.json", 0.0001)
    spend.add(0.0001, "gpt-4.1-mini", 1, 1)
    chat = OpenAIChat("gpt-4.1-mini", s, _client(), spend, None)
    with pytest.raises(BudgetExceeded):
        chat.parse(messages=[{"role": "user", "content": "x"}], schema=ClauseExtraction, meta=META)


def test_unknown_model_price_refuses_to_start(tmp_path: Path) -> None:
    with pytest.raises(UnknownPriceError):
        OpenAIChat(
            "gpt-9-mystery", make_settings(), _client(), SpendGuard(tmp_path / "s.json", 9), None
        )


def test_embedder_batches_only_cache_misses(tmp_path: Path) -> None:
    s = make_settings()
    client = _client()
    emb = OpenAIEmbedder(
        "text-embedding-3-small",
        s,
        client,
        SpendGuard(tmp_path / "s.json", 9),
        DiskCache(tmp_path / "c"),
        dim=2,
    )
    emb.embed(["a", "bb"], meta=META)
    out = emb.embed(["bb", "ccc"], meta=META)
    assert client.embeddings.inputs == [["a", "bb"], ["ccc"]]
    assert out.vectors == [[2.0, 1.0], [3.0, 1.0]]
