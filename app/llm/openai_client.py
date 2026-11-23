"""OpenAI chat (structured outputs) and embeddings, with:

- retry with exponential backoff and jitter on rate limits, timeouts, 5xx and connection
  errors (the SDK's own retries are off, so this is the one retry layer);
- the cost meter and the global spend guard on every real call;
- the disk cache (cache hits cost nothing and are marked `cached`);
- a run-log line and an OpenInference trace span per call.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import openai
from openai import OpenAI
from pydantic import BaseModel

from app import runlog
from app.config import Settings
from app.cost import SpendGuard, cost_usd, price_for
from app.ingest.tokens import count_tokens
from app.llm.base import CallMeta, ChatResult, EmbedResult, ModelError
from app.llm.cache import DiskCache, request_key
from app.tracing import set_attrs, span

log = logging.getLogger(__name__)

RETRYABLE: tuple[type[Exception], ...] = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


def with_backoff[R](
    fn: Callable[[], R],
    *,
    retries: int,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    retry_on: tuple[type[Exception], ...] = RETRYABLE,
    sleep: Callable[[float], None] = time.sleep,
) -> R:
    attempt = 0
    while True:
        try:
            return fn()
        except retry_on as e:
            if attempt >= retries:
                raise ModelError(f"{type(e).__name__} after {attempt + 1} attempts") from e
            delay = min(max_delay, base_delay * 2**attempt) * (0.5 + random.random() / 2)
            log.info("retrying model call in %.1fs after %s", delay, type(e).__name__)
            sleep(delay)
            attempt += 1


def check_models_available(client: OpenAI, models: Sequence[str]) -> None:
    """Fail fast if a configured model is not in client.models.list()."""
    available = {m.id for m in client.models.list()}
    missing = [m for m in models if m not in available]
    if missing:
        raise ModelError(f"models not available to this API key: {missing}")


class _Base:
    def __init__(
        self,
        model: str,
        settings: Settings,
        client: OpenAI,
        spend: SpendGuard,
        cache: DiskCache | None,
    ) -> None:
        price_for(model, settings.prices)  # unknown price -> refuse to start
        self.name = model
        self.settings = settings
        self.client = client
        self.spend = spend
        self.cache = cache
        self.stats: dict[str, float] = {"calls": 0, "cached": 0, "spent_usd": 0.0}
        self._stats_lock = threading.Lock()

    def _add_spend(
        self, usd: float, model: str, prompt_tokens: int, completion_tokens: int
    ) -> None:
        """Record real spend in the global ledger and in this model's own counter."""
        self.spend.add(usd, model, prompt_tokens, completion_tokens)
        with self._stats_lock:
            self.stats["spent_usd"] += usd


class OpenAIChat(_Base):
    def parse[T: BaseModel](
        self,
        *,
        messages: list[dict[str, str]],
        schema: type[T],
        meta: CallMeta,
        max_output_tokens: int = 800,
        context: dict[str, Any] | None = None,
    ) -> ChatResult[T]:
        prices = self.settings.prices
        key = request_key(
            {
                "model": self.name,
                "messages": messages,
                "schema": schema.model_json_schema(),
                "max_output_tokens": max_output_tokens,
            }
        )
        base_log = {
            "kind": "llm",
            "step": meta.step,
            "run_id": meta.run_id,
            "contract_id": meta.contract_id,
            "clause": meta.clause,
            "attempt": meta.attempt,
        }
        self.stats["calls"] += 1
        if self.cache is not None and (hit := self.cache.get(key)):
            self.stats["cached"] += 1
            pt, ct = int(hit["prompt_tokens"]), int(hit["completion_tokens"])
            c = cost_usd(hit["model"], pt, ct, prices)
            runlog.write(
                **base_log,
                model=hit["model"],
                prompt_tokens=pt,
                completion_tokens=ct,
                cost_usd=round(c, 6),
                spent_usd=0.0,
                latency_ms=hit["latency_ms"],
                cached=True,
            )
            return ChatResult(
                parsed=schema.model_validate(hit["parsed"]),
                model=hit["model"],
                prompt_tokens=pt,
                completion_tokens=ct,
                cost_usd=c,
                spent_usd=0.0,
                latency_ms=float(hit["latency_ms"]),
                cached=True,
            )

        pin, pout = price_for(self.name, prices)
        est_in = sum(count_tokens(m["content"]) for m in messages) + 50
        self.spend.check((est_in * pin + max_output_tokens * pout) / 1_000_000)

        t0 = time.perf_counter()
        with span(
            f"llm.{meta.step}",
            "LLM",
            **{"llm.model_name": self.name, "llm.provider": "openai", "clause": meta.clause},
        ) as sp:
            try:
                resp = with_backoff(
                    lambda: self.client.chat.completions.parse(
                        model=self.name,
                        messages=messages,  # type: ignore[arg-type]
                        response_format=schema,
                        max_completion_tokens=max_output_tokens,
                        temperature=0,
                    ),
                    retries=self.settings.openai_max_retries,
                )
            except openai.LengthFinishReasonError as e:
                self._bill(getattr(e, "completion", None), base_log, t0, "length")
                raise ModelError("output too long") from e
            except openai.APIStatusError as e:
                raise ModelError(f"API error {e.status_code}") from e
            latency = (time.perf_counter() - t0) * 1000
            pt = resp.usage.prompt_tokens if resp.usage else est_in
            ct = resp.usage.completion_tokens if resp.usage else max_output_tokens
            model = resp.model or self.name
            c = cost_usd(model, pt, ct, prices)
            self._add_spend(c, model, pt, ct)
            set_attrs(
                sp,
                **{
                    "llm.token_count.prompt": pt,
                    "llm.token_count.completion": ct,
                    "llm.token_count.total": pt + ct,
                    "cost_usd": round(c, 6),
                },
            )
        msg = resp.choices[0].message
        runlog.write(
            **base_log,
            model=model,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=round(c, 6),
            spent_usd=round(c, 6),
            latency_ms=round(latency, 1),
            cached=False,
            status="refusal" if msg.refusal else "ok",
        )
        if msg.refusal or msg.parsed is None:
            raise ModelError("model refused or returned no parsed output")
        parsed: T = msg.parsed
        if self.cache is not None:
            self.cache.put(
                key,
                {
                    "model": model,
                    "parsed": parsed.model_dump(),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "latency_ms": round(latency, 1),
                },
            )
        return ChatResult(
            parsed=parsed,
            model=model,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=c,
            spent_usd=c,
            latency_ms=latency,
        )

    def _bill(self, completion: Any, base_log: dict[str, Any], t0: float, status: str) -> None:
        usage = getattr(completion, "usage", None)
        if usage is None:
            return
        model = getattr(completion, "model", None) or self.name
        c = cost_usd(model, usage.prompt_tokens, usage.completion_tokens, self.settings.prices)
        self._add_spend(c, model, usage.prompt_tokens, usage.completion_tokens)
        runlog.write(
            **base_log,
            model=model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=round(c, 6),
            spent_usd=round(c, 6),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            status=status,
        )


class OpenAIEmbedder(_Base):
    def __init__(self, *args: Any, dim: int = 1536, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.dim = dim

    def embed(self, texts: Sequence[str], *, meta: CallMeta) -> EmbedResult:
        keys = [request_key({"model": self.name, "input": t}) for t in texts]
        vecs: list[list[float] | None] = [None] * len(texts)
        if self.cache is not None:
            for i, k in enumerate(keys):
                hit = self.cache.get(k)
                if hit:
                    vecs[i] = hit["v"]
        todo = [i for i, v in enumerate(vecs) if v is None]
        tokens = 0
        spent = 0.0
        t0 = time.perf_counter()
        if todo:
            pin, _ = price_for(self.name, self.settings.prices)
            est = sum(count_tokens(texts[i]) for i in todo)
            self.spend.check(est * pin / 1_000_000)
            with span(
                "embed", "EMBEDDING", **{"embedding.model_name": self.name, "n": len(todo)}
            ) as sp:
                try:
                    resp = with_backoff(
                        lambda: self.client.embeddings.create(
                            model=self.name, input=[texts[i] for i in todo]
                        ),
                        retries=self.settings.openai_max_retries,
                    )
                except openai.APIStatusError as e:
                    raise ModelError(f"API error {e.status_code}") from e
                tokens = resp.usage.prompt_tokens
                spent = cost_usd(self.name, tokens, 0, self.settings.prices)
                self._add_spend(spent, self.name, tokens, 0)
                set_attrs(sp, **{"llm.token_count.prompt": tokens, "cost_usd": round(spent, 6)})
            for i, d in zip(todo, resp.data, strict=True):
                vecs[i] = list(d.embedding)
                if self.cache is not None:
                    self.cache.put(keys[i], {"v": vecs[i]})
        latency = (time.perf_counter() - t0) * 1000
        runlog.write(
            kind="embed",
            step=meta.step,
            run_id=meta.run_id,
            contract_id=meta.contract_id,
            clause=meta.clause,
            model=self.name,
            n_texts=len(texts),
            n_cached=len(texts) - len(todo),
            prompt_tokens=tokens,
            cost_usd=round(spent, 6),
            spent_usd=round(spent, 6),
            latency_ms=round(latency, 1),
        )
        return EmbedResult(
            vectors=[v for v in vecs if v is not None],
            model=self.name,
            tokens=tokens,
            cost_usd=spent,
            spent_usd=spent,
            latency_ms=latency,
            cached=not todo,
        )
