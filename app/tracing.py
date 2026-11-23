"""OpenTelemetry tracing to Arize Phoenix (local Docker), off unless an endpoint is set.

Spans: one per contract run, one per graph node, one per model call (with OpenInference
attributes, so Phoenix shows model, tokens and cost). Without PHOENIX_COLLECTOR_ENDPOINT
the OTel API is a no-op.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

log = logging.getLogger(__name__)
_tracer = trace.get_tracer("contract-review-agent")
_configured = False


def setup_tracing(endpoint: str | None, service_name: str) -> bool:
    """Send spans to Phoenix over OTLP/HTTP. Returns True if tracing is on."""
    global _configured
    if _configured or not endpoint:
        return _configured
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create(
        {"service.name": service_name, "openinference.project.name": service_name}
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces", timeout=5)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _configured = True
    log.info("tracing to %s", endpoint)
    return True


def _clean(attrs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in attrs.items():
        if v is None:
            continue
        out[k] = v if isinstance(v, str | bool | int | float) else str(v)
    return out


@contextmanager
def span(name: str, kind: str = "CHAIN", **attrs: Any) -> Iterator[trace.Span]:
    """A span with an OpenInference kind (CHAIN, LLM, EMBEDDING, RETRIEVER, AGENT)."""
    with _tracer.start_as_current_span(name) as s:
        s.set_attributes(_clean({"openinference.span.kind": kind, **attrs}))
        yield s


def set_attrs(s: trace.Span, **attrs: Any) -> None:
    s.set_attributes(_clean(attrs))


def flush() -> None:
    provider = trace.get_tracer_provider()
    force_flush = getattr(provider, "force_flush", None)
    if callable(force_flush):
        force_flush()
