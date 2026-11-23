"""JSONL run log: one line per model call and per graph step, with tokens, cost, latency.

Never contains secrets or contract text (only ids, step names and numbers).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.tracing import span

_lock = threading.Lock()
_path: Path | None = None


def configure(path: str | Path | None) -> None:
    global _path
    _path = Path(path) if path else None
    if _path is not None:
        _path.parent.mkdir(parents=True, exist_ok=True)


def write(**fields: Any) -> None:
    if _path is None:
        return
    rec = {
        "ts": datetime.now(UTC).isoformat(),
        **{k: v for k, v in fields.items() if v is not None},
    }
    line = json.dumps(rec, default=str)
    with _lock, _path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


@contextmanager
def step(
    name: str, *, run_id: str, contract_id: str, clause: str | None = None, **attrs: Any
) -> Iterator[Any]:
    """Trace span + run-log line (with latency) for one graph step."""
    t0 = time.perf_counter()
    status = "ok"
    with span(
        name,
        attrs.pop("kind", "CHAIN"),
        run_id=run_id,
        contract_id=contract_id,
        clause=clause,
        **attrs,
    ) as s:
        try:
            yield s
        except Exception:
            status = "error"
            raise
        finally:
            write(
                kind="step",
                step=name,
                run_id=run_id,
                contract_id=contract_id,
                clause=clause,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                status=status,
                **{k: v for k, v in attrs.items() if isinstance(v, int | float | str | bool)},
            )
