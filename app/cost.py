"""Token -> USD meter and the global spend guard.

- `cost_usd()` prices one call from the price table in config (`Settings.prices`).
- `SpendGuard` keeps the cumulative real spend of all processes in a JSON file (with a file
  lock) and refuses any call that would take the total over the limit (default USD 9).
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.llm.base import BudgetExceeded

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows; the app runs on Linux/Docker
    fcntl = None  # type: ignore[assignment]


class UnknownPriceError(ValueError):
    pass


def price_for(model: str, prices: Mapping[str, tuple[float, float]]) -> tuple[float, float]:
    """(input, output) USD per 1M tokens. Dated snapshots ("gpt-4.1-mini-2025-04-14") match
    their base name; the longest matching name wins."""
    if model in prices:
        return prices[model]
    matches = [k for k in prices if model.startswith(k + "-")]
    if not matches:
        raise UnknownPriceError(
            f"no price for model {model!r}; add it to PRICES before running real calls"
        )
    return prices[max(matches, key=len)]


def cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    prices: Mapping[str, tuple[float, float]],
) -> float:
    pin, pout = price_for(model, prices)
    return (prompt_tokens * pin + completion_tokens * pout) / 1_000_000


class SpendGuard:
    def __init__(self, path: str | Path, limit_usd: float) -> None:
        self.path = Path(path)
        self.limit_usd = limit_usd
        self._tlock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._tlock:
            lock_path = self.path.with_suffix(self.path.suffix + ".lock")
            with open(lock_path, "a+") as lf:
                if fcntl is not None:
                    fcntl.flock(lf, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(lf, fcntl.LOCK_UN)

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"total_usd": 0.0, "calls": 0, "by_model": {}}
        return json.loads(self.path.read_text())

    def _write(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, self.path)

    def total(self) -> float:
        with self._locked():
            return float(self._read()["total_usd"])

    def snapshot(self) -> dict[str, Any]:
        with self._locked():
            return self._read()

    def check(self, estimate_usd: float) -> None:
        """Raise BudgetExceeded('spend_limit') if this call could cross the limit."""
        with self._locked():
            total = float(self._read()["total_usd"])
        if total + estimate_usd > self.limit_usd:
            raise BudgetExceeded("spend_limit")

    def add(self, usd: float, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        with self._locked():
            data = self._read()
            data["total_usd"] = float(data["total_usd"]) + usd
            data["calls"] = int(data["calls"]) + 1
            m = data["by_model"].setdefault(
                model, {"usd": 0.0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
            )
            m["usd"] += usd
            m["calls"] += 1
            m["prompt_tokens"] += prompt_tokens
            m["completion_tokens"] += completion_tokens
            data["updated_at"] = datetime.now(UTC).isoformat()
            self._write(data)
            return float(data["total_usd"])
