"""Per-contract limits: model calls, wall time, cost. Shared by parallel clause branches."""

from __future__ import annotations

import threading
import time

from app.llm.base import BudgetExceeded


class RunBudget:
    def __init__(self, max_calls: int, max_seconds: float, max_cost_usd: float) -> None:
        self.max_calls = max_calls
        self.max_seconds = max_seconds
        self.max_cost_usd = max_cost_usd
        self.started = time.monotonic()
        self.calls = 0
        self.cost_usd = 0.0
        self._lock = threading.Lock()

    def reserve(self) -> None:
        """Call before a model call. Raises BudgetExceeded with the stop reason."""
        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded("max_model_calls")
            if time.monotonic() - self.started > self.max_seconds:
                raise BudgetExceeded("timeout")
            if self.cost_usd >= self.max_cost_usd:
                raise BudgetExceeded("cost_cap")
            self.calls += 1

    def record(self, cost_usd: float) -> None:
        with self._lock:
            self.cost_usd += cost_usd
