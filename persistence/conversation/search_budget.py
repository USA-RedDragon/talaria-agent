"""Request-local limits for interactive history searches; ordinary store reads have no limit."""

import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class SearchBudget:
    deadline: float
    scan_seconds: float
    cancelled: Callable[[], bool]
    partial: bool = False

    def stopped(self) -> bool:
        if self.cancelled() or time.monotonic() >= self.deadline:
            self.partial = True
            return True
        return False


current_search: ContextVar[SearchBudget | None] = ContextVar("current_search", default=None)
