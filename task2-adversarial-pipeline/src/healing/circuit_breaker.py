"""
Circuit Breaker
===============
Halts pipeline processing if the failure rate exceeds a configurable threshold.

This prevents a systemic issue (e.g., a new OCR model update that breaks
Arabic text extraction) from silently processing 100k documents with wrong data.

States:
- CLOSED   : Normal operation. Failures tracked but pipeline runs.
- OPEN     : Failure rate exceeded threshold. Pipeline HALTED.
- HALF_OPEN: Trial mode. A sample of documents processed to test recovery.

The circuit breaker operates at the PIPELINE level (per document type, per region)
not at the individual document level.  One bad document doesn't trip it.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """
    Sliding-window circuit breaker for the adjudication pipeline.

    Parameters
    ----------
    failure_threshold   : Failure rate (0–1) above which circuit opens.
                          E.g., 0.15 = open when > 15% of recent docs fail.
    window_size         : Number of recent documents in the sliding window.
    recovery_timeout_s  : Seconds before trying half-open after circuit opens.
    half_open_max_calls : Max documents to test in half-open state.
    on_open             : Callback invoked when circuit opens. Use for alerting.
    """

    def __init__(
        self,
        failure_threshold: float = 0.15,
        window_size: int = 100,
        recovery_timeout_s: int = 300,
        half_open_max_calls: int = 5,
        on_open: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.window_size = window_size
        self.recovery_timeout = timedelta(seconds=recovery_timeout_s)
        self.half_open_max_calls = half_open_max_calls
        self._on_open = on_open

        self._state = CircuitState.CLOSED
        self._window: Deque[bool] = deque(maxlen=window_size)  # True = success
        self._opened_at: Optional[datetime] = None
        self._half_open_calls = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> CircuitState:
        """Current circuit state (may transition OPEN→HALF_OPEN on check)."""
        if self._state == CircuitState.OPEN:
            if self._opened_at and datetime.now(timezone.utc) - self._opened_at > self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_calls = 0
        return self._state

    def can_process(self) -> bool:
        """Return True if the pipeline may process the next document."""
        s = self.state
        if s == CircuitState.CLOSED:
            return True
        if s == CircuitState.OPEN:
            return False
        # HALF_OPEN: allow limited calls
        return self._half_open_calls < self.half_open_max_calls

    def record_success(self) -> None:
        """Record a successful document processing."""
        self._window.append(True)
        if self.state == CircuitState.HALF_OPEN:
            self._half_open_calls += 1
            if self._half_open_calls >= self.half_open_max_calls:
                # Recovery confirmed — close the circuit
                self._state = CircuitState.CLOSED
                self._opened_at = None

    def record_failure(self) -> None:
        """Record a failed document (post-mortem triggered)."""
        self._window.append(False)
        self._check_threshold()
        if self.state == CircuitState.HALF_OPEN:
            # Failed during recovery — re-open
            self._open()

    def failure_rate(self) -> float:
        """Current failure rate in the sliding window."""
        if not self._window:
            return 0.0
        return sum(1 for x in self._window if not x) / len(self._window)

    def stats(self) -> Dict[str, Any]:
        """Return circuit breaker status for the dashboard."""
        return {
            "state": self.state.value,
            "failure_rate": round(self.failure_rate(), 4),
            "failure_threshold": self.failure_threshold,
            "window_size": self.window_size,
            "documents_in_window": len(self._window),
            "opened_at": self._opened_at.isoformat() if self._opened_at else None,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_threshold(self) -> None:
        if (
            self._state == CircuitState.CLOSED
            and len(self._window) >= self.window_size // 2
            and self.failure_rate() > self.failure_threshold
        ):
            self._open()

    def _open(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = datetime.now(timezone.utc)
        if self._on_open:
            self._on_open({
                "event": "circuit_opened",
                "failure_rate": self.failure_rate(),
                "threshold": self.failure_threshold,
                "opened_at": self._opened_at.isoformat(),
            })
