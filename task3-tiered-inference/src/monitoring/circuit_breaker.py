"""
Accuracy-Based Circuit Breaker
================================
State machine that protects the pipeline from accuracy degradation.

States
------

  CLOSED  (normal operation)
    • Fast rail + VLM consensus at normal routing ratio
    • Monitors accuracy in rolling windows
    • → OPEN  if accuracy < 95% for 2 consecutive windows

  OPEN  (emergency mode)
    • ALL documents routed to VLM consensus
    • Post-mortem agent activated (external trigger)
    • Alert sent to on-call engineer
    • → HALF_OPEN  after recovery_timeout seconds OR manual override

  HALF_OPEN  (testing recovery)
    • 50% fast rail, 50% VLM (router uses HALF_OPEN routing mode)
    • → CLOSED  if accuracy >= 98% for 2 consecutive windows
    • → OPEN    if accuracy < 95% in any window

Transition diagram
------------------

  ┌─────────┐ acc<95% ×2  ┌──────┐
  │ CLOSED  │────────────►│ OPEN │
  └─────────┘             └──────┘
       ▲                     │ timeout / manual
       │  acc≥98% ×2   ┌─────┴─────┐
       └───────────────│ HALF_OPEN │
                        └───────────┘
                             │ acc<95%
                             └──────────► OPEN

2:00 PM scenario (from spec)
----------------------------
  14:00  accuracy 95.5% → WARNING, lower T by 0.05
  14:15  accuracy 95.2% → CRITICAL, CB → OPEN
  14:15–14:45  all VLM, post-mortem runs
  14:45  post-mortem resolves → HALF_OPEN
  15:15  accuracy 98.5% in HALF_OPEN × 2 → CLOSED
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, List, Optional

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────


class CBState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class AccuracyWindow(BaseModel):
    """Metrics for one time window."""
    window_id: int
    accuracy: float = Field(ge=0.0, le=1.0)
    doc_count: int = Field(ge=0)
    vlm_fraction: float = Field(ge=0.0, le=1.0, default=0.0)
    avg_latency_ms: float = Field(ge=0.0, default=0.0)
    timestamp: float = Field(default_factory=time.time)


class StateTransition(BaseModel):
    """Records one state-machine transition."""
    from_state: CBState
    to_state: CBState
    trigger: str
    observed_accuracy: float
    timestamp: float = Field(default_factory=time.time)
    notes: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# Thresholds
# ──────────────────────────────────────────────────────────────────────────────

WARNING_THRESHOLD = 0.96   # Below this: warn + lower T
CRITICAL_THRESHOLD = 0.95  # Below this: potentially trip breaker
RECOVERY_THRESHOLD = 0.98  # Must reach this to return CLOSED


# ──────────────────────────────────────────────────────────────────────────────
# Circuit Breaker
# ──────────────────────────────────────────────────────────────────────────────


class AccuracyCircuitBreaker:
    """
    Accuracy-driven circuit breaker.

    Parameters
    ----------
    critical_threshold       : Accuracy level that triggers OPEN (default 0.95)
    recovery_threshold       : Accuracy needed to return to CLOSED (default 0.98)
    consecutive_bad_to_open  : Windows below critical before tripping (default 2)
    consecutive_good_to_close: Windows above recovery before resetting (default 2)
    recovery_timeout_s       : Seconds before OPEN → HALF_OPEN (default 1800 = 30 min)
    on_open                  : Callback invoked when breaker opens
    on_close                 : Callback invoked when breaker resets
    on_half_open             : Callback invoked when entering HALF_OPEN
    """

    def __init__(
        self,
        critical_threshold: float = CRITICAL_THRESHOLD,
        recovery_threshold: float = RECOVERY_THRESHOLD,
        warning_threshold: float = WARNING_THRESHOLD,
        consecutive_bad_to_open: int = 2,
        consecutive_good_to_close: int = 2,
        recovery_timeout_s: float = 1800.0,
        on_open: Optional[Callable[[], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
        on_half_open: Optional[Callable[[], None]] = None,
    ) -> None:
        self.critical_threshold = critical_threshold
        self.recovery_threshold = recovery_threshold
        self.warning_threshold = warning_threshold
        self.consecutive_bad_to_open = consecutive_bad_to_open
        self.consecutive_good_to_close = consecutive_good_to_close
        self.recovery_timeout_s = recovery_timeout_s

        self._on_open = on_open
        self._on_close = on_close
        self._on_half_open = on_half_open

        self._state: CBState = CBState.CLOSED
        self._opened_at: Optional[float] = None
        self._consecutive_bad: int = 0
        self._consecutive_good: int = 0
        self._window_history: List[AccuracyWindow] = []
        self._transitions: List[StateTransition] = []
        self._window_counter: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> CBState:
        return self._state

    @property
    def is_open(self) -> bool:
        return self._state == CBState.OPEN

    @property
    def is_closed(self) -> bool:
        return self._state == CBState.CLOSED

    @property
    def is_half_open(self) -> bool:
        return self._state == CBState.HALF_OPEN

    def record_window(self, window: AccuracyWindow) -> Optional[StateTransition]:
        """
        Process one accuracy window and update state if necessary.

        Returns a StateTransition if a transition occurred, else None.
        """
        self._window_history.append(window)
        self._window_counter += 1
        acc = window.accuracy

        # Check if OPEN long enough to try recovery
        if self._state == CBState.OPEN:
            self._check_recovery_timeout()

        if self._state == CBState.CLOSED:
            return self._handle_closed(acc)
        elif self._state == CBState.HALF_OPEN:
            return self._handle_half_open(acc)
        # OPEN: no automatic transitions until timeout (handled above)
        return None

    def force_half_open(self, reason: str = "manual_override") -> StateTransition:
        """Manually transition OPEN → HALF_OPEN (e.g., after post-mortem completes)."""
        return self._transition(CBState.HALF_OPEN, reason, 0.0)

    def force_close(self, reason: str = "manual_override") -> StateTransition:
        """Manually reset to CLOSED."""
        self._consecutive_bad = 0
        self._consecutive_good = 0
        return self._transition(CBState.CLOSED, reason, 0.0)

    def latest_accuracy(self) -> Optional[float]:
        return self._window_history[-1].accuracy if self._window_history else None

    def transition_history(self) -> List[StateTransition]:
        return list(self._transitions)

    def window_history(self) -> List[AccuracyWindow]:
        return list(self._window_history)

    def alert_level(self, accuracy: float) -> str:
        """Map accuracy to alert level string."""
        if accuracy < self.critical_threshold:
            return "CRITICAL"
        if accuracy < self.warning_threshold:
            return "WARNING"
        return "OK"

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_closed(self, acc: float) -> Optional[StateTransition]:
        if acc < self.critical_threshold:
            self._consecutive_bad += 1
            self._consecutive_good = 0
            if self._consecutive_bad >= self.consecutive_bad_to_open:
                self._consecutive_bad = 0
                return self._transition(CBState.OPEN, "accuracy_below_critical", acc)
        else:
            self._consecutive_bad = 0
            if acc >= self.recovery_threshold:
                self._consecutive_good += 1
        return None

    def _handle_half_open(self, acc: float) -> Optional[StateTransition]:
        if acc < self.critical_threshold:
            self._consecutive_good = 0
            self._consecutive_bad += 1
            return self._transition(CBState.OPEN, "accuracy_dropped_in_half_open", acc)
        elif acc >= self.recovery_threshold:
            self._consecutive_good += 1
            self._consecutive_bad = 0
            if self._consecutive_good >= self.consecutive_good_to_close:
                self._consecutive_good = 0
                return self._transition(CBState.CLOSED, "recovery_confirmed", acc)
        return None

    def _check_recovery_timeout(self) -> None:
        if self._opened_at and (time.time() - self._opened_at) >= self.recovery_timeout_s:
            self._transition(CBState.HALF_OPEN, "recovery_timeout_elapsed", 0.0)

    def _transition(
        self, new_state: CBState, trigger: str, accuracy: float
    ) -> StateTransition:
        old_state = self._state
        self._state = new_state

        if new_state == CBState.OPEN:
            self._opened_at = time.time()
            if self._on_open:
                self._on_open()
        elif new_state == CBState.CLOSED:
            self._opened_at = None
            if self._on_close:
                self._on_close()
        elif new_state == CBState.HALF_OPEN:
            if self._on_half_open:
                self._on_half_open()

        record = StateTransition(
            from_state=old_state,
            to_state=new_state,
            trigger=trigger,
            observed_accuracy=accuracy,
        )
        self._transitions.append(record)
        return record
