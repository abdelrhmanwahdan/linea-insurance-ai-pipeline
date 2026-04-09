"""
Tests for AccuracyCircuitBreaker.
"""
import time
import pytest

from src.monitoring.circuit_breaker import (
    AccuracyCircuitBreaker,
    AccuracyWindow,
    CBState,
    StateTransition,
)


def make_window(accuracy: float, window_id: int = 1) -> AccuracyWindow:
    return AccuracyWindow(
        window_id=window_id,
        accuracy=accuracy,
        doc_count=1250,
    )


@pytest.fixture
def cb():
    return AccuracyCircuitBreaker(
        critical_threshold=0.95,
        recovery_threshold=0.98,
        consecutive_bad_to_open=2,
        consecutive_good_to_close=2,
        recovery_timeout_s=999999,  # Disable timeout for tests
    )


# ──────────────────────────────────────────────────────────────────────────────
# Initial state
# ──────────────────────────────────────────────────────────────────────────────


class TestInitialState:
    def test_starts_closed(self, cb):
        assert cb.state == CBState.CLOSED

    def test_is_closed_property(self, cb):
        assert cb.is_closed
        assert not cb.is_open
        assert not cb.is_half_open


# ──────────────────────────────────────────────────────────────────────────────
# CLOSED → OPEN
# ──────────────────────────────────────────────────────────────────────────────


class TestClosedToOpen:
    def test_one_bad_window_does_not_open(self, cb):
        cb.record_window(make_window(0.941))
        assert cb.state == CBState.CLOSED

    def test_two_consecutive_bad_windows_opens(self, cb):
        cb.record_window(make_window(0.941, window_id=1))
        cb.record_window(make_window(0.943, window_id=2))
        assert cb.state == CBState.OPEN

    def test_one_good_window_resets_bad_counter(self, cb):
        cb.record_window(make_window(0.941, window_id=1))
        cb.record_window(make_window(0.989, window_id=2))  # Good — resets counter
        cb.record_window(make_window(0.941, window_id=3))  # Bad again
        assert cb.state == CBState.CLOSED  # Only 1 bad in this sequence

    def test_open_triggers_on_open_callback(self):
        triggered = []
        cb = AccuracyCircuitBreaker(
            consecutive_bad_to_open=2,
            recovery_timeout_s=999999,
            on_open=lambda: triggered.append(1),
        )
        cb.record_window(make_window(0.94, 1))
        cb.record_window(make_window(0.94, 2))
        assert triggered == [1]

    def test_transition_recorded_when_opening(self, cb):
        cb.record_window(make_window(0.94, 1))
        cb.record_window(make_window(0.94, 2))
        transitions = cb.transition_history()
        assert len(transitions) == 1
        assert transitions[0].from_state == CBState.CLOSED
        assert transitions[0].to_state == CBState.OPEN


# ──────────────────────────────────────────────────────────────────────────────
# OPEN → HALF_OPEN
# ──────────────────────────────────────────────────────────────────────────────


class TestOpenToHalfOpen:
    def test_manual_half_open(self, cb):
        # Trip the breaker
        cb.record_window(make_window(0.94, 1))
        cb.record_window(make_window(0.94, 2))
        assert cb.state == CBState.OPEN

        # Manual override
        cb.force_half_open(reason="post_mortem_complete")
        assert cb.state == CBState.HALF_OPEN

    def test_no_window_in_open_does_not_transition(self, cb):
        """With long timeout, OPEN stays OPEN without windows."""
        cb.record_window(make_window(0.94, 1))
        cb.record_window(make_window(0.94, 2))
        assert cb.state == CBState.OPEN
        # No additional windows — should stay OPEN
        assert cb.state == CBState.OPEN

    def test_timeout_transitions_to_half_open(self):
        """With short timeout, OPEN → HALF_OPEN after time elapses."""
        cb = AccuracyCircuitBreaker(
            consecutive_bad_to_open=2,
            recovery_timeout_s=0.01,  # Very short timeout
        )
        cb.record_window(make_window(0.94, 1))
        cb.record_window(make_window(0.94, 2))
        assert cb.state == CBState.OPEN

        time.sleep(0.05)  # Wait for timeout
        cb.record_window(make_window(0.99, 3))  # Triggers timeout check
        assert cb.state in (CBState.HALF_OPEN, CBState.CLOSED)


# ──────────────────────────────────────────────────────────────────────────────
# HALF_OPEN transitions
# ──────────────────────────────────────────────────────────────────────────────


class TestHalfOpen:
    def _open_breaker(self, cb):
        cb.record_window(make_window(0.94, 1))
        cb.record_window(make_window(0.94, 2))
        cb.force_half_open()
        return cb

    def test_two_good_windows_in_half_open_closes(self, cb):
        self._open_breaker(cb)
        cb.record_window(make_window(0.989, 3))
        cb.record_window(make_window(0.991, 4))
        assert cb.state == CBState.CLOSED

    def test_bad_window_in_half_open_reopens(self, cb):
        self._open_breaker(cb)
        cb.record_window(make_window(0.941, 3))  # Bad
        assert cb.state == CBState.OPEN

    def test_one_good_window_not_enough_to_close(self, cb):
        self._open_breaker(cb)
        cb.record_window(make_window(0.989, 3))  # Only 1 good window
        assert cb.state == CBState.HALF_OPEN

    def test_close_triggers_on_close_callback(self):
        closed = []
        cb = AccuracyCircuitBreaker(
            consecutive_bad_to_open=2,
            consecutive_good_to_close=2,
            recovery_timeout_s=999999,
            on_close=lambda: closed.append(1),
        )
        cb.record_window(make_window(0.94, 1))
        cb.record_window(make_window(0.94, 2))
        cb.force_half_open()
        cb.record_window(make_window(0.99, 3))
        cb.record_window(make_window(0.99, 4))
        assert closed == [1]


# ──────────────────────────────────────────────────────────────────────────────
# Full 2PM scenario
# ──────────────────────────────────────────────────────────────────────────────


class TestPMScenario:
    """Replay the 2:00 PM accuracy decay scenario from the spec."""

    def test_pm_scenario_full_state_machine(self):
        cb = AccuracyCircuitBreaker(
            critical_threshold=0.95,
            recovery_threshold=0.98,
            consecutive_bad_to_open=2,
            consecutive_good_to_close=2,
            recovery_timeout_s=999999,
        )

        # 13:00-13:45: stable
        for i, acc in enumerate([0.989, 0.987, 0.984, 0.979]):
            cb.record_window(make_window(acc, i+1))
        assert cb.state == CBState.CLOSED

        # 14:00: critical acc 0.948 — 1st bad window (T lowered externally)
        cb.record_window(make_window(0.948, 5))
        assert cb.state == CBState.CLOSED  # Not open yet — needs 2 consecutive

        # 14:15: critical acc 0.942 — 2nd consecutive bad window → OPEN
        cb.record_window(make_window(0.942, 6))
        assert cb.state == CBState.OPEN

        # 14:30-14:45: post-mortem runs, all VLM mode
        # Manual transition to HALF_OPEN after post-mortem
        cb.force_half_open(reason="post_mortem_complete")
        assert cb.state == CBState.HALF_OPEN

        # 15:00-15:15: recovery in HALF_OPEN
        cb.record_window(make_window(0.982, 9))
        cb.record_window(make_window(0.985, 10))
        assert cb.state == CBState.CLOSED


# ──────────────────────────────────────────────────────────────────────────────
# Alert level
# ──────────────────────────────────────────────────────────────────────────────


class TestAlertLevel:
    def test_ok_level(self, cb):
        assert cb.alert_level(0.99) == "OK"

    def test_warning_level(self, cb):
        assert cb.alert_level(0.955) == "WARNING"

    def test_critical_level(self, cb):
        assert cb.alert_level(0.941) == "CRITICAL"
