"""
Langfuse Tracker
================
Real-time accuracy and cost monitoring.

Production mode: connects to Langfuse SDK.
Simulation mode (default): in-memory store, no external dependencies.

Metrics tracked per 15-minute window:
  - accuracy        : % docs passing downstream validation
  - avg_uncertainty : mean U-score of processed docs
  - vlm_ratio       : % routed to VLM (target ~10%)
  - avg_latency_ms  : mean processing latency
  - cost_per_doc    : average cost

Production integration:
    from langfuse import Langfuse
    lf = Langfuse(public_key=..., secret_key=..., host=...)
    trace = lf.trace(name="claim_adjudication", ...)
    span = trace.span(name="fast_rail", ...)
    span.end(output=result.model_dump())
    lf.score(name="accuracy", value=1.0 if correct else 0.0, ...)
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# ──────────────────────────────────────────────────────────────────────────────
# Auto-detect Langfuse
# ──────────────────────────────────────────────────────────────────────────────
try:
    import langfuse as _lf_module
    _LANGFUSE_AVAILABLE = True
except ImportError:
    _LANGFUSE_AVAILABLE = False


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────


class TraceRecord(BaseModel):
    """One document processing event."""
    trace_id: str
    document_id: str
    pipeline: str          # 'fast_rail' | 'vlm_consensus' | 'manual_review'
    uncertainty_score: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)
    passed_validation: bool
    timestamp: float = Field(default_factory=time.time)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class WindowMetrics(BaseModel):
    """Aggregated metrics for one 15-minute window."""
    window_id: int
    window_start: float
    window_end: float
    doc_count: int
    accuracy: float = Field(ge=0.0, le=1.0)
    avg_uncertainty: float = Field(ge=0.0, le=1.0)
    vlm_ratio: float = Field(ge=0.0, le=1.0)
    avg_latency_ms: float = Field(ge=0.0)
    cost_per_doc_usd: float = Field(ge=0.0)
    total_cost_usd: float = Field(ge=0.0)
    alert_level: str = "OK"  # 'OK' | 'WARNING' | 'CRITICAL'


# ──────────────────────────────────────────────────────────────────────────────
# Tracker
# ──────────────────────────────────────────────────────────────────────────────


class LangfuseTracker:
    """
    Tracks pipeline events and computes windowed accuracy metrics.

    Parameters
    ----------
    window_seconds     : Length of one metric window (default 900 = 15 min)
    use_langfuse       : Force Langfuse on/off; None = auto-detect
    langfuse_kwargs    : Kwargs passed to Langfuse(...) constructor
    """

    def __init__(
        self,
        window_seconds: float = 900.0,
        use_langfuse: Optional[bool] = None,
        **langfuse_kwargs: Any,
    ) -> None:
        self.window_seconds = window_seconds
        self._traces: List[TraceRecord] = []
        self._windows: List[WindowMetrics] = []
        self._window_counter: int = 0
        self._current_window_start: float = time.time()

        # Langfuse setup
        use_lf = use_langfuse if use_langfuse is not None else _LANGFUSE_AVAILABLE
        self._lf = None
        if use_lf and _LANGFUSE_AVAILABLE:
            try:
                self._lf = _lf_module.Langfuse(**langfuse_kwargs)  # type: ignore
            except Exception:
                self._lf = None

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(self, trace: TraceRecord) -> None:
        """Record one document processing event."""
        self._traces.append(trace)
        if self._lf:
            self._forward_to_langfuse(trace)
        self._maybe_close_window(trace.timestamp)

    def record_batch(self, traces: List[TraceRecord]) -> None:
        for t in traces:
            self.record(t)

    # ------------------------------------------------------------------
    # Window management
    # ------------------------------------------------------------------

    def _maybe_close_window(self, current_ts: float) -> None:
        """Close the current window if enough time has elapsed."""
        if current_ts - self._current_window_start >= self.window_seconds:
            self._close_window(current_ts)
            self._current_window_start = current_ts

    def close_window_now(self) -> Optional[WindowMetrics]:
        """Manually flush the current window (useful for testing)."""
        if not self._traces:
            return None
        now = time.time()
        self._close_window(now)
        self._current_window_start = now
        return self._windows[-1] if self._windows else None

    def _close_window(self, end_ts: float) -> WindowMetrics:
        """Aggregate all traces since the last window close."""
        window_traces = [
            t for t in self._traces
            if t.timestamp >= self._current_window_start
        ]

        if not window_traces:
            metrics = WindowMetrics(
                window_id=self._window_counter,
                window_start=self._current_window_start,
                window_end=end_ts,
                doc_count=0,
                accuracy=1.0,
                avg_uncertainty=0.0,
                vlm_ratio=0.0,
                avg_latency_ms=0.0,
                cost_per_doc_usd=0.0,
                total_cost_usd=0.0,
                alert_level="OK",
            )
        else:
            n = len(window_traces)
            accuracy = sum(1 for t in window_traces if t.passed_validation) / n
            avg_u = sum(t.uncertainty_score for t in window_traces) / n
            vlm_ratio = sum(1 for t in window_traces if t.pipeline == "vlm_consensus") / n
            avg_lat = sum(t.latency_ms for t in window_traces) / n
            total_cost = sum(t.cost_usd for t in window_traces)

            alert = (
                "CRITICAL" if accuracy < 0.95
                else "WARNING" if accuracy < 0.96
                else "OK"
            )

            metrics = WindowMetrics(
                window_id=self._window_counter,
                window_start=self._current_window_start,
                window_end=end_ts,
                doc_count=n,
                accuracy=round(accuracy, 6),
                avg_uncertainty=round(avg_u, 6),
                vlm_ratio=round(vlm_ratio, 6),
                avg_latency_ms=round(avg_lat, 2),
                cost_per_doc_usd=round(total_cost / n, 6),
                total_cost_usd=round(total_cost, 4),
                alert_level=alert,
            )

        self._windows.append(metrics)
        self._window_counter += 1
        return metrics

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def latest_window(self) -> Optional[WindowMetrics]:
        return self._windows[-1] if self._windows else None

    def windows(self) -> List[WindowMetrics]:
        return list(self._windows)

    def recent_accuracy(self, n_windows: int = 4) -> Optional[float]:
        """Mean accuracy over the last n completed windows."""
        recent = self._windows[-n_windows:]
        if not recent:
            return None
        return sum(w.accuracy for w in recent) / len(recent)

    def all_traces(self) -> List[TraceRecord]:
        return list(self._traces)

    # ------------------------------------------------------------------
    # Langfuse forwarding
    # ------------------------------------------------------------------

    def _forward_to_langfuse(self, trace: TraceRecord) -> None:
        """
        Forward a trace record to Langfuse.

        Production pattern:
            lf_trace = self._lf.trace(
                name="insurance_claim",
                id=trace.trace_id,
                metadata={"document_id": trace.document_id, ...},
            )
            lf_trace.score(
                name="validation_passed",
                value=1.0 if trace.passed_validation else 0.0,
            )
        """
        if not self._lf:
            return
        try:
            lf_trace = self._lf.trace(  # type: ignore
                name="insurance_claim",
                id=trace.trace_id,
                metadata={
                    "document_id": trace.document_id,
                    "pipeline": trace.pipeline,
                    "uncertainty_score": trace.uncertainty_score,
                    "latency_ms": trace.latency_ms,
                    "cost_usd": trace.cost_usd,
                },
            )
            lf_trace.score(
                name="validation_passed",
                value=1.0 if trace.passed_validation else 0.0,
            )
        except Exception:
            pass  # Never let Langfuse errors affect the pipeline
