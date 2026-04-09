"""
Accuracy Decay Detector
========================
Detects accuracy drift over rolling time windows and classifies it.

Detection logic
---------------
  1. Maintain a rolling buffer of the last N window accuracy values.
  2. Compute the slope of a linear fit: dy/dt over the buffer.
  3. If slope < -decay_rate_threshold → DEGRADING
  4. Classify current level: HEALTHY / WARNING / CRITICAL

Rolling window smoothing:
  Exponential weighted moving average (EWMA) with α = 0.3:
    EMA_t = α·acc_t + (1−α)·EMA_{t-1}
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.monitoring.langfuse_tracker import WindowMetrics


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────


class DecayStatus(str):
    HEALTHY = "HEALTHY"
    DEGRADING = "DEGRADING"
    CRITICAL = "CRITICAL"


class DecayReport(BaseModel):
    current_accuracy: float = Field(ge=0.0, le=1.0)
    ema_accuracy: float = Field(ge=0.0, le=1.0)
    status: str  # HEALTHY | DEGRADING | CRITICAL
    slope: float  # accuracy change per window (negative = degrading)
    windows_analyzed: int
    recommendation: str
    threshold_adjustment: float = 0.0  # ΔT to apply


# ──────────────────────────────────────────────────────────────────────────────
# Detector
# ──────────────────────────────────────────────────────────────────────────────


class AccuracyDecayDetector:
    """
    Detects accuracy decay patterns in real-time window metrics.

    Parameters
    ----------
    buffer_size         : Number of windows to keep in rolling buffer (default 8)
    ema_alpha           : EWMA smoothing factor α ∈ (0,1] (default 0.3)
    decay_slope_threshold : Min slope (negative) to classify as DEGRADING
    critical_level      : Accuracy below this → CRITICAL regardless of slope
    warning_level       : Accuracy below this → WARNING
    """

    def __init__(
        self,
        buffer_size: int = 8,
        ema_alpha: float = 0.3,
        decay_slope_threshold: float = -0.005,  # -0.5% per window
        critical_level: float = 0.950,
        warning_level: float = 0.960,
    ) -> None:
        self.buffer_size = buffer_size
        self.ema_alpha = ema_alpha
        self.decay_slope_threshold = decay_slope_threshold
        self.critical_level = critical_level
        self.warning_level = warning_level

        self._accuracy_buffer: Deque[float] = deque(maxlen=buffer_size)
        self._ema: Optional[float] = None

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------

    def update(self, window: WindowMetrics) -> DecayReport:
        """Process one new window and return a decay report."""
        acc = window.accuracy
        self._accuracy_buffer.append(acc)
        self._ema = self._compute_ema(acc)

        slope = self._estimate_slope()
        status = self._classify(acc, slope)
        recommendation, delta_t = self._recommend(status, acc)

        return DecayReport(
            current_accuracy=round(acc, 6),
            ema_accuracy=round(self._ema, 6),
            status=status,
            slope=round(slope, 6),
            windows_analyzed=len(self._accuracy_buffer),
            recommendation=recommendation,
            threshold_adjustment=round(delta_t, 4),
        )

    def current_ema(self) -> Optional[float]:
        return self._ema

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_ema(self, new_value: float) -> float:
        """EMA_t = α·x_t + (1−α)·EMA_{t-1}"""
        if self._ema is None:
            return new_value
        return self.ema_alpha * new_value + (1 - self.ema_alpha) * self._ema

    def _estimate_slope(self) -> float:
        """
        Estimate accuracy trend (slope) using ordinary least squares.

        For the sequence [a_0, a_1, ..., a_{n-1}]:
            x_i = i (time index)
            slope = Σ(x_i - x̄)(a_i - ā) / Σ(x_i - x̄)²

        Returns slope in units of accuracy-per-window.
        """
        buf = list(self._accuracy_buffer)
        n = len(buf)
        if n < 2:
            return 0.0

        x_mean = (n - 1) / 2.0
        a_mean = sum(buf) / n

        numerator = sum((i - x_mean) * (a - a_mean) for i, a in enumerate(buf))
        denominator = sum((i - x_mean) ** 2 for i in range(n))

        if denominator == 0:
            return 0.0
        return numerator / denominator

    def _classify(self, accuracy: float, slope: float) -> str:
        if accuracy < self.critical_level:
            return "CRITICAL"
        if accuracy < self.warning_level or slope < self.decay_slope_threshold:
            return "DEGRADING"
        return "HEALTHY"

    def _recommend(self, status: str, accuracy: float) -> Tuple[str, float]:
        """
        Returns (recommendation_text, delta_T).

        delta_T < 0 means lower the threshold (send more to VLM).
        delta_T > 0 means raise the threshold (send fewer to VLM).
        """
        if status == "CRITICAL":
            return (
                "Accuracy below critical threshold. "
                "Circuit breaker should trip to OPEN. "
                "Route ALL documents through VLM consensus.",
                -0.10,  # Aggressive threshold drop
            )
        if status == "DEGRADING":
            return (
                "Accuracy trending downward. "
                "Lower routing threshold T by 0.05 to route more docs to VLM.",
                -0.05,
            )
        return ("Accuracy healthy. No action required.", 0.0)
