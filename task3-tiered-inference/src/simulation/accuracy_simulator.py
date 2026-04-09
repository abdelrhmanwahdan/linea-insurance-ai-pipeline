"""
Accuracy Simulator
==================
Simulates accuracy over time windows, including decay events and recovery.

Used to test the circuit breaker and monitoring logic without a live pipeline.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Tuple

from src.monitoring.circuit_breaker import AccuracyWindow


@dataclass
class SimulatedWindow:
    window: AccuracyWindow
    scenario_note: str = ""


class AccuracySimulator:
    """
    Generates a sequence of AccuracyWindow objects following a configurable pattern.

    Scenarios
    ---------
    'stable'       : Accuracy stays near target with small Gaussian noise
    'decay'        : Accuracy decays over N steps then recovers
    'sudden_drop'  : Accuracy drops suddenly at step K then recovers
    'scenario_file': Replay a JSON scenario file (e.g., decay_scenario.json)
    """

    def __init__(
        self,
        base_accuracy: float = 0.987,
        noise_std: float = 0.003,
        rng_seed: Optional[int] = 42,
        docs_per_window: int = 1250,
    ) -> None:
        self.base_accuracy = base_accuracy
        self.noise_std = noise_std
        self.docs_per_window = docs_per_window
        self._rng = random.Random(rng_seed)
        self._window_counter = 0

    # ------------------------------------------------------------------
    # Generators
    # ------------------------------------------------------------------

    def stable(self, n_windows: int = 10) -> List[SimulatedWindow]:
        """Generate windows with stable accuracy around base_accuracy."""
        results = []
        for _ in range(n_windows):
            acc = self._clamp(self.base_accuracy + self._rng.gauss(0, self.noise_std))
            results.append(self._make(acc))
        return results

    def decay_then_recover(
        self,
        decay_start: int = 4,
        decay_rate: float = 0.012,
        floor: float = 0.942,
        recovery_start: int = 7,
        n_windows: int = 12,
    ) -> List[SimulatedWindow]:
        """
        Simulate accuracy decaying then recovering after intervention.

        decay_start  : Window index where decay begins
        decay_rate   : Accuracy dropped per window during decay
        floor        : Minimum accuracy during decay
        recovery_start: Window index where recovery begins (e.g., after CB fixes it)
        """
        results = []
        current_acc = self.base_accuracy

        for i in range(n_windows):
            if i < decay_start:
                acc = self._clamp(self.base_accuracy + self._rng.gauss(0, self.noise_std))
                note = "stable"
            elif i < recovery_start:
                current_acc = max(floor, current_acc - decay_rate)
                acc = self._clamp(current_acc + self._rng.gauss(0, self.noise_std * 0.5))
                note = "decaying" if i == decay_start else "degraded"
                if i == decay_start:
                    note = "decay_start"
            else:
                # Recovery — linearly interpolate back to base
                steps_into_recovery = i - recovery_start
                target = min(self.base_accuracy, floor + steps_into_recovery * 0.015)
                current_acc = min(self.base_accuracy, current_acc + 0.01)
                acc = self._clamp(target + self._rng.gauss(0, self.noise_std))
                note = "recovering"
                if current_acc >= self.base_accuracy:
                    note = "recovered"

            results.append(self._make(acc, note))

        return results

    def sudden_drop(
        self,
        drop_at: int = 5,
        drop_to: float = 0.934,
        n_windows: int = 12,
    ) -> List[SimulatedWindow]:
        """Simulate a sudden accuracy drop at a specific window."""
        results = []
        for i in range(n_windows):
            if i == drop_at:
                acc = drop_to
                note = "sudden_drop"
            elif i > drop_at:
                # Gradual recovery
                steps = i - drop_at
                acc = self._clamp(
                    min(self.base_accuracy, drop_to + steps * 0.01)
                    + self._rng.gauss(0, self.noise_std)
                )
                note = "recovering"
            else:
                acc = self._clamp(self.base_accuracy + self._rng.gauss(0, self.noise_std))
                note = "stable"
            results.append(self._make(acc, note))
        return results

    def from_scenario(self, scenario_data: dict) -> List[SimulatedWindow]:
        """Replay a loaded JSON scenario file."""
        results = []
        for w in scenario_data.get("windows", []):
            window = AccuracyWindow(
                window_id=w["window_id"],
                accuracy=w["accuracy"],
                doc_count=w.get("doc_count", self.docs_per_window),
                vlm_fraction=w.get("vlm_ratio", 0.1),
            )
            note = w.get("event", w.get("alert_level", ""))
            results.append(SimulatedWindow(window=window, scenario_note=note))
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make(self, accuracy: float, note: str = "") -> SimulatedWindow:
        self._window_counter += 1
        window = AccuracyWindow(
            window_id=self._window_counter,
            accuracy=round(accuracy, 6),
            doc_count=self.docs_per_window
            + self._rng.randint(-50, 50),
            vlm_fraction=round(0.10 + abs(self._rng.gauss(0, 0.02)), 4),
        )
        return SimulatedWindow(window=window, scenario_note=note)

    @staticmethod
    def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, value))
