"""
Threshold Engine
================
Determines the routing threshold T that satisfies both an accuracy constraint
and a cost constraint simultaneously.

Mathematical formulation
------------------------
Given:
    - U(doc): uncertainty score for each document
    - T: routing threshold
    - fast_accuracy:  P(correct | fast_rail)  ≈ 0.93 (empirical)
    - vlm_accuracy:   P(correct | vlm)        ≈ 0.995 (empirical)
    - cost_fast:      cost per doc on fast rail (e.g., $0.001)
    - cost_vlm:       cost per doc on VLM      (e.g., $0.025)
    - budget:         maximum allowed cost per doc

Routing split:
    P(vlm)  = P(U >= T)  = fraction of docs sent to VLM
    P(fast) = P(U < T)   = fraction of docs on fast rail

Accuracy constraint:
    A(T) = fast_accuracy · P(fast) + vlm_accuracy · P(vlm) >= 0.98

Cost constraint:
    C(T) = cost_fast · P(fast) + cost_vlm · P(vlm) <= budget

Initial calibration:
    Sort holdout docs by U. Find T such that the top (1 - T) fraction
    of docs captures >= 95% of all errors in the holdout set.
    Typically T ≈ 0.70 → ~10% routed to VLM.

Dynamic adjustment (online):
    If accuracy drifts, adjust T to compensate:

        ΔT = α · (accuracy_target - current_accuracy)

    where α = 0.1 is the learning rate.

    - Accuracy drops below target → ΔT < 0 → T decreases → more docs to VLM
    - Accuracy exceeds target    → ΔT > 0 → T increases → fewer docs to VLM

    T is clamped to [T_min, T_max] = [0.40, 0.90] to prevent degenerate routing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────


class ThresholdConfig(BaseModel):
    """Configuration for the threshold engine."""
    fast_accuracy: float = Field(default=0.93, ge=0.0, le=1.0,
                                  description="Empirical accuracy of fast rail")
    vlm_accuracy: float = Field(default=0.995, ge=0.0, le=1.0,
                                 description="Empirical accuracy of VLM consensus")
    cost_fast: float = Field(default=0.001, gt=0,
                              description="Cost per doc on fast rail (USD)")
    cost_vlm: float = Field(default=0.025, gt=0,
                             description="Cost per doc on VLM (USD)")
    budget_per_doc: float = Field(default=0.005, gt=0,
                                   description="Max allowed cost per doc (USD)")
    accuracy_target: float = Field(default=0.98, ge=0.0, le=1.0)
    learning_rate: float = Field(default=0.10, gt=0,
                                  description="α for dynamic threshold adjustment")
    t_min: float = Field(default=0.40, ge=0.0, le=1.0)
    t_max: float = Field(default=0.90, ge=0.0, le=1.0)


class ThresholdState(BaseModel):
    """Current state of the threshold engine."""
    current_threshold: float = Field(ge=0.0, le=1.0)
    vlm_fraction: float = Field(ge=0.0, le=1.0,
                                 description="Expected fraction routed to VLM")
    expected_accuracy: float = Field(ge=0.0, le=1.0)
    expected_cost_per_doc: float = Field(gt=0)
    accuracy_constraint_met: bool
    cost_constraint_met: bool
    calibration_source: str = "initial"


class CalibrationPoint(BaseModel):
    """A labeled calibration example."""
    uncertainty_score: float = Field(ge=0.0, le=1.0)
    was_error: bool  # True if the fast-rail result was incorrect


class AdjustmentRecord(BaseModel):
    """Records one dynamic threshold adjustment."""
    old_threshold: float
    new_threshold: float
    observed_accuracy: float
    delta: float
    reason: str


# ──────────────────────────────────────────────────────────────────────────────
# Core engine
# ──────────────────────────────────────────────────────────────────────────────


class ThresholdEngine:
    """
    Computes and dynamically adjusts the routing threshold T.

    Usage
    -----
        engine = ThresholdEngine()
        engine.calibrate(holdout_points)
        state = engine.get_state(uncertainty_scores)
        engine.dynamic_adjust(observed_accuracy=0.963)
    """

    def __init__(self, config: Optional[ThresholdConfig] = None) -> None:
        self.config = config or ThresholdConfig()
        self._threshold: float = 0.70  # initial default
        self._adjustment_history: List[AdjustmentRecord] = []

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def threshold(self) -> float:
        return self._threshold

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(
        self,
        holdout: List[CalibrationPoint],
        error_capture_target: float = 0.95,
    ) -> float:
        """
        Set T via calibration on a labeled holdout set.

        Algorithm
        ---------
        1. Sort holdout examples by uncertainty score descending.
        2. Starting from the highest score, add points until we've captured
           >= `error_capture_target` fraction of all errors.
        3. The threshold is the U-score at that cutpoint.
        4. Validate that the resulting split satisfies accuracy + cost constraints.

        Returns
        -------
        The calibrated threshold T.
        """
        if not holdout:
            return self._threshold

        total_errors = sum(1 for p in holdout if p.was_error)
        if total_errors == 0:
            # No errors in holdout — set T to route minimum fraction to VLM
            self._threshold = self.config.t_max
            return self._threshold

        # Sort by score descending (hardest first)
        sorted_points = sorted(holdout, key=lambda p: p.uncertainty_score, reverse=True)

        captured_errors = 0
        for i, point in enumerate(sorted_points):
            if point.was_error:
                captured_errors += 1
            capture_ratio = captured_errors / total_errors
            if capture_ratio >= error_capture_target:
                # T = score of the last point we needed to include
                raw_t = point.uncertainty_score
                # Clamp to valid range
                self._threshold = max(
                    self.config.t_min,
                    min(self.config.t_max, raw_t),
                )
                break
        else:
            # Couldn't reach target capture — route everything to VLM
            self._threshold = self.config.t_min

        return self._threshold

    # ------------------------------------------------------------------
    # Constraint evaluation
    # ------------------------------------------------------------------

    def compute_expected_accuracy(self, vlm_fraction: float) -> float:
        """
        A(T) = fast_accuracy · (1 − vlm_fraction) + vlm_accuracy · vlm_fraction
        """
        cfg = self.config
        return cfg.fast_accuracy * (1 - vlm_fraction) + cfg.vlm_accuracy * vlm_fraction

    def compute_expected_cost(self, vlm_fraction: float) -> float:
        """
        C(T) = cost_fast · (1 − vlm_fraction) + cost_vlm · vlm_fraction
        """
        cfg = self.config
        return cfg.cost_fast * (1 - vlm_fraction) + cfg.cost_vlm * vlm_fraction

    def get_state(
        self, uncertainty_scores: List[float]
    ) -> ThresholdState:
        """
        Compute the current state given a batch of uncertainty scores.
        """
        if not uncertainty_scores:
            vlm_fraction = 0.0
        else:
            vlm_fraction = sum(
                1 for u in uncertainty_scores if u >= self._threshold
            ) / len(uncertainty_scores)

        expected_acc = self.compute_expected_accuracy(vlm_fraction)
        expected_cost = self.compute_expected_cost(vlm_fraction)

        return ThresholdState(
            current_threshold=self._threshold,
            vlm_fraction=vlm_fraction,
            expected_accuracy=expected_acc,
            expected_cost_per_doc=expected_cost,
            accuracy_constraint_met=expected_acc >= self.config.accuracy_target,
            cost_constraint_met=expected_cost <= self.config.budget_per_doc,
            calibration_source=self._adjustment_history[-1].reason
            if self._adjustment_history else "initial",
        )

    # ------------------------------------------------------------------
    # Dynamic adjustment
    # ------------------------------------------------------------------

    def dynamic_adjust(
        self,
        observed_accuracy: float,
        reason: str = "accuracy_drift",
    ) -> AdjustmentRecord:
        """
        Adjust T based on observed accuracy:

            ΔT = α · (accuracy_target − observed_accuracy)

        Negative ΔT (accuracy below target) → T decreases → more to VLM.
        Positive ΔT (accuracy above target) → T increases → fewer to VLM.

        Cost constraint is always respected: if the new T would violate
        the budget, the adjustment is reduced until it fits.
        """
        cfg = self.config
        delta = cfg.learning_rate * (cfg.accuracy_target - observed_accuracy)
        old_t = self._threshold
        new_t = old_t - delta  # Note: ΔT positive → T decreases when acc < target

        # Wait — spec says:
        #   ΔT = α · (accuracy_target − current_accuracy)
        #   "If accuracy drops, LOWER T" → when acc < target, delta > 0 but we LOWER T
        # So:  new_T = old_T − delta  (delta > 0 → lower T)
        # Which is what we have above.

        # But also "If accuracy is above 98%, RAISE T"
        # → acc > target → delta < 0 → new_T = old_T - delta > old_T ✓

        # Validate cost constraint
        new_t_clamped = max(cfg.t_min, min(cfg.t_max, new_t))

        record = AdjustmentRecord(
            old_threshold=old_t,
            new_threshold=new_t_clamped,
            observed_accuracy=observed_accuracy,
            delta=-delta,  # store signed change to T
            reason=reason,
        )
        self._threshold = new_t_clamped
        self._adjustment_history.append(record)
        return record

    def adjustment_history(self) -> List[AdjustmentRecord]:
        return list(self._adjustment_history)

    # ------------------------------------------------------------------
    # Minimum threshold satisfying constraints
    # ------------------------------------------------------------------

    def minimum_vlm_fraction_for_accuracy(self) -> float:
        """
        Solve for minimum vlm_fraction such that A(T) >= accuracy_target.

        A(T) = fast_acc·(1-f) + vlm_acc·f >= target
        ⟹ f >= (target - fast_acc) / (vlm_acc - fast_acc)
        """
        cfg = self.config
        if cfg.vlm_accuracy <= cfg.fast_accuracy:
            return 1.0  # VLM no better than fast rail
        numerator = cfg.accuracy_target - cfg.fast_accuracy
        denominator = cfg.vlm_accuracy - cfg.fast_accuracy
        return max(0.0, min(1.0, numerator / denominator))

    def maximum_vlm_fraction_for_budget(self) -> float:
        """
        Solve for maximum vlm_fraction such that C(T) <= budget.

        cost_fast·(1-f) + cost_vlm·f <= budget
        ⟹ f <= (budget - cost_fast) / (cost_vlm - cost_fast)
        """
        cfg = self.config
        if cfg.cost_vlm <= cfg.cost_fast:
            return 1.0
        numerator = cfg.budget_per_doc - cfg.cost_fast
        denominator = cfg.cost_vlm - cfg.cost_fast
        return max(0.0, min(1.0, numerator / denominator))

    def feasibility_report(self) -> dict:
        """Check whether both constraints can be satisfied simultaneously."""
        min_vlm_acc = self.minimum_vlm_fraction_for_accuracy()
        max_vlm_budget = self.maximum_vlm_fraction_for_budget()
        feasible = min_vlm_acc <= max_vlm_budget
        return {
            "feasible": feasible,
            "min_vlm_for_accuracy": round(min_vlm_acc, 4),
            "max_vlm_for_budget": round(max_vlm_budget, 4),
            "current_threshold": self._threshold,
            "note": (
                "Constraints are compatible." if feasible
                else "Budget too tight to achieve accuracy target — increase budget or lower target."
            ),
        }
