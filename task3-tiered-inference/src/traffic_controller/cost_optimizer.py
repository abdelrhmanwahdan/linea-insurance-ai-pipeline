"""
Cost Optimizer
==============
Balances accuracy target against cost budget at 100k docs/day scale.

Key insight
-----------
At 100k docs/day:
  - 100% fast rail  : $0.001 × 100,000 = $100/day
  - 10% VLM         : $0.001 × 90,000 + $0.025 × 10,000 = $90 + $250 = $340/day
  - 100% VLM        : $0.025 × 100,000 = $2,500/day

So routing 10% to VLM costs 3.4× more than fast-only, but 7.4× less than all-VLM.
The optimizer finds the cheapest routing ratio that still meets the accuracy target.

Cost model
----------
    total_daily_cost(f) = docs_per_day · [cost_fast·(1−f) + cost_vlm·f]

where f = fraction routed to VLM.

Accuracy model
--------------
    A(f) = fast_accuracy·(1−f) + vlm_accuracy·f

We want:
    min f  subject to  A(f) >= accuracy_target

Closed-form solution:
    f* = max(0, (accuracy_target − fast_accuracy) / (vlm_accuracy − fast_accuracy))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from src.traffic_controller.threshold_engine import ThresholdConfig


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────


class CostScenario(BaseModel):
    """A routing scenario evaluated by the optimizer."""
    label: str
    vlm_fraction: float = Field(ge=0.0, le=1.0)
    docs_per_day: int = Field(default=100_000, gt=0)
    daily_cost_usd: float
    expected_accuracy: float = Field(ge=0.0, le=1.0)
    accuracy_target_met: bool
    cost_per_doc_usd: float


class OptimizationResult(BaseModel):
    """Output of the cost optimizer."""
    optimal_vlm_fraction: float = Field(ge=0.0, le=1.0)
    optimal_daily_cost_usd: float
    optimal_cost_per_doc_usd: float
    expected_accuracy: float
    accuracy_target: float
    cost_saving_vs_all_vlm_usd: float
    cost_saving_pct: float
    scenarios: List[CostScenario] = Field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# Optimizer
# ──────────────────────────────────────────────────────────────────────────────


class CostOptimizer:
    """
    Finds the minimum VLM fraction that achieves the accuracy target,
    and quantifies the cost saving vs. routing everything to VLM.
    """

    def __init__(
        self,
        config: Optional[ThresholdConfig] = None,
        docs_per_day: int = 100_000,
    ) -> None:
        self.config = config or ThresholdConfig()
        self.docs_per_day = docs_per_day

    # ------------------------------------------------------------------
    # Core optimization
    # ------------------------------------------------------------------

    def optimize(self) -> OptimizationResult:
        """
        Find the minimum-cost routing that meets the accuracy target.

        Returns an OptimizationResult with the optimal fraction and
        comparison scenarios.
        """
        cfg = self.config

        # Minimum fraction to meet accuracy constraint
        f_star = self._min_vlm_fraction()

        optimal_cost_per_doc = (
            cfg.cost_fast * (1 - f_star) + cfg.cost_vlm * f_star
        )
        optimal_daily = optimal_cost_per_doc * self.docs_per_day
        optimal_acc = cfg.fast_accuracy * (1 - f_star) + cfg.vlm_accuracy * f_star

        # Baseline: all-VLM cost
        all_vlm_daily = cfg.cost_vlm * self.docs_per_day

        saving = all_vlm_daily - optimal_daily
        saving_pct = saving / all_vlm_daily * 100

        # Generate comparison scenarios
        scenarios = self._comparison_scenarios()

        return OptimizationResult(
            optimal_vlm_fraction=round(f_star, 4),
            optimal_daily_cost_usd=round(optimal_daily, 2),
            optimal_cost_per_doc_usd=round(optimal_cost_per_doc, 6),
            expected_accuracy=round(optimal_acc, 6),
            accuracy_target=cfg.accuracy_target,
            cost_saving_vs_all_vlm_usd=round(saving, 2),
            cost_saving_pct=round(saving_pct, 2),
            scenarios=scenarios,
        )

    def _min_vlm_fraction(self) -> float:
        """
        f* = max(0, (target − fast_acc) / (vlm_acc − fast_acc))
        Clamped to [0, 1].
        """
        cfg = self.config
        if cfg.vlm_accuracy <= cfg.fast_accuracy:
            return 1.0  # VLM no better — must route everything
        num = cfg.accuracy_target - cfg.fast_accuracy
        den = cfg.vlm_accuracy - cfg.fast_accuracy
        return max(0.0, min(1.0, num / den))

    def _comparison_scenarios(self) -> List[CostScenario]:
        cfg = self.config
        fractions = [0.0, 0.05, 0.10, 0.15, 0.20, 0.50, 1.0]
        scenarios = []
        for f in fractions:
            cost_per_doc = cfg.cost_fast * (1 - f) + cfg.cost_vlm * f
            daily = cost_per_doc * self.docs_per_day
            acc = cfg.fast_accuracy * (1 - f) + cfg.vlm_accuracy * f
            label = (
                "all_fast_rail" if f == 0.0
                else f"vlm_{int(f*100):03d}pct"
            )
            scenarios.append(CostScenario(
                label=label,
                vlm_fraction=f,
                docs_per_day=self.docs_per_day,
                daily_cost_usd=round(daily, 2),
                expected_accuracy=round(acc, 6),
                accuracy_target_met=acc >= cfg.accuracy_target,
                cost_per_doc_usd=round(cost_per_doc, 6),
            ))
        return scenarios

    # ------------------------------------------------------------------
    # Budget-driven threshold
    # ------------------------------------------------------------------

    def vlm_fraction_for_budget(self, budget_per_day: float) -> float:
        """
        Find max VLM fraction that fits within daily budget.

        total_cost(f) = docs·[cost_fast·(1−f) + cost_vlm·f] <= budget
        ⟹ f <= (budget/docs − cost_fast) / (cost_vlm − cost_fast)
        """
        cfg = self.config
        cost_per_doc_budget = budget_per_day / self.docs_per_day
        if cfg.cost_vlm <= cfg.cost_fast:
            return 1.0
        num = cost_per_doc_budget - cfg.cost_fast
        den = cfg.cost_vlm - cfg.cost_fast
        return max(0.0, min(1.0, num / den))

    # ------------------------------------------------------------------
    # Cost report
    # ------------------------------------------------------------------

    def daily_cost_report(self, vlm_fraction: float) -> Dict[str, float]:
        """Human-readable daily cost breakdown."""
        cfg = self.config
        fast_count = int(self.docs_per_day * (1 - vlm_fraction))
        vlm_count = int(self.docs_per_day * vlm_fraction)
        fast_cost = fast_count * cfg.cost_fast
        vlm_cost = vlm_count * cfg.cost_vlm
        total = fast_cost + vlm_cost
        all_vlm_baseline = self.docs_per_day * cfg.cost_vlm

        return {
            "docs_per_day": self.docs_per_day,
            "vlm_fraction": vlm_fraction,
            "fast_rail_docs": fast_count,
            "vlm_docs": vlm_count,
            "fast_rail_cost_usd": round(fast_cost, 2),
            "vlm_cost_usd": round(vlm_cost, 2),
            "total_daily_cost_usd": round(total, 2),
            "all_vlm_baseline_usd": round(all_vlm_baseline, 2),
            "savings_vs_all_vlm_usd": round(all_vlm_baseline - total, 2),
            "savings_pct": round((all_vlm_baseline - total) / all_vlm_baseline * 100, 1),
        }
