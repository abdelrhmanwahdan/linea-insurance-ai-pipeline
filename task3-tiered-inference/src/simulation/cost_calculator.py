"""
Cost Calculator
===============
Calculates processing cost at different VLM routing ratios for 100k docs/day scale.
"""

from __future__ import annotations

from typing import Dict, List

from src.traffic_controller.threshold_engine import ThresholdConfig


def cost_table(
    config: ThresholdConfig | None = None,
    docs_per_day: int = 100_000,
) -> List[Dict[str, object]]:
    """
    Produce a cost comparison table for VLM fractions from 0% to 100%.

    Returns a list of dicts with keys:
      vlm_pct, fast_docs, vlm_docs, fast_cost, vlm_cost, total_cost,
      annual_cost, expected_accuracy, accuracy_target_met
    """
    cfg = config or ThresholdConfig()
    rows = []

    for vlm_pct in range(0, 105, 5):
        f = vlm_pct / 100
        fast_docs = int(docs_per_day * (1 - f))
        vlm_docs = int(docs_per_day * f)
        fast_cost = fast_docs * cfg.cost_fast
        vlm_cost = vlm_docs * cfg.cost_vlm
        total = fast_cost + vlm_cost
        acc = cfg.fast_accuracy * (1 - f) + cfg.vlm_accuracy * f

        rows.append({
            "vlm_pct": vlm_pct,
            "fast_docs": fast_docs,
            "vlm_docs": vlm_docs,
            "fast_cost_usd": round(fast_cost, 2),
            "vlm_cost_usd": round(vlm_cost, 2),
            "total_daily_cost_usd": round(total, 2),
            "annual_cost_usd": round(total * 365, 0),
            "expected_accuracy": round(acc, 6),
            "accuracy_target_met": acc >= cfg.accuracy_target,
        })

    return rows


def breakeven_vlm_fraction(
    config: ThresholdConfig | None = None,
) -> float:
    """Minimum VLM fraction to meet accuracy target."""
    cfg = config or ThresholdConfig()
    if cfg.vlm_accuracy <= cfg.fast_accuracy:
        return 1.0
    return max(
        0.0,
        min(
            1.0,
            (cfg.accuracy_target - cfg.fast_accuracy) / (cfg.vlm_accuracy - cfg.fast_accuracy),
        ),
    )
