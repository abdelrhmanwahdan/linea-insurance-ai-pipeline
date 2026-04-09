"""
Traffic Router
==============
Routes documents to the appropriate pipeline based on uncertainty score.

Decision rule
-------------
    U(doc) <  T  →  fast_rail   (standard OCR + RAG, cheap)
    U(doc) >= T  →  vlm_consensus (multi-VLM voting, expensive)

The router also handles circuit-breaker overrides:
    - When CB is OPEN:      all docs → vlm_consensus
    - When CB is HALF_OPEN: alternating 50/50 split
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.traffic_controller.uncertainty_scorer import (
    DocumentFeatures,
    UncertaintyScore,
    UncertaintyScorer,
)
from src.traffic_controller.threshold_engine import ThresholdEngine


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────


class PipelineChoice(str, Enum):
    FAST_RAIL = "fast_rail"
    VLM_CONSENSUS = "vlm_consensus"
    MANUAL_REVIEW = "manual_review"


class RoutingReason(str, Enum):
    LOW_UNCERTAINTY = "uncertainty_below_threshold"
    HIGH_UNCERTAINTY = "uncertainty_at_or_above_threshold"
    CIRCUIT_BREAKER_OPEN = "circuit_breaker_open_all_to_vlm"
    CIRCUIT_BREAKER_HALF_OPEN = "circuit_breaker_half_open_split"
    FORCED_OVERRIDE = "forced_override"


class RoutingDecision(BaseModel):
    """Output of the router for a single document."""
    document_id: str
    pipeline: PipelineChoice
    reason: RoutingReason
    uncertainty_score: float = Field(ge=0.0, le=1.0)
    threshold_used: float = Field(ge=0.0, le=1.0)
    components: Optional[Dict[str, float]] = None


class BatchRoutingResult(BaseModel):
    """Summary of routing decisions for a batch."""
    total_docs: int
    fast_rail_count: int
    vlm_consensus_count: int
    manual_review_count: int
    fast_rail_fraction: float
    vlm_fraction: float
    decisions: List[RoutingDecision] = Field(default_factory=list)

    @property
    def estimated_cost(self) -> float:
        """Estimate total batch cost (use pipeline_registry for exact prices)."""
        return (
            self.fast_rail_count * 0.001
            + self.vlm_consensus_count * 0.025
        )


class CircuitBreakerMode(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


# ──────────────────────────────────────────────────────────────────────────────
# Router
# ──────────────────────────────────────────────────────────────────────────────


class TrafficRouter:
    """
    Routes documents to fast_rail or vlm_consensus based on uncertainty score.

    Parameters
    ----------
    scorer           : UncertaintyScorer instance
    threshold_engine : ThresholdEngine instance
    """

    def __init__(
        self,
        scorer: Optional[UncertaintyScorer] = None,
        threshold_engine: Optional[ThresholdEngine] = None,
    ) -> None:
        self.scorer = scorer or UncertaintyScorer()
        self.threshold_engine = threshold_engine or ThresholdEngine()
        self._cb_mode: CircuitBreakerMode = CircuitBreakerMode.CLOSED
        self._half_open_counter: int = 0  # for alternating split

    # ------------------------------------------------------------------
    # Circuit breaker control
    # ------------------------------------------------------------------

    def set_circuit_breaker(self, mode: CircuitBreakerMode) -> None:
        self._cb_mode = mode
        self._half_open_counter = 0

    @property
    def circuit_breaker_mode(self) -> CircuitBreakerMode:
        return self._cb_mode

    # ------------------------------------------------------------------
    # Single-document routing
    # ------------------------------------------------------------------

    def route(self, features: DocumentFeatures) -> RoutingDecision:
        """Route one document and return the routing decision."""
        uncertainty = self.scorer.score(features)
        return self._decide(uncertainty)

    def _decide(self, uncertainty: UncertaintyScore) -> RoutingDecision:
        T = self.threshold_engine.threshold
        u = uncertainty.score

        # Circuit-breaker overrides
        if self._cb_mode == CircuitBreakerMode.OPEN:
            return RoutingDecision(
                document_id=uncertainty.document_id,
                pipeline=PipelineChoice.VLM_CONSENSUS,
                reason=RoutingReason.CIRCUIT_BREAKER_OPEN,
                uncertainty_score=u,
                threshold_used=T,
                components=uncertainty.components.model_dump(),
            )

        if self._cb_mode == CircuitBreakerMode.HALF_OPEN:
            # Alternate: even counter → VLM, odd counter → fast rail
            pipeline = (
                PipelineChoice.VLM_CONSENSUS
                if self._half_open_counter % 2 == 0
                else PipelineChoice.FAST_RAIL
            )
            self._half_open_counter += 1
            return RoutingDecision(
                document_id=uncertainty.document_id,
                pipeline=pipeline,
                reason=RoutingReason.CIRCUIT_BREAKER_HALF_OPEN,
                uncertainty_score=u,
                threshold_used=T,
                components=uncertainty.components.model_dump(),
            )

        # Normal routing
        if u < T:
            pipeline = PipelineChoice.FAST_RAIL
            reason = RoutingReason.LOW_UNCERTAINTY
        else:
            pipeline = PipelineChoice.VLM_CONSENSUS
            reason = RoutingReason.HIGH_UNCERTAINTY

        return RoutingDecision(
            document_id=uncertainty.document_id,
            pipeline=pipeline,
            reason=reason,
            uncertainty_score=u,
            threshold_used=T,
            components=uncertainty.components.model_dump(),
        )

    # ------------------------------------------------------------------
    # Batch routing
    # ------------------------------------------------------------------

    def route_batch(
        self, documents: List[DocumentFeatures]
    ) -> BatchRoutingResult:
        """Route a batch of documents and return aggregated stats."""
        uncertainties = self.scorer.score_batch(documents)
        decisions = [self._decide(u) for u in uncertainties]

        fast_count = sum(1 for d in decisions if d.pipeline == PipelineChoice.FAST_RAIL)
        vlm_count = sum(1 for d in decisions if d.pipeline == PipelineChoice.VLM_CONSENSUS)
        manual_count = sum(1 for d in decisions if d.pipeline == PipelineChoice.MANUAL_REVIEW)
        total = len(decisions)

        return BatchRoutingResult(
            total_docs=total,
            fast_rail_count=fast_count,
            vlm_consensus_count=vlm_count,
            manual_review_count=manual_count,
            fast_rail_fraction=fast_count / total if total else 0.0,
            vlm_fraction=vlm_count / total if total else 0.0,
            decisions=decisions,
        )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def routing_summary(self, decisions: List[RoutingDecision]) -> Dict[str, Any]:
        total = len(decisions)
        if not total:
            return {}

        fast = sum(1 for d in decisions if d.pipeline == PipelineChoice.FAST_RAIL)
        vlm = sum(1 for d in decisions if d.pipeline == PipelineChoice.VLM_CONSENSUS)
        avg_u = sum(d.uncertainty_score for d in decisions) / total

        return {
            "total": total,
            "fast_rail": fast,
            "vlm_consensus": vlm,
            "fast_fraction": round(fast / total, 4),
            "vlm_fraction": round(vlm / total, 4),
            "avg_uncertainty": round(avg_u, 4),
            "threshold": self.threshold_engine.threshold,
            "circuit_breaker": self._cb_mode.value,
            "estimated_cost_usd": round(fast * 0.001 + vlm * 0.025, 4),
        }
