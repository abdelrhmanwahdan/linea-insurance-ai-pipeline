"""
VLM Consensus Pipeline
======================
Multi-VLM majority voting for the hard 10% of documents.

Algorithm
---------
For each document field:
  1. Send to N VLMs: each returns (value, confidence)
  2. Group responses by value (exact or near-match)
  3. Agreement ratio   = size of largest group / N
  4. Weighted vote     = Σ(confidence_i for i in winning group) / N
  5. Consensus score   = agreement_ratio × mean_confidence_of_winners
  6. If consensus_score < 0.7 → flag for manual review

Final consensus score:
    CS = max_agreement_ratio × avg_confidence_of_agreeing_models

Example (3 VLMs):
    GPT-4V:      ("1986-03-15", 0.94)
    Claude:      ("1986-03-15", 0.91)
    Gemini:      ("1986-31-15", 0.62)   ← likely OCR error
    Agreement ratio = 2/3 ≈ 0.667
    Avg winning conf = (0.94 + 0.91) / 2 = 0.925
    CS = 0.667 × 0.925 = 0.617 → manual review (< 0.7)

Production integration:
    Each VLM is called via its API with the cropped document image.
    In simulation mode, responses are generated deterministically.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.traffic_controller.uncertainty_scorer import DocumentFeatures


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────


class VLMResponse(BaseModel):
    """Single VLM's response for one field."""
    model_name: str
    value: str
    confidence: float = Field(ge=0.0, le=1.0)


class FieldConsensus(BaseModel):
    """Consensus result for one extracted field."""
    field_name: str
    consensus_value: str
    consensus_score: float = Field(ge=0.0, le=1.0,
                                    description="agreement_ratio × avg_winning_confidence")
    agreement_ratio: float = Field(ge=0.0, le=1.0)
    avg_winning_confidence: float = Field(ge=0.0, le=1.0)
    responses: List[VLMResponse] = Field(default_factory=list)
    requires_manual_review: bool


class VLMConsensusResult(BaseModel):
    document_id: str
    pipeline: str = "vlm_consensus"
    success: bool
    field_consensuses: List[FieldConsensus] = Field(default_factory=list)
    overall_consensus_score: float = Field(ge=0.0, le=1.0, default=0.0)
    requires_manual_review: bool
    latency_ms: float = Field(ge=0.0, default=0.0)
    cost_usd: float = Field(ge=0.0, default=0.025)
    error: Optional[str] = None

    @property
    def claim_fields(self) -> Dict[str, Any]:
        return {fc.field_name: fc.consensus_value for fc in self.field_consensuses}


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────────────

# Simulated VLM models
_MOCK_MODELS = ["gpt-4v", "claude-vision", "gemini-pro-vision"]

# Consensus threshold — below this sends to manual review
CONSENSUS_THRESHOLD = 0.70


class VLMConsensusPipeline:
    """
    Multi-VLM voting pipeline for hard documents.

    In simulation mode: generates synthetic VLM responses based on
    uncertainty score (higher uncertainty → more model disagreement).

    Production integration point:
        response = await vlm_client.complete(
            model="gpt-4o", messages=[{"role":"user","content":[...image...]}]
        )
        # Then parse with Pydantic structured output.
    """

    COST_PER_DOC = 0.025

    def __init__(
        self,
        models: Optional[List[str]] = None,
        consensus_threshold: float = CONSENSUS_THRESHOLD,
        rng_seed: Optional[int] = None,
    ) -> None:
        self.models = models or _MOCK_MODELS
        self.consensus_threshold = consensus_threshold
        self._rng = random.Random(rng_seed)

    def process(self, features: DocumentFeatures) -> VLMConsensusResult:
        t_start = time.monotonic()
        result = self._process_deterministic(features)
        latency = (time.monotonic() - t_start) * 1000 + self._rng.gauss(3500, 400)
        result.latency_ms = max(0.0, latency)
        return result

    def process_batch(
        self, documents: List[DocumentFeatures]
    ) -> List[VLMConsensusResult]:
        return [self.process(doc) for doc in documents]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _process_deterministic(self, features: DocumentFeatures) -> VLMConsensusResult:
        """
        Simulate N VLM responses and compute field-level consensus.

        The simulation uses the document's mean OCR confidence to determine
        how likely VLMs are to agree:
          - High confidence doc → VLMs mostly agree → high consensus
          - Low confidence doc  → more disagreement → may need manual review
        """
        mean_conf = (
            sum(t.confidence for t in features.tokens) / len(features.tokens)
            if features.tokens else 0.5
        )

        # Simulate field extraction + consensus
        fields = ["patient_id", "claim_date", "policy_version",
                  "claim_amount", "procedure_code"]
        consensuses = []

        for field in fields:
            fc = self._simulate_field_consensus(field, mean_conf, features)
            consensuses.append(fc)

        overall_cs = (
            sum(fc.consensus_score for fc in consensuses) / len(consensuses)
            if consensuses else 0.0
        )
        requires_manual = any(fc.requires_manual_review for fc in consensuses)

        return VLMConsensusResult(
            document_id=features.document_id,
            success=True,
            field_consensuses=consensuses,
            overall_consensus_score=round(overall_cs, 4),
            requires_manual_review=requires_manual,
            latency_ms=0.0,
            cost_usd=self.COST_PER_DOC,
        )

    def _simulate_field_consensus(
        self,
        field_name: str,
        mean_confidence: float,
        features: DocumentFeatures,
    ) -> FieldConsensus:
        """
        Simulate N VLM responses for one field.

        Agreement probability scales with mean confidence:
            - High conf → high probability all models agree
            - Low conf  → some chance of disagreement
        """
        n = len(self.models)

        # Base response value (the "correct" answer in simulation)
        base_value = self._base_value(field_name, features)

        # Probability that each model produces the correct value
        # (models are better than OCR but not perfect on hard docs)
        correct_prob = 0.6 + 0.4 * mean_confidence  # in [0.6, 1.0]

        responses = []
        for model in self.models:
            if self._rng.random() < correct_prob:
                value = base_value
                confidence = 0.80 + 0.18 * self._rng.random()  # [0.80, 0.98]
            else:
                value = base_value + "_corrupted"  # intentionally wrong
                confidence = 0.40 + 0.30 * self._rng.random()  # [0.40, 0.70]
            responses.append(VLMResponse(
                model_name=model,
                value=value,
                confidence=round(confidence, 4),
            ))

        # Compute consensus
        agreement_ratio, best_value, winning_confs = self._compute_consensus(responses)
        avg_win_conf = sum(winning_confs) / len(winning_confs) if winning_confs else 0.0
        cs = agreement_ratio * avg_win_conf

        return FieldConsensus(
            field_name=field_name,
            consensus_value=best_value,
            consensus_score=round(cs, 4),
            agreement_ratio=round(agreement_ratio, 4),
            avg_winning_confidence=round(avg_win_conf, 4),
            responses=responses,
            requires_manual_review=cs < self.consensus_threshold,
        )

    @staticmethod
    def _compute_consensus(
        responses: List[VLMResponse],
    ) -> Tuple[float, str, List[float]]:
        """
        Find the majority value and compute agreement statistics.

        Returns (agreement_ratio, best_value, confidences_of_winners).
        """
        # Group by value
        groups: Dict[str, List[float]] = {}
        for r in responses:
            groups.setdefault(r.value, []).append(r.confidence)

        # Best group = most votes, tie-broken by total confidence
        best_value = max(
            groups,
            key=lambda v: (len(groups[v]), sum(groups[v])),
        )
        winning_confs = groups[best_value]
        agreement_ratio = len(winning_confs) / len(responses)
        return agreement_ratio, best_value, winning_confs

    @staticmethod
    def _base_value(field_name: str, features: DocumentFeatures) -> str:
        """Deterministic base value for simulation."""
        mapping = {
            "patient_id": f"PAT-{features.document_id[-4:]}",
            "claim_date": "2024-06-15",
            "policy_version": features.policy_ref.extracted_ref or "POL-v3.2",
            "claim_amount": "1450.00",
            "procedure_code": "99213",
        }
        return mapping.get(field_name, f"FIELD-{field_name[:4].upper()}")
