"""
Fast Rail Pipeline
==================
Standard OCR + RAG pipeline for the easy 90% of documents.

Processing steps:
  1. OCR text extraction (already done — tokens arrive pre-OCR'd)
  2. Layout normalization
  3. Policy lookup via RAG (retrieves nearest policy version)
  4. Claim field extraction (patient, date, amount, codes)
  5. Basic validation against policy constraints
  6. Return structured result

In production: connects to real OCR service and vector store.
In simulation: uses deterministic rules on synthetic DocumentFeatures.
"""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.traffic_controller.uncertainty_scorer import DocumentFeatures


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────


class FastRailResult(BaseModel):
    document_id: str
    pipeline: str = "fast_rail"
    success: bool
    claim_fields: Dict[str, Any] = Field(default_factory=dict)
    policy_version_used: Optional[str] = None
    ocr_confidence_mean: float = Field(ge=0.0, le=1.0, default=0.0)
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0, default=0.001)
    error: Optional[str] = None
    requires_escalation: bool = False


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────────────


class FastRailPipeline:
    """
    Lightweight pipeline for easy documents.

    In simulation mode (default), uses confidence-based deterministic logic.
    In production, replace `_process_deterministic()` with real OCR + RAG calls.

    Parameters
    ----------
    success_rate_threshold : Documents with mean OCR confidence below this
                             are flagged as requiring escalation.
    rng_seed               : Seed for reproducible simulation.
    """

    COST_PER_DOC = 0.001

    def __init__(
        self,
        success_rate_threshold: float = 0.60,
        rng_seed: Optional[int] = None,
    ) -> None:
        self.success_rate_threshold = success_rate_threshold
        self._rng = random.Random(rng_seed)

    def process(self, features: DocumentFeatures) -> FastRailResult:
        """Process one document through the fast-rail pipeline."""
        t_start = time.monotonic()
        result = self._process_deterministic(features)
        latency = (time.monotonic() - t_start) * 1000  # ms

        # Add simulated baseline latency
        result.latency_ms = latency + self._rng.gauss(450, 50)
        return result

    def process_batch(
        self, documents: List[DocumentFeatures]
    ) -> List[FastRailResult]:
        return [self.process(doc) for doc in documents]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _process_deterministic(self, features: DocumentFeatures) -> FastRailResult:
        """
        Deterministic simulation based on OCR confidence and layout.

        Production integration point:
            1. Call OCR service: raw_text = ocr_service.extract(image_bytes)
            2. Call RAG:         policy   = rag.retrieve(raw_text, top_k=3)
            3. Extract fields:   fields   = extractor.parse(raw_text, policy)
            4. Validate:         errors   = validator.check(fields, policy)
        """
        # Compute mean OCR confidence
        if features.tokens:
            mean_conf = sum(t.confidence for t in features.tokens) / len(features.tokens)
        else:
            mean_conf = 0.5

        # Determine if extraction succeeded
        success = mean_conf >= self.success_rate_threshold
        requires_escalation = mean_conf < 0.50  # Very low confidence

        # Simulate extracted fields
        policy_version = (
            features.policy_ref.extracted_ref or "POL-UNKNOWN"
        )
        claim_fields = {
            "patient_id": f"PAT-{features.document_id[-4:]}",
            "claim_date": "2024-06-15",
            "amount": 1200.0 + self._rng.gauss(0, 200),
            "procedure_codes": ["99213"],
            "policy_version": policy_version,
        }

        return FastRailResult(
            document_id=features.document_id,
            success=success,
            claim_fields=claim_fields if success else {},
            policy_version_used=policy_version if success else None,
            ocr_confidence_mean=round(mean_conf, 4),
            latency_ms=0.0,  # filled by process()
            cost_usd=self.COST_PER_DOC,
            requires_escalation=requires_escalation,
        )
