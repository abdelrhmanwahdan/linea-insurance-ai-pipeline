"""
Confidence Scorer
=================
Computes aggregate confidence scores for extractions, failure diagnoses,
and document-level quality assessments.

The scorer synthesizes multiple weak signals into a single confidence value
that the failure classifier uses to decide whether to escalate to manual review
or trust its automatic classification.

Scoring dimensions
------------------
1. **OCR token confidence** — Raw OCR engine confidence per token
2. **Zone coverage** — Are all expected zones populated?
3. **Policy extraction confidence** — How cleanly was the policy reference parsed?
4. **RAG retrieval confidence** — Self-reported confidence from the RAG system
5. **Layout consistency** — Did layout detection produce clean non-overlapping zones?

Output: a single float in [0, 1] per dimension and a composite overall score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from src.schema.metadata_schema import (
    DocumentRecord,
    FailureDiagnosis,
    FailureType,
    InputFailureReport,
    IntelligenceFailureReport,
    PageRecord,
    ZoneType,
)


# Zones that must be present in a valid insurance claim
REQUIRED_ZONES = {
    ZoneType.PATIENT_INFO,
    ZoneType.DIAGNOSIS,
    ZoneType.POLICY_REF,
    ZoneType.COST,
}


@dataclass
class ConfidenceBreakdown:
    """
    Detailed confidence breakdown for a document.

    Attributes
    ----------
    ocr_token_confidence        : Average OCR confidence across all tokens
    zone_coverage_confidence    : Fraction of required zones that have tokens
    policy_extraction_confidence: Confidence of policy reference extraction
    rag_retrieval_confidence    : Self-reported RAG confidence (0 if unavailable)
    layout_consistency_confidence: How clean the layout detection was (0–1)
    composite                   : Weighted combination of all dimensions
    """

    ocr_token_confidence: float
    zone_coverage_confidence: float
    policy_extraction_confidence: float
    rag_retrieval_confidence: float
    layout_consistency_confidence: float
    composite: float


class ConfidenceScorer:
    """
    Computes confidence scores across all pipeline stages.

    Parameters
    ----------
    weights : Dict mapping dimension name to weight (must sum to 1.0).
              Defaults to equal weighting of the five dimensions.
    """

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "ocr_token": 0.25,
        "zone_coverage": 0.20,
        "policy_extraction": 0.25,
        "rag_retrieval": 0.20,
        "layout_consistency": 0.10,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None) -> None:
        self.weights = weights or self.DEFAULT_WEIGHTS
        assert abs(sum(self.weights.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_document(
        self,
        document: DocumentRecord,
        rag_retrieval_confidence: float = 0.0,
        layout_consistency: float = 1.0,
    ) -> ConfidenceBreakdown:
        """
        Compute the full confidence breakdown for a document.

        Parameters
        ----------
        document                 : DocumentRecord with populated pages and tokens
        rag_retrieval_confidence : Self-reported confidence from the RAG system
        layout_consistency       : Score from the layout analyzer (1.0 = perfect)

        Returns
        -------
        ConfidenceBreakdown with per-dimension and composite scores.
        """
        ocr_conf = self._compute_ocr_confidence(document)
        zone_conf = self._compute_zone_coverage(document)

        # Policy extraction confidence: use the average confidence of policy zone tokens
        policy_tokens = document.tokens_for_zone(ZoneType.POLICY_REF)
        if policy_tokens:
            policy_conf = sum(t.confidence for t in policy_tokens) / len(policy_tokens)
        else:
            policy_conf = 0.0

        composite = (
            self.weights["ocr_token"] * ocr_conf
            + self.weights["zone_coverage"] * zone_conf
            + self.weights["policy_extraction"] * policy_conf
            + self.weights["rag_retrieval"] * rag_retrieval_confidence
            + self.weights["layout_consistency"] * layout_consistency
        )

        return ConfidenceBreakdown(
            ocr_token_confidence=round(ocr_conf, 4),
            zone_coverage_confidence=round(zone_conf, 4),
            policy_extraction_confidence=round(policy_conf, 4),
            rag_retrieval_confidence=round(rag_retrieval_confidence, 4),
            layout_consistency_confidence=round(layout_consistency, 4),
            composite=round(composite, 4),
        )

    def score_failure_diagnosis(
        self,
        failure_type: FailureType,
        input_report: Optional[InputFailureReport],
        intelligence_report: Optional[IntelligenceFailureReport],
        document_confidence: float,
    ) -> float:
        """
        Estimate confidence in the failure classification decision.

        High confidence = we're sure about the failure type.
        Low confidence = signals are ambiguous, escalate to manual review.

        Parameters
        ----------
        failure_type          : The classified failure type
        input_report          : InputFailureReport (if applicable)
        intelligence_report   : IntelligenceFailureReport (if applicable)
        document_confidence   : Overall document confidence from score_document()

        Returns
        -------
        float in [0, 1] — classifier's confidence in its own decision.
        """
        if failure_type == FailureType.NONE:
            # Confidence in "no failure" = document quality
            return document_confidence

        signals = []

        if input_report is not None:
            gore_signal = input_report.gore_score
            # Strong binary signals boost confidence
            if input_report.column_mixing_detected:
                gore_signal = max(gore_signal, 0.7)
            if input_report.mixed_patient_data:
                gore_signal = max(gore_signal, 0.8)
            signals.append(gore_signal)

        if intelligence_report is not None:
            if intelligence_report.policy_version_mismatch:
                signals.append(intelligence_report.policy_version_mismatch.severity)
            if intelligence_report.temporal_inconsistency:
                signals.append(0.85)

        if not signals:
            return 0.3  # No strong signals despite non-NONE classification → low confidence

        avg_signal = sum(signals) / len(signals)
        # Scale by document confidence so we don't over-claim on noisy docs
        return round(min(1.0, avg_signal * 0.7 + document_confidence * 0.3), 4)

    def token_level_confidence(self, page: PageRecord) -> Dict[str, float]:
        """
        Return a mapping of token_id → confidence for all tokens on a page.

        Useful for the dashboard heatmap overlay.

        Parameters
        ----------
        page : PageRecord with tokens

        Returns
        -------
        Dict mapping token_id to its confidence score.
        """
        return {t.token_id: t.confidence for t in page.tokens}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_ocr_confidence(self, document: DocumentRecord) -> float:
        """Compute average OCR confidence across all tokens in the document."""
        all_tokens = document.all_tokens()
        if not all_tokens:
            return 0.0
        return sum(t.confidence for t in all_tokens) / len(all_tokens)

    def _compute_zone_coverage(self, document: DocumentRecord) -> float:
        """
        Compute the fraction of required zones that have at least one token.

        A missing PATIENT_INFO zone or missing POLICY_REF zone is a strong signal
        that the document structure was not correctly detected.
        """
        populated_zones = set()
        for page in document.pages:
            for token in page.tokens:
                populated_zones.add(token.zone_id)

        covered = len(REQUIRED_ZONES & populated_zones)
        return covered / len(REQUIRED_ZONES) if REQUIRED_ZONES else 1.0
