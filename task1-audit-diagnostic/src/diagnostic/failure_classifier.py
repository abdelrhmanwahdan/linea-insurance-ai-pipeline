"""
Failure Classifier
==================
The central decision engine of the audit pipeline.

Given a DocumentRecord and a RAG system response, the classifier:
1. Runs the OCR audit to detect input failures
2. Runs the RAG audit to detect intelligence failures
3. Combines the two signals to produce a FailureDiagnosis
4. Recommends the appropriate remediation action

Decision tree (simplified):
┌─────────────────────────────────────────────────────┐
│                  Start: new claim                   │
└─────────────────────┬───────────────────────────────┘
                      │
            ┌─────────▼──────────┐
            │  Input Failure?     │ ← OCRAudit.has_input_failure()
            └─────┬──────┬───────┘
                 YES     NO
                  │       │
    ┌─────────────▼───┐   │
    │ Intel Failure?  │   ├────────────────┐
    └───┬─────────┬───┘   │                │
       YES       NO      Intel Failure?    NO → NONE
        │         │      ┌───┴──────┐
        ▼         ▼     YES        NO → NONE
    COMPOUND  INPUT    INTELLIGENCE
        │       │           │
        ▼       ▼           ▼
   VLM_RESCAN + RAG_REQUERY VLM_RESCAN  RAG_REQUERY

Low-confidence edge cases → MANUAL_REVIEW regardless of classification.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, Optional

from src.diagnostic.confidence_scorer import ConfidenceScorer
from src.diagnostic.ocr_audit import OCRAudit
from src.diagnostic.rag_audit import RAGAudit
from src.schema.metadata_schema import (
    DocumentRecord,
    FailureDiagnosis,
    FailureType,
    InputFailureReport,
    IntelligenceFailureReport,
    RecommendedAction,
)


class FailureClassifier:
    """
    Orchestrates OCR and RAG audits and produces a FailureDiagnosis.

    Parameters
    ----------
    manual_review_confidence_threshold : If the classifier's confidence in its
        decision is below this value, override recommendation to MANUAL_REVIEW.
    ocr_gore_threshold : Gore score above which OCR failure is declared.
    rag_year_delta_threshold : Policy year gap above which RAG failure is declared.
    """

    def __init__(
        self,
        manual_review_confidence_threshold: float = 0.4,
        ocr_gore_threshold: float = 0.2,
        rag_year_delta_threshold: int = 2,
    ) -> None:
        self.manual_review_threshold = manual_review_confidence_threshold
        self._ocr_auditor = OCRAudit(reading_order_tolerance=3)
        self._rag_auditor = RAGAudit(year_delta_threshold=rag_year_delta_threshold)
        self._scorer = ConfidenceScorer()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(
        self,
        document: DocumentRecord,
        rag_response: Dict[str, Any],
        claim_date: Optional[date] = None,
        layout_consistency: float = 1.0,
    ) -> FailureDiagnosis:
        """
        Run the full classification pipeline for a single document.

        Parameters
        ----------
        document           : DocumentRecord with all pages and tokens populated
        rag_response       : Dict from the RAG system's policy lookup
        claim_date         : Date the claim was submitted (None = skip temporal check)
        layout_consistency : Score (0–1) from the layout analyzer;
                             1.0 = zones are clean and non-overlapping

        Returns
        -------
        FailureDiagnosis — the complete audit verdict for this document.
        """
        # Step 1: Run OCR audit
        input_report = self._ocr_auditor.audit_document(document.pages)
        has_input_failure = self._ocr_auditor.has_input_failure(input_report)

        # Step 2: Run RAG audit
        rag_report = self._rag_auditor.audit(
            document=document,
            rag_response=rag_response,
            claim_date=claim_date,
        )
        has_intel_failure = self._rag_auditor.has_intelligence_failure(rag_report)

        # Step 3: Classify failure type
        failure_type = self._determine_failure_type(has_input_failure, has_intel_failure)

        # Step 4: Score the document and the diagnosis
        rag_conf = rag_response.get("retrieval_confidence", 0.0)
        breakdown = self._scorer.score_document(
            document=document,
            rag_retrieval_confidence=rag_conf,
            layout_consistency=layout_consistency,
        )

        diagnosis_confidence = self._scorer.score_failure_diagnosis(
            failure_type=failure_type,
            input_report=input_report if has_input_failure else None,
            intelligence_report=rag_report if has_intel_failure else None,
            document_confidence=breakdown.composite,
        )

        # Step 5: Determine recommended action
        action = self._recommend_action(
            failure_type=failure_type,
            confidence=diagnosis_confidence,
        )

        # Step 6: Build and return the diagnosis
        return FailureDiagnosis(
            document_id=document.document_id,
            failure_type=failure_type,
            input_failure_details=input_report if failure_type in (
                FailureType.INPUT_FAILURE, FailureType.COMPOUND
            ) else None,
            intelligence_failure_details=rag_report if failure_type in (
                FailureType.INTELLIGENCE_FAILURE, FailureType.COMPOUND
            ) else None,
            recommended_action=action,
            confidence=diagnosis_confidence,
            pipeline_version=document.pipeline_version,
        )

    # ------------------------------------------------------------------
    # Internal decision logic
    # ------------------------------------------------------------------

    @staticmethod
    def _determine_failure_type(
        has_input_failure: bool,
        has_intel_failure: bool,
    ) -> FailureType:
        """
        Map the two binary failure signals to the FailureType enum.

        This is the core of the decision tree:
        - Both failed  → COMPOUND
        - Only OCR     → INPUT_FAILURE
        - Only RAG     → INTELLIGENCE_FAILURE
        - Neither      → NONE
        """
        if has_input_failure and has_intel_failure:
            return FailureType.COMPOUND
        if has_input_failure:
            return FailureType.INPUT_FAILURE
        if has_intel_failure:
            return FailureType.INTELLIGENCE_FAILURE
        return FailureType.NONE

    def _recommend_action(
        self,
        failure_type: FailureType,
        confidence: float,
    ) -> RecommendedAction:
        """
        Map failure type + confidence to the recommended remediation action.

        Rule table:
        ─────────────────────────────────────────────────────────────────
        Failure Type       | Confidence | Action
        ─────────────────────────────────────────────────────────────────
        NONE               | any        | PASS
        INPUT_FAILURE      | < threshold| MANUAL_REVIEW
        INPUT_FAILURE      | ≥ threshold| VLM_RESCAN
        INTELLIGENCE_FAILURE| < threshold| MANUAL_REVIEW
        INTELLIGENCE_FAILURE| ≥ threshold| RAG_REQUERY
        COMPOUND           | any        | MANUAL_REVIEW (too complex to auto-fix)
        ─────────────────────────────────────────────────────────────────
        """
        if failure_type == FailureType.NONE:
            return RecommendedAction.PASS

        if failure_type == FailureType.COMPOUND:
            return RecommendedAction.MANUAL_REVIEW

        if confidence < self.manual_review_threshold:
            return RecommendedAction.MANUAL_REVIEW

        if failure_type == FailureType.INPUT_FAILURE:
            return RecommendedAction.VLM_RESCAN

        if failure_type == FailureType.INTELLIGENCE_FAILURE:
            return RecommendedAction.RAG_REQUERY

        return RecommendedAction.MANUAL_REVIEW  # Fallback — should not reach here
