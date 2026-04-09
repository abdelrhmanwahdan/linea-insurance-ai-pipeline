"""
RAG Audit Module
================
Validates the retrieval-augmented generation step by comparing what the document
*references* against what the RAG system *retrieved*.

The intelligence failure we're detecting: the RAG system is asked to look up the
policy for claim X, but retrieves the 2025 standard plan when the claim clearly
references the 2018 Rider plan.  This leads to incorrect coverage determination —
benefits that existed in 2018 may not exist in 2025, or vice versa.

Checks performed
----------------
1. Policy version extraction — parse the policy reference from document tokens
2. RAG response parsing — extract the policy metadata from what RAG returned
3. Version mismatch detection — compare extracted vs retrieved policy
4. Temporal consistency — claim date must fall within retrieved policy effective dates
5. Rider type validation — ensure rider suffix matches
6. Confidence assessment — how certain are we that a mismatch occurred?
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from src.schema.metadata_schema import (
    DocumentRecord,
    IntelligenceFailureReport,
    PageRecord,
    PolicyReference,
    PolicyVersionMismatch,
    SemanticToken,
    ZoneType,
)


class RAGAudit:
    """
    Audits the RAG retrieval step for a claim document.

    Parameters
    ----------
    year_delta_threshold : Policy year difference above which we flag a mismatch.
                           A delta of 3+ years is almost certainly the wrong version.
    min_extraction_confidence : Minimum confidence to trust an extracted policy ref.
    """

    # Known rider type keywords (Arabic and English)
    RIDER_KEYWORDS = {
        "dental": "DENTAL",
        "vision": "VISION",
        "maternity": "MATERNITY",
        "optical": "OPTICAL",
        "أسنان": "DENTAL",
        "نظر": "VISION",
        "أمومة": "MATERNITY",
        "ولادة": "MATERNITY",
    }

    # Common plan type indicators
    PLAN_TYPE_PATTERNS = [
        (r"\bstandard\b", "STANDARD"),
        (r"\bpremium\b", "PREMIUM"),
        (r"\bbasic\b", "BASIC"),
        (r"\bcomprehensive\b", "COMPREHENSIVE"),
        (r"\bأساسي\b", "BASIC"),
        (r"\bشامل\b", "COMPREHENSIVE"),
        (r"\bمميز\b", "PREMIUM"),
    ]

    def __init__(
        self,
        year_delta_threshold: int = 2,
        min_extraction_confidence: float = 0.5,
    ) -> None:
        self.year_delta_threshold = year_delta_threshold
        self.min_extraction_confidence = min_extraction_confidence

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_policy_reference(self, document: DocumentRecord) -> PolicyReference:
        """
        Extract the policy reference from the document's POLICY_REF zone tokens.

        This is what the document *claims* — the ground truth that RAG should match.

        Parameters
        ----------
        document : DocumentRecord with populated tokens

        Returns
        -------
        PolicyReference extracted from the document, with confidence score.
        """
        policy_tokens = document.tokens_for_zone(ZoneType.POLICY_REF)
        if not policy_tokens:
            return PolicyReference(extraction_confidence=0.0)

        combined_text = " ".join(t.effective_text for t in policy_tokens)
        token_ids = [t.token_id for t in policy_tokens]
        avg_confidence = sum(t.confidence for t in policy_tokens) / len(policy_tokens)

        policy_code = self._extract_policy_code(combined_text)
        effective_year = self._extract_year(combined_text)
        rider_type = self._extract_rider_type(combined_text)
        plan_type = self._extract_plan_type(combined_text)

        return PolicyReference(
            policy_code=policy_code,
            plan_type=plan_type,
            effective_year=effective_year,
            rider_type=rider_type,
            source_token_ids=token_ids,
            extraction_confidence=avg_confidence,
        )

    def parse_rag_response(self, rag_response: Dict[str, Any]) -> PolicyReference:
        """
        Parse the structured RAG system response into a PolicyReference.

        The RAG system is expected to return a dict with keys:
        - policy_code: str
        - effective_year: int
        - plan_type: str
        - rider_type: Optional[str]
        - effective_date: Optional[str] (ISO format)
        - expiry_date: Optional[str] (ISO format)
        - retrieval_confidence: float

        Parameters
        ----------
        rag_response : Dict from the RAG system's lookup result

        Returns
        -------
        PolicyReference representing what RAG retrieved.
        """
        def safe_date(val: Optional[str]) -> Optional[date]:
            if not val:
                return None
            try:
                return date.fromisoformat(val)
            except (ValueError, TypeError):
                return None

        return PolicyReference(
            policy_code=rag_response.get("policy_code"),
            plan_type=rag_response.get("plan_type"),
            effective_year=rag_response.get("effective_year"),
            rider_type=rag_response.get("rider_type"),
            effective_date=safe_date(rag_response.get("effective_date")),
            expiry_date=safe_date(rag_response.get("expiry_date")),
            extraction_confidence=rag_response.get("retrieval_confidence", 0.0),
        )

    def detect_version_mismatch(
        self,
        doc_ref: PolicyReference,
        rag_ref: PolicyReference,
    ) -> Optional[PolicyVersionMismatch]:
        """
        Compare the document's policy reference against what RAG retrieved.

        Returns a PolicyVersionMismatch if a significant discrepancy is found,
        or None if the references are consistent.

        Parameters
        ----------
        doc_ref : Policy reference extracted from the document
        rag_ref : Policy reference from the RAG system

        Returns
        -------
        PolicyVersionMismatch if mismatch detected, None otherwise.
        """
        if doc_ref.extraction_confidence < self.min_extraction_confidence:
            return None  # Can't trust the extraction — don't flag

        year_delta = 0
        rider_mismatch = False
        severity = 0.0

        # Year comparison
        if doc_ref.effective_year and rag_ref.effective_year:
            year_delta = rag_ref.effective_year - doc_ref.effective_year
            if abs(year_delta) >= self.year_delta_threshold:
                severity += min(0.6, abs(year_delta) * 0.1)

        # Rider type comparison
        if doc_ref.rider_type and rag_ref.rider_type:
            if doc_ref.rider_type.upper() != rag_ref.rider_type.upper():
                rider_mismatch = True
                severity += 0.4

        # Policy code comparison (if both present)
        if doc_ref.policy_code and rag_ref.policy_code:
            if doc_ref.policy_code.upper() != rag_ref.policy_code.upper():
                severity = min(1.0, severity + 0.3)

        if severity == 0.0:
            return None  # No mismatch

        return PolicyVersionMismatch(
            document_policy_ref=doc_ref,
            rag_retrieved_ref=rag_ref,
            year_delta=year_delta,
            rider_mismatch=rider_mismatch,
            severity=round(min(1.0, severity), 4),
        )

    def check_temporal_consistency(
        self,
        claim_date: date,
        rag_ref: PolicyReference,
    ) -> bool:
        """
        Return True if the claim date falls OUTSIDE the retrieved policy's coverage period.

        This catches the case where RAG retrieves an expired policy or a future policy.

        Parameters
        ----------
        claim_date : Date the claim was submitted
        rag_ref    : Policy reference from the RAG system (must have effective/expiry dates)

        Returns
        -------
        True if temporal inconsistency is detected (claim date is outside policy period).
        """
        if rag_ref.effective_date and claim_date < rag_ref.effective_date:
            return True  # Claim predates policy start
        if rag_ref.expiry_date and claim_date > rag_ref.expiry_date:
            return True  # Claim is after policy expired
        return False

    def audit(
        self,
        document: DocumentRecord,
        rag_response: Dict[str, Any],
        claim_date: Optional[date] = None,
    ) -> IntelligenceFailureReport:
        """
        Run the full RAG audit and produce an IntelligenceFailureReport.

        Parameters
        ----------
        document     : DocumentRecord to audit
        rag_response : Raw dict from the RAG lookup system
        claim_date   : Date the claim was submitted (used for temporal check)

        Returns
        -------
        IntelligenceFailureReport with all detected issues.
        """
        doc_ref = self.extract_policy_reference(document)
        rag_ref = self.parse_rag_response(rag_response)

        version_mismatch = self.detect_version_mismatch(doc_ref, rag_ref)

        temporal_inconsistency = False
        if claim_date:
            temporal_inconsistency = self.check_temporal_consistency(claim_date, rag_ref)

        # Determine the correct policy code if we can infer it
        correct_policy_code = doc_ref.policy_code if doc_ref.policy_code else None

        return IntelligenceFailureReport(
            policy_version_mismatch=version_mismatch,
            temporal_inconsistency=temporal_inconsistency,
            retrieval_confidence=rag_ref.extraction_confidence,
            correct_policy_code=correct_policy_code,
        )

    def has_intelligence_failure(self, report: IntelligenceFailureReport) -> bool:
        """
        Determine whether the IntelligenceFailureReport constitutes a genuine failure.

        Parameters
        ----------
        report : IntelligenceFailureReport from audit()

        Returns
        -------
        True if intelligence failure is detected.
        """
        if report.policy_version_mismatch is not None:
            if report.policy_version_mismatch.severity >= 0.3:
                return True
        if report.temporal_inconsistency:
            return True
        return False

    # ------------------------------------------------------------------
    # Text extraction helpers
    # ------------------------------------------------------------------

    def _extract_policy_code(self, text: str) -> Optional[str]:
        """
        Extract a policy code matching patterns like:
        - POL-2018-RIDER-A
        - INS/SA/2025/0042
        - 2018-STD-001
        """
        patterns = [
            r"\b[A-Z]{2,4}[-/]\d{4}[-/][A-Z0-9-]{2,}\b",
            r"\b\d{4}[-/][A-Z]{2,6}[-/]\d{3,}\b",
            r"\bPOL[-/]?\d{6,}\b",
            r"\b[A-Z]{2}\d{8,}\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(0).upper()
        return None

    def _extract_year(self, text: str) -> Optional[int]:
        """Extract the most prominent 4-digit year from text (2000–2030 range)."""
        years = re.findall(r"\b(20[0-2]\d)\b", text)
        if not years:
            return None
        # Return the earliest year — policy references tend to be inception years
        return min(int(y) for y in years)

    def _extract_rider_type(self, text: str) -> Optional[str]:
        """Identify rider type from text using keyword matching."""
        lower = text.lower()
        for keyword, rider_type in self.RIDER_KEYWORDS.items():
            if keyword in lower:
                return rider_type
        return None

    def _extract_plan_type(self, text: str) -> Optional[str]:
        """Identify plan type from text using pattern matching."""
        lower = text.lower()
        for pattern, plan_type in self.PLAN_TYPE_PATTERNS:
            if re.search(pattern, lower):
                return plan_type
        return None
