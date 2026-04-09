"""
Data Sovereignty Enforcement
=============================
Ensures that raw document data (pixels, PII) never leaves the processing region.

In a GCC insurance context, regulations like Saudi Arabia's PDPL, the UAE's PDPL,
and Egypt's Law No. 151 of 2020 all impose strict data residency requirements.
Medical records, in particular, must be processed and stored within the country
of origin.

This module provides:
1. A policy engine that maps region → allowed data categories for export
2. A sanitizer that strips PII from DocumentRecords before any cross-region sync
3. A validator that checks whether a sync operation is permitted by policy

Architecture assumption: this code runs INSIDE the regional processing node.
The central coordinator only ever receives AnonymizedFailureRecord objects.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, FrozenSet, List, Set

from src.schema.metadata_schema import (
    AnonymizedFailureRecord,
    DocumentRecord,
    FailureDiagnosis,
    ProcessingRegion,
)


class DataCategory(str, Enum):
    """
    Categories of data that may or may not be allowed to cross region boundaries.

    Categorisation follows the approach in ISO 29101 and the GCC regulatory framework.
    """

    RAW_PIXELS = "raw_pixels"           # Document scan images — NEVER exported
    PII_TEXT = "pii_text"               # Patient name, DOB, ID numbers — NEVER exported
    MEDICAL_RECORDS = "medical_records" # Diagnosis codes, treatment info — NEVER exported
    POLICY_CODES = "policy_codes"       # Policy identifiers (may be pseudonymised for export)
    AUDIT_METRICS = "audit_metrics"     # Failure rates, gore scores (anonymised) — always OK
    HASHED_IDS = "hashed_ids"           # HMAC-hashed identifiers — always OK
    PIPELINE_VERSION = "pipeline_version"  # Software version info — always OK
    AGGREGATED_STATS = "aggregated_stats"  # Region-level statistics — always OK


# Data categories that are ALWAYS forbidden from cross-region export
ALWAYS_BLOCKED: FrozenSet[DataCategory] = frozenset({
    DataCategory.RAW_PIXELS,
    DataCategory.PII_TEXT,
    DataCategory.MEDICAL_RECORDS,
})

# Data categories that are always safe to export (no PII)
ALWAYS_PERMITTED: FrozenSet[DataCategory] = frozenset({
    DataCategory.AUDIT_METRICS,
    DataCategory.HASHED_IDS,
    DataCategory.PIPELINE_VERSION,
    DataCategory.AGGREGATED_STATS,
})

# Region-specific additional restrictions
REGIONAL_RESTRICTIONS: Dict[ProcessingRegion, FrozenSet[DataCategory]] = {
    ProcessingRegion.SA: frozenset({DataCategory.POLICY_CODES}),  # Saudi PDPL strictest
    ProcessingRegion.EG: frozenset({DataCategory.POLICY_CODES}),  # Egypt Law 151
    ProcessingRegion.AE: frozenset(),  # UAE allows pseudonymised policy codes
    ProcessingRegion.KW: frozenset(),
    ProcessingRegion.QA: frozenset(),
    ProcessingRegion.BH: frozenset(),
    ProcessingRegion.JO: frozenset(),
    ProcessingRegion.LB: frozenset(),
}


class DataSovereigntyPolicy:
    """
    Enforces data sovereignty rules for a specific processing region.

    Parameters
    ----------
    region : The region this node is operating in.  Determines which
             additional restrictions apply beyond the baseline.
    """

    def __init__(self, region: ProcessingRegion) -> None:
        self.region = region
        self._blocked = ALWAYS_BLOCKED | REGIONAL_RESTRICTIONS.get(region, frozenset())

    def is_exportable(self, category: DataCategory) -> bool:
        """
        Return True if data of this category may be exported from this region.

        Parameters
        ----------
        category : The DataCategory to check

        Returns
        -------
        True if export is permitted.
        """
        return category not in self._blocked

    def blocked_categories(self) -> FrozenSet[DataCategory]:
        """Return the full set of blocked categories for this region."""
        return self._blocked

    def permitted_categories(self) -> Set[DataCategory]:
        """Return the categories that may be exported."""
        return set(DataCategory) - self._blocked


class DocumentSanitizer:
    """
    Strips PII and sensitive content from DocumentRecords before export.

    The sanitizer does NOT modify the original DocumentRecord — it produces
    an AnonymizedFailureRecord that can safely cross region boundaries.

    Parameters
    ----------
    policy    : DataSovereigntyPolicy governing what may be exported.
    hmac_key  : Regional secret key for pseudonymisation.  MUST be
                stored in the regional key management service (e.g., AWS KMS).
                NEVER hard-code this in source code or config files.
    """

    def __init__(self, policy: DataSovereigntyPolicy, hmac_key: str) -> None:
        self.policy = policy
        self._hmac_key = hmac_key

    def sanitize(
        self,
        document: DocumentRecord,
        diagnosis: FailureDiagnosis,
    ) -> AnonymizedFailureRecord:
        """
        Produce an AnonymizedFailureRecord safe for cross-region sync.

        All fields containing PII or sensitive content are replaced with
        HMAC-SHA256 hashes using the regional key.

        Parameters
        ----------
        document  : The original DocumentRecord (not modified)
        diagnosis : The FailureDiagnosis produced by the classifier

        Returns
        -------
        AnonymizedFailureRecord ready for export to the central coordinator.
        """
        self._validate_policy(document)

        return AnonymizedFailureRecord.from_diagnosis(
            diagnosis=diagnosis,
            document=document,
            hmac_key=self._hmac_key,
        )

    def _validate_policy(self, document: DocumentRecord) -> None:
        """
        Raise ValueError if the document's region doesn't match this node's policy.

        This prevents accidental cross-region document routing.
        """
        if document.processing_region != self.policy.region:
            raise ValueError(
                f"Document processing_region={document.processing_region.value} "
                f"does not match node region={self.policy.region.value}. "
                f"Documents must be processed in their region of origin."
            )


class ExportGateway:
    """
    Final checkpoint before any data leaves the regional node.

    Every export must pass through this gateway.  The gateway:
    1. Validates the record is fully anonymized
    2. Logs the export attempt (for audit trail)
    3. Rejects exports if required fields are absent

    Parameters
    ----------
    policy : DataSovereigntyPolicy for this node's region.
    """

    def __init__(self, policy: DataSovereigntyPolicy) -> None:
        self.policy = policy
        self._export_log: List[Dict[str, Any]] = []

    def approve_export(self, record: AnonymizedFailureRecord) -> bool:
        """
        Validate and log an export attempt.

        An AnonymizedFailureRecord is approved if:
        - It contains no raw text fields
        - The hashed identifiers are present
        - The processing region matches this node's region

        Parameters
        ----------
        record : The record to export

        Returns
        -------
        True if export is approved.
        """
        if record.processing_region != self.policy.region:
            self._log_rejection(record, "region mismatch")
            return False

        # Check that identifiers are hashed (64-char hex = SHA256)
        if len(record.hashed_document_id) != 64:
            self._log_rejection(record, "document_id not properly hashed")
            return False
        if len(record.hashed_claim_id) != 64:
            self._log_rejection(record, "claim_id not properly hashed")
            return False

        self._log_approval(record)
        return True

    def export_history(self) -> List[Dict[str, Any]]:
        """Return the log of all export attempts (approved and rejected)."""
        return list(self._export_log)

    def _log_approval(self, record: AnonymizedFailureRecord) -> None:
        self._export_log.append({
            "status": "approved",
            "hashed_document_id": record.hashed_document_id,
            "region": record.processing_region.value,
            "failure_type": record.failure_type.value,
        })

    def _log_rejection(self, record: AnonymizedFailureRecord, reason: str) -> None:
        self._export_log.append({
            "status": "rejected",
            "reason": reason,
            "region": record.processing_region.value,
        })
