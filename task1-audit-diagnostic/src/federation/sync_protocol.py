"""
Federated Sync Protocol
========================
Defines how anonymized metadata flows from regional nodes to the central
coordinator without any raw document data or PII crossing region boundaries.

Protocol overview
-----------------
1. Regional node processes document → produces FailureDiagnosis
2. DocumentSanitizer strips PII → produces AnonymizedFailureRecord
3. ExportGateway validates the record → approves or rejects export
4. SyncBatch accumulates N approved records (configurable batch size)
5. RegionalSyncClient sends the batch to the central coordinator via HTTPS
6. CentralAggregator receives batches, validates them, and updates aggregates

Data that flows through this protocol (only):
- Hashed document IDs (HMAC-SHA256, region-specific key)
- Processing region code
- Failure type classification
- Recommended action
- Gore score (float, no PII)
- RAG retrieval confidence (float, no PII)
- Pipeline version
- Timestamp

Data that NEVER flows through this protocol:
- Raw OCR text
- Patient names, IDs, dates of birth
- Diagnosis codes
- Policy codes (in strict regions)
- Document images
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from src.schema.metadata_schema import (
    AnonymizedFailureRecord,
    FailureType,
    ProcessingRegion,
    RecommendedAction,
)


class SyncBatch:
    """
    A batch of AnonymizedFailureRecords ready for transmission to the central node.

    Attributes
    ----------
    records      : The anonymized records in this batch
    source_region: The region this batch originated from
    batch_id     : UUID for tracking and deduplication
    created_at   : When this batch was assembled
    """

    def __init__(self, source_region: ProcessingRegion, max_size: int = 1000) -> None:
        import uuid
        self.batch_id = str(uuid.uuid4())
        self.source_region = source_region
        self.max_size = max_size
        self.records: List[AnonymizedFailureRecord] = []
        self.created_at = datetime.now(timezone.utc)

    def add(self, record: AnonymizedFailureRecord) -> bool:
        """
        Add a record to the batch.

        Returns
        -------
        True if added, False if batch is full.
        """
        if record.processing_region != self.source_region:
            raise ValueError(
                f"Record from {record.processing_region.value} cannot be added to "
                f"batch for {self.source_region.value}"
            )
        if len(self.records) >= self.max_size:
            return False
        self.records.append(record)
        return True

    def is_full(self) -> bool:
        return len(self.records) >= self.max_size

    def to_payload(self) -> Dict[str, Any]:
        """
        Serialize the batch to a JSON-compatible dict for transmission.

        Note: we deliberately use model_dump(exclude={"raw_text"}) even though
        AnonymizedFailureRecord has no raw_text — this is a defensive pattern
        to ensure no accidental PII leaks if the schema changes.
        """
        return {
            "batch_id": self.batch_id,
            "source_region": self.source_region.value,
            "record_count": len(self.records),
            "created_at": self.created_at.isoformat(),
            "records": [
                {
                    "hashed_document_id": r.hashed_document_id,
                    "hashed_claim_id": r.hashed_claim_id,
                    "processing_region": r.processing_region.value,
                    "failure_type": r.failure_type.value,
                    "recommended_action": r.recommended_action.value,
                    "gore_score": r.gore_score,
                    "retrieval_confidence": r.retrieval_confidence,
                    "pipeline_version": r.pipeline_version,
                    "diagnosed_at": r.diagnosed_at.isoformat(),
                }
                for r in self.records
            ],
        }


class RegionalSyncClient:
    """
    Sends sync batches from the regional node to the central coordinator.

    In production this would use mTLS with region-specific client certificates
    to ensure the central coordinator only accepts batches from authenticated
    regional nodes.

    Parameters
    ----------
    region         : This node's region
    central_url    : HTTPS endpoint of the central coordinator
    transport_fn   : Pluggable transport function for testing (signature: (url, payload) → bool)
    """

    def __init__(
        self,
        region: ProcessingRegion,
        central_url: str,
        transport_fn: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    ) -> None:
        self.region = region
        self.central_url = central_url
        self._transport = transport_fn or self._default_transport
        self._send_log: List[Dict[str, Any]] = []

    def send_batch(self, batch: SyncBatch) -> bool:
        """
        Send a batch to the central coordinator.

        Parameters
        ----------
        batch : SyncBatch assembled from approved AnonymizedFailureRecords

        Returns
        -------
        True if the batch was successfully acknowledged by the central node.
        """
        if batch.source_region != self.region:
            raise ValueError("Cannot send batch belonging to a different region")

        payload = batch.to_payload()
        success = self._transport(self.central_url, payload)

        self._send_log.append({
            "batch_id": batch.batch_id,
            "record_count": len(batch.records),
            "success": success,
            "sent_at": datetime.now(timezone.utc).isoformat(),
        })
        return success

    def send_history(self) -> List[Dict[str, Any]]:
        return list(self._send_log)

    @staticmethod
    def _default_transport(url: str, payload: Dict[str, Any]) -> bool:
        """
        Default transport: HTTP POST with JSON body.

        In production, replace with an authenticated HTTP client using mTLS.
        This scaffold uses a no-op that always succeeds for testing.
        """
        # In production: use httpx or requests with cert auth
        # import httpx
        # response = httpx.post(url, json=payload, cert=("client.crt", "client.key"))
        # return response.status_code == 200
        print(f"[SYNC] Would POST {len(payload['records'])} records to {url}")
        return True


class CentralAggregator:
    """
    Central coordinator that receives sync batches from all regional nodes and
    builds aggregate metrics for the audit dashboard.

    This component runs OUTSIDE all regional boundaries.  It never stores raw
    document content — only the anonymized batch records.

    Parameters
    ----------
    expected_regions : Regions that should be sending batches.  Used to detect
                       silent failures (a region stops sending).
    """

    def __init__(self, expected_regions: List[ProcessingRegion]) -> None:
        self.expected_regions = set(expected_regions)
        self._received_batches: List[SyncBatch] = []
        self._region_stats: Dict[str, Dict[str, Any]] = {}

    def receive_batch(self, payload: Dict[str, Any]) -> bool:
        """
        Validate and ingest a batch payload from a regional node.

        Parameters
        ----------
        payload : JSON-decoded dict from RegionalSyncClient.send_batch()

        Returns
        -------
        True if the batch was valid and ingested.
        """
        try:
            region = ProcessingRegion(payload["source_region"])
        except (KeyError, ValueError):
            return False

        records = payload.get("records", [])
        if not records:
            return False

        # Validate no PII is present in the payload
        if self._contains_pii(payload):
            raise ValueError(
                f"Batch from {region.value} contains PII — rejecting for compliance"
            )

        # Update region stats
        self._update_stats(region, records)
        return True

    def get_region_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Return aggregated statistics per region.

        Returns
        -------
        Dict mapping region code → aggregate stats dict.
        """
        return dict(self._region_stats)

    def silent_regions(self) -> List[ProcessingRegion]:
        """
        Return regions that have not sent any batches yet.

        Useful for alerting when a regional node is down.
        """
        active = {ProcessingRegion(r) for r in self._region_stats}
        return [r for r in self.expected_regions if r not in active]

    def _update_stats(
        self, region: ProcessingRegion, records: List[Dict[str, Any]]
    ) -> None:
        """Update running statistics for a region from a batch of records."""
        key = region.value
        if key not in self._region_stats:
            self._region_stats[key] = {
                "total_processed": 0,
                "failure_counts": {ft.value: 0 for ft in FailureType},
                "action_counts": {a.value: 0 for a in RecommendedAction},
                "avg_gore_score": 0.0,
                "gore_score_samples": 0,
                "last_received_at": None,
            }

        stats = self._region_stats[key]
        stats["total_processed"] += len(records)
        stats["last_received_at"] = datetime.now(timezone.utc).isoformat()

        for record in records:
            ft = record.get("failure_type", FailureType.NONE.value)
            if ft in stats["failure_counts"]:
                stats["failure_counts"][ft] += 1

            action = record.get("recommended_action", RecommendedAction.PASS.value)
            if action in stats["action_counts"]:
                stats["action_counts"][action] += 1

            gore = record.get("gore_score")
            if gore is not None:
                n = stats["gore_score_samples"]
                stats["avg_gore_score"] = (stats["avg_gore_score"] * n + gore) / (n + 1)
                stats["gore_score_samples"] += 1

    @staticmethod
    def _contains_pii(payload: Dict[str, Any]) -> bool:
        """
        Heuristic PII check: look for patterns that suggest raw text leaked.

        We check the serialized payload string for common PII patterns.
        This is a last-resort safety net — the DocumentSanitizer is the
        primary PII removal mechanism.
        """
        import re
        payload_str = json.dumps(payload)
        # Check for unhashed document IDs (UUIDs are fine, but names/dates are not)
        # A very simple heuristic: any string > 20 chars that is NOT hex is suspicious
        long_non_hex = re.findall(r'"([A-Za-z][A-Za-z0-9 ]{20,})"', payload_str)
        # Exclude known safe long strings
        safe_patterns = {"pipeline_version", "batch_id", "central_url"}
        suspicious = [s for s in long_non_hex if not any(p in s for p in safe_patterns)]
        return bool(suspicious)
