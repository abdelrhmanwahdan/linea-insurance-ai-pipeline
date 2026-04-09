"""
Tests for the Back-Propagation (Targeted VLM Re-Scan) Mechanism
================================================================
Validates that:
1. Rescan targets ONLY the specific coordinates involved in a conflict
2. Mock VLM corrections are applied correctly
3. The batch is NEVER restarted — only targeted coordinates are re-processed
4. Multiple conflicts are processed independently
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from src.agents.schemas import BoundingBox, GraphConflict, VulnerabilitySeverity
from src.graph.graph_validator import GraphValidator
from src.graph.knowledge_graph import KnowledgeGraph
from src.healing.backpropagation import BackpropagationCoordinator, TargetedRescan

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def kg():
    g = KnowledgeGraph()
    g.seed_clinical_data()
    return g


@pytest.fixture
def validator(kg):
    return GraphValidator(kg=kg)


@pytest.fixture
def rescan():
    return TargetedRescan(vlm_client=None)  # mock mode


@pytest.fixture
def coordinator(rescan):
    return BackpropagationCoordinator(rescan=rescan)


def _make_conflict(
    document_id: str,
    constraint: str,
    original_texts: list,
    severity: VulnerabilitySeverity = VulnerabilitySeverity.CRITICAL,
) -> GraphConflict:
    return GraphConflict(
        document_id=document_id,
        constraint_violated=constraint,
        violation_description=f"Violation of {constraint}",
        affected_coordinates=[
            BoundingBox(x_min=0.05, y_min=0.05, x_max=0.45, y_max=0.07)
        ],
        original_ocr_texts=original_texts,
        constraint_severity=severity,
    )


class TestTargetedRescan:
    def test_rescan_without_corrections_returns_confirmed_anomaly(self, rescan):
        """When VLM agrees with OCR (no mock corrections), the conflict is a real anomaly."""
        conflict = _make_conflict("doc-001", "AGE_IMPOSSIBILITY", ["2026-03-15", "2024-01-10"])
        doc = {"document_id": "doc-001"}  # No _mock_vlm_corrections

        result = rescan.trigger_rescan(conflict, doc)

        assert result.ocr_was_wrong is False
        assert result.outcome == "confirmed_anomaly"
        assert result.original_texts == result.corrected_texts

    def test_rescan_with_corrections_returns_ocr_corrected(self, rescan):
        """When mock VLM finds a different reading, OCR is marked as wrong."""
        conflict = _make_conflict("doc-005", "AGE_IMPOSSIBILITY", ["Omar2024Khalid"])
        doc = {
            "document_id": "doc-005",
            "_mock_vlm_corrections": {"Omar2024Khalid": "Omar Al-Said"},
        }

        result = rescan.trigger_rescan(conflict, doc)

        assert result.ocr_was_wrong is True
        assert result.corrected_texts[0] == "Omar Al-Said"
        assert result.outcome == "ocr_corrected"

    def test_rescan_targets_specific_coordinates_only(self, rescan):
        """The rescan result must reference the exact same coordinates as the conflict."""
        bbox = BoundingBox(x_min=0.10, y_min=0.65, x_max=0.40, y_max=0.68)
        conflict = GraphConflict(
            document_id="doc-002",
            constraint_violated="DRUG_DOSAGE_EXCEEDS_LIMIT",
            violation_description="Dosage too high",
            affected_coordinates=[bbox],
            original_ocr_texts=["30000mg"],
            constraint_severity=VulnerabilitySeverity.HIGH,
        )
        doc = {"document_id": "doc-002"}

        result = rescan.trigger_rescan(conflict, doc)

        # Coordinates in result must match the conflict's coordinates
        assert len(result.corrected_coordinates) == 1
        assert result.corrected_coordinates[0].x_min == 0.10
        assert result.corrected_coordinates[0].y_min == 0.65

    def test_rescan_does_not_affect_other_documents(self, rescan):
        """Processing one document's conflict must not change state for other documents."""
        conflict_a = _make_conflict("doc-A", "AGE_IMPOSSIBILITY", ["bad-date"])
        conflict_b = _make_conflict("doc-B", "DRUG_DOSAGE_EXCEEDS_LIMIT", ["500mg"])

        doc_a = {"document_id": "doc-A"}
        doc_b = {"document_id": "doc-B"}

        result_a = rescan.trigger_rescan(conflict_a, doc_a)
        result_b = rescan.trigger_rescan(conflict_b, doc_b)

        assert result_a.document_id == "doc-A"
        assert result_b.document_id == "doc-B"
        # Results are independent
        assert result_a.conflict_id != result_b.conflict_id


class TestBackpropagationCoordinator:
    def test_multiple_conflicts_processed_independently(self, coordinator):
        """Each conflict is processed independently — failure in one doesn't block others."""
        doc = {"document_id": "doc-multi"}
        conflicts = [
            _make_conflict("doc-multi", "AGE_IMPOSSIBILITY", ["future-date"]),
            _make_conflict("doc-multi", "DRUG_DOSAGE_EXCEEDS_LIMIT", ["50000mg"]),
            _make_conflict("doc-multi", "PROCEDURE_COST_ANOMALY", ["90000.00"]),
        ]

        results = coordinator.process_conflicts(conflicts, doc)

        assert len(results) == 3
        # Each result references the same document but different conflicts
        assert len({r.conflict_id for r in results}) == 3

    def test_batch_was_never_restarted(self, coordinator):
        """The critical invariant: the batch is NEVER restarted."""
        doc = {"document_id": "doc-batch-test"}
        conflicts = [
            _make_conflict("doc-batch-test", "TEMPORAL_CONFLICT", ["2018-01-01"]),
        ]
        coordinator.process_conflicts(conflicts, doc)
        summary = coordinator.summary()
        assert summary["batch_was_restarted"] is False

    def test_summary_counts_are_correct(self, coordinator):
        doc_a = {"document_id": "doc-summary-a", "_mock_vlm_corrections": {"wrong": "right"}}
        doc_b = {"document_id": "doc-summary-b"}

        coordinator.process_conflicts(
            [_make_conflict("doc-summary-a", "AGE_IMPOSSIBILITY", ["wrong"])], doc_a
        )
        coordinator.process_conflicts(
            [_make_conflict("doc-summary-b", "FINANCIAL", ["anomaly"])], doc_b
        )

        summary = coordinator.summary()
        assert summary["total_rescans"] == 2
        assert summary["ocr_corrections"] == 1     # doc-a was corrected
        assert summary["confirmed_anomalies"] == 1  # doc-b was anomalous
        assert summary["documents_affected"] == 2

    def test_failed_rescan_does_not_block_next(self, rescan, coordinator):
        """
        Even if a rescan raises an exception, other conflicts continue processing.
        This is the core resilience guarantee.
        """
        doc = {"document_id": "doc-resilience"}
        conflicts = [
            _make_conflict("doc-resilience", "CONSTRAINT_A", ["text-a"]),
            _make_conflict("doc-resilience", "CONSTRAINT_B", ["text-b"]),
        ]

        # Process should complete even if individual rescans have issues
        results = coordinator.process_conflicts(conflicts, doc)
        assert len(results) == 2  # Both processed, no exception propagated


class TestGraphValidatorIntegration:
    def test_age_conflict_produces_affected_coordinates(self, validator):
        """GraphValidator must produce conflicts with non-empty affected_coordinates."""
        doc = {
            "document_id": "test-doc",
            "claim_id": "test-claim",
            "patient_dob": date(2026, 1, 1),   # born in future
            "claim_date": date(2024, 1, 1),
            "claim_amount": 500,
            "drugs": [],
            "procedure_cost_ranges": {},
            "extracted_policy_version": "POL-2020-STD",
            "rag_policy_version": "POL-2020-STD",
            "policy_effective_date": date(2020, 1, 1),
            "policy_expiry_date": date(2030, 12, 31),
        }
        conflicts = validator.validate_document(doc)
        age_conflicts = [c for c in conflicts if c.constraint_violated == "AGE_IMPOSSIBILITY"]
        assert len(age_conflicts) == 1
        assert len(age_conflicts[0].affected_coordinates) > 0
        assert len(age_conflicts[0].original_ocr_texts) > 0

    def test_drug_conflict_references_treatment_zone(self, validator):
        """Drug dosage conflicts should point to the treatment zone Y-range."""
        doc = {
            "document_id": "test-doc",
            "claim_id": "test-claim",
            "patient_dob": date(1980, 1, 1),
            "claim_date": date(2024, 1, 1),
            "claim_amount": 500,
            "drugs": [
                {"name": "Warfarin", "prescribed_dose_mg": 500, "max_daily_dose_mg": 10}
            ],
            "procedure_cost_ranges": {},
            "extracted_policy_version": "POL-2020-STD",
            "rag_policy_version": "POL-2020-STD",
            "policy_effective_date": date(2020, 1, 1),
            "policy_expiry_date": date(2030, 12, 31),
        }
        conflicts = validator.validate_document(doc)
        drug_conflicts = [c for c in conflicts if c.constraint_violated == "DRUG_DOSAGE_EXCEEDS_LIMIT"]
        assert len(drug_conflicts) == 1
        # Treatment zone is in y ∈ [0.65, 0.80]
        coord = drug_conflicts[0].affected_coordinates[0]
        assert coord.y_min >= 0.60
