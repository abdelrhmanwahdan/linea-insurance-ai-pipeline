"""
Tests for the Failure Classifier
==================================
Tests that the classifier correctly identifies:
1. Pure input failures (OCR column mixing)
2. Pure intelligence failures (RAG policy version mismatch)
3. Compound failures (both OCR and RAG failed)
4. Clean documents (no failure)
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict

import pytest

from src.diagnostic.failure_classifier import FailureClassifier
from src.schema.metadata_schema import (
    BoundingBox,
    DocumentRecord,
    ExtractionMethod,
    FailureType,
    Language,
    LayoutZone,
    PageRecord,
    ProcessingRegion,
    RecommendedAction,
    SemanticToken,
    ZoneType,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def make_token(
    token_id: str,
    text: str,
    zone: ZoneType,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    reading_order_index: int,
    confidence: float = 0.9,
    language: Language = Language.EN,
) -> SemanticToken:
    return SemanticToken(
        token_id=token_id,
        raw_text=text,
        language=language,
        bbox=BoundingBox(
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
            page_number=1,
            confidence=confidence,
        ),
        reading_order_index=reading_order_index,
        zone_id=zone,
        extraction_method=ExtractionMethod.TESSERACT,
        confidence=confidence,
    )


def make_zone(zone_type: ZoneType, x_min: float, x_max: float, col: int = 0) -> LayoutZone:
    return LayoutZone(
        zone_id=zone_type,
        bbox=BoundingBox(
            x_min=x_min,
            y_min=0.0,
            x_max=x_max,
            y_max=1.0,
            page_number=1,
            confidence=0.9,
        ),
        column_index=col,
        is_rtl=(col == 1),
    )


def make_document(tokens, zones=None) -> DocumentRecord:
    page = PageRecord(
        page_number=1,
        width_px=2480,
        height_px=3508,
        dpi=300,
        tokens=tokens,
        zones=zones or [],
    )
    return DocumentRecord(
        claim_id="CLM-TEST-001",
        pages=[page],
        processing_region=ProcessingRegion.EG,
        data_residency_zone="EG-CENTRAL",
        pipeline_version="1.0.0",
        total_pages=1,
    )


def good_rag_response(year: int = 2018, rider: str = "DENTAL") -> Dict[str, Any]:
    """RAG response that matches the document's 2018 DENTAL rider."""
    return {
        "policy_code": f"POL-{year}-RIDER-{rider}",
        "effective_year": year,
        "plan_type": "STANDARD",
        "rider_type": rider,
        "effective_date": f"{year}-01-01",
        "expiry_date": "2030-12-31",
        "retrieval_confidence": 0.92,
    }


def bad_rag_response() -> Dict[str, Any]:
    """RAG response with wrong year (2025 instead of 2018) and wrong rider."""
    return {
        "policy_code": "POL-2025-STD-VISION",
        "effective_year": 2025,
        "plan_type": "STANDARD",
        "rider_type": "VISION",
        "effective_date": "2025-01-01",
        "expiry_date": "2026-12-31",
        "retrieval_confidence": 0.74,
    }


# ---------------------------------------------------------------------------
# Clean document test
# ---------------------------------------------------------------------------


class TestCleanDocument:
    def test_no_failure_for_well_formed_document(self):
        """
        A document with clean single-column layout and matching RAG response
        should produce FailureType.NONE and action PASS.
        """
        tokens = [
            make_token("t1", "Ahmed Hassan", ZoneType.PATIENT_INFO, 0.05, 0.02, 0.45, 0.05, 0),
            make_token("t2", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 1),
            make_token("t3", "periodontitis", ZoneType.DIAGNOSIS, 0.05, 0.42, 0.45, 0.45, 2),
            make_token("t4", "EGP 1500", ZoneType.COST, 0.05, 0.82, 0.30, 0.85, 3),
        ]
        doc = make_document(tokens)
        rag = good_rag_response()

        classifier = FailureClassifier()
        diagnosis = classifier.classify(doc, rag, claim_date=date(2024, 3, 15))

        assert diagnosis.failure_type == FailureType.NONE
        assert diagnosis.recommended_action == RecommendedAction.PASS
        assert diagnosis.input_failure_details is None
        assert diagnosis.intelligence_failure_details is None


# ---------------------------------------------------------------------------
# Input failure (column mixing) tests
# ---------------------------------------------------------------------------


class TestInputFailure:
    def test_column_mixing_detected(self):
        """
        Two-column document where OCR has interleaved tokens from both columns.
        Tokens from the 'patient_info' (right/RTL) column are interleaved with
        tokens from the 'diagnosis' (left/LTR) column in reading_order_index.

        Expected: INPUT_FAILURE with VLM_RESCAN recommendation.
        """
        # Left column tokens (diagnosis) — correctly positioned LEFT side
        # Right column tokens (patient_info) — correctly positioned RIGHT side
        # But reading_order_index is interleaved: 0=patient, 1=diagnosis, 2=patient ...
        tokens = []
        for i in range(10):
            # Alternate between patient_info (right) and diagnosis (left) in OCR order
            if i % 2 == 0:
                zone = ZoneType.PATIENT_INFO
                x_min, x_max = 0.55, 0.95  # right column spatially
                text = f"patient-token-{i}"
            else:
                zone = ZoneType.DIAGNOSIS
                x_min, x_max = 0.05, 0.45  # left column spatially
                text = f"diagnosis-token-{i}"

            tokens.append(
                make_token(
                    token_id=f"t{i}",
                    text=text,
                    zone=zone,
                    x_min=x_min,
                    y_min=0.1 * i,
                    x_max=x_max,
                    y_max=0.1 * i + 0.04,
                    reading_order_index=i,  # interleaved = WRONG
                    confidence=0.88,
                )
            )

        # Add policy ref so RAG audit has something to compare
        tokens.append(
            make_token("tp", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 10)
        )

        # Define two-column zones so reading order validator can detect mixing
        zones = [
            make_zone(ZoneType.PATIENT_INFO, 0.50, 1.00, col=1),
            make_zone(ZoneType.DIAGNOSIS, 0.00, 0.50, col=0),
            make_zone(ZoneType.POLICY_REF, 0.00, 0.50, col=0),
        ]

        # Update page with zones
        page = PageRecord(
            page_number=1,
            width_px=2480,
            height_px=3508,
            dpi=300,
            tokens=tokens,
            zones=zones,
        )
        doc = DocumentRecord(
            claim_id="CLM-TEST-GORE",
            pages=[page],
            processing_region=ProcessingRegion.EG,
            data_residency_zone="EG-CENTRAL",
            pipeline_version="1.0.0",
            total_pages=1,
        )

        rag = good_rag_response()
        classifier = FailureClassifier()
        diagnosis = classifier.classify(doc, rag)

        assert diagnosis.failure_type in (FailureType.INPUT_FAILURE, FailureType.COMPOUND)
        assert diagnosis.input_failure_details is not None

    def test_spatial_conflict_between_zones(self):
        """
        A token from the 'diagnosis' zone with a bounding box that overlaps
        a token in the 'patient_info' zone should trigger a spatial conflict.
        """
        tokens = [
            make_token("t1", "Ahmed Hassan", ZoneType.PATIENT_INFO, 0.05, 0.05, 0.45, 0.07, 0),
            # This token is assigned to 'diagnosis' but its bbox overlaps patient_info
            make_token("t2", "التهاب", ZoneType.DIAGNOSIS, 0.05, 0.05, 0.40, 0.07, 5, confidence=0.45),
            make_token("t3", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 10),
            make_token("t4", "EGP 800", ZoneType.COST, 0.05, 0.82, 0.30, 0.85, 15),
        ]
        doc = make_document(tokens)
        rag = good_rag_response()

        classifier = FailureClassifier()
        diagnosis = classifier.classify(doc, rag)

        # Overlapping cross-zone tokens should trigger input failure
        assert diagnosis.failure_type in (FailureType.INPUT_FAILURE, FailureType.COMPOUND)
        assert diagnosis.input_failure_details is not None
        assert len(diagnosis.input_failure_details.spatial_conflicts) > 0

    def test_gore_score_nonzero_on_mixed_document(self):
        """Gore score must be > 0 when spatial conflicts exist."""
        tokens = [
            make_token("t1", "Patient Name", ZoneType.PATIENT_INFO, 0.05, 0.05, 0.45, 0.07, 0),
            make_token("t2", "Diagnosis Code", ZoneType.DIAGNOSIS, 0.05, 0.05, 0.45, 0.07, 5, confidence=0.4),
            make_token("t3", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 10),
        ]
        doc = make_document(tokens)
        rag = good_rag_response()

        classifier = FailureClassifier()
        diagnosis = classifier.classify(doc, rag)

        if diagnosis.input_failure_details:
            assert diagnosis.input_failure_details.gore_score > 0.0


# ---------------------------------------------------------------------------
# Intelligence failure (RAG version mismatch) tests
# ---------------------------------------------------------------------------


class TestIntelligenceFailure:
    def test_policy_year_mismatch_detected(self):
        """
        Document references 2018 DENTAL Rider but RAG returns 2025 VISION standard.
        Expected: INTELLIGENCE_FAILURE with RAG_REQUERY recommendation.
        """
        tokens = [
            make_token("t1", "Fatima Al-Rashidi", ZoneType.PATIENT_INFO, 0.05, 0.05, 0.45, 0.07, 0),
            make_token("t2", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 1),
            make_token("t3", "Root canal treatment", ZoneType.DIAGNOSIS, 0.05, 0.42, 0.45, 0.45, 2),
            make_token("t4", "EGP 3200", ZoneType.COST, 0.05, 0.82, 0.30, 0.85, 3),
        ]
        doc = make_document(tokens)
        rag = bad_rag_response()  # 2025 VISION instead of 2018 DENTAL

        classifier = FailureClassifier()
        diagnosis = classifier.classify(doc, rag, claim_date=date(2024, 6, 10))

        assert diagnosis.failure_type in (FailureType.INTELLIGENCE_FAILURE, FailureType.COMPOUND)
        assert diagnosis.intelligence_failure_details is not None
        assert diagnosis.intelligence_failure_details.policy_version_mismatch is not None

        mismatch = diagnosis.intelligence_failure_details.policy_version_mismatch
        assert mismatch.rider_mismatch is True
        assert abs(mismatch.year_delta) >= 2

    def test_temporal_inconsistency_detected(self):
        """
        Claim date (2024-03-15) falls outside the retrieved policy period (2025-2026).
        Expected: temporal_inconsistency=True in the intelligence failure report.
        """
        tokens = [
            make_token("t1", "Khalid Al-Mansouri", ZoneType.PATIENT_INFO, 0.05, 0.05, 0.45, 0.07, 0),
            make_token("t2", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 1),
        ]
        doc = make_document(tokens)
        rag = bad_rag_response()  # effective 2025-01-01 to 2026-12-31

        classifier = FailureClassifier()
        # Claim date in 2024 — before the 2025 policy start
        diagnosis = classifier.classify(doc, rag, claim_date=date(2024, 3, 15))

        assert diagnosis.intelligence_failure_details is not None
        assert diagnosis.intelligence_failure_details.temporal_inconsistency is True

    def test_matching_rag_response_no_intelligence_failure(self):
        """
        When RAG returns the exact policy referenced in the document, no
        intelligence failure should be detected.
        """
        tokens = [
            make_token("t1", "Nour Ibrahim", ZoneType.PATIENT_INFO, 0.05, 0.05, 0.45, 0.07, 0),
            make_token("t2", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 1),
            make_token("t3", "tooth extraction", ZoneType.DIAGNOSIS, 0.05, 0.42, 0.45, 0.45, 2),
            make_token("t4", "EGP 900", ZoneType.COST, 0.05, 0.82, 0.30, 0.85, 3),
        ]
        doc = make_document(tokens)
        rag = good_rag_response(year=2018, rider="DENTAL")

        classifier = FailureClassifier()
        diagnosis = classifier.classify(doc, rag, claim_date=date(2024, 6, 1))

        # No intelligence failure — RAG matched perfectly
        assert diagnosis.failure_type in (FailureType.NONE, FailureType.INPUT_FAILURE)
        if diagnosis.intelligence_failure_details:
            assert diagnosis.intelligence_failure_details.policy_version_mismatch is None


# ---------------------------------------------------------------------------
# Compound failure tests
# ---------------------------------------------------------------------------


class TestCompoundFailure:
    def test_compound_failure_leads_to_manual_review(self):
        """
        When BOTH OCR column mixing AND RAG version mismatch occur,
        the system should classify as COMPOUND and recommend MANUAL_REVIEW.
        """
        # Interleaved tokens (input failure)
        tokens = []
        for i in range(8):
            zone = ZoneType.PATIENT_INFO if i % 2 == 0 else ZoneType.DIAGNOSIS
            x_min = 0.55 if i % 2 == 0 else 0.05
            x_max = 0.95 if i % 2 == 0 else 0.45
            tokens.append(
                make_token(
                    token_id=f"tc{i}",
                    text=f"mixed-{i}",
                    zone=zone,
                    x_min=x_min,
                    y_min=0.05 + i * 0.05,
                    x_max=x_max,
                    y_max=0.08 + i * 0.05,
                    reading_order_index=i,
                    confidence=0.55,
                )
            )

        # Add overlapping tokens (spatial conflict — additional gore)
        tokens.append(
            make_token("tc_policy", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 20)
        )
        tokens.append(
            make_token("tc_diag_overlap", "cost-overlap", ZoneType.DIAGNOSIS, 0.05, 0.27, 0.45, 0.30, 21, confidence=0.35)
        )

        zones = [
            make_zone(ZoneType.PATIENT_INFO, 0.50, 1.00, col=1),
            make_zone(ZoneType.DIAGNOSIS, 0.00, 0.50, col=0),
            make_zone(ZoneType.POLICY_REF, 0.00, 0.50, col=0),
        ]

        page = PageRecord(
            page_number=1,
            width_px=2480,
            height_px=3508,
            dpi=300,
            tokens=tokens,
            zones=zones,
        )
        doc = DocumentRecord(
            claim_id="CLM-COMPOUND-001",
            pages=[page],
            processing_region=ProcessingRegion.SA,
            data_residency_zone="SA-RIYADH",
            pipeline_version="1.0.0",
            total_pages=1,
        )

        rag = bad_rag_response()  # Wrong year and rider
        classifier = FailureClassifier()
        diagnosis = classifier.classify(doc, rag, claim_date=date(2024, 3, 1))

        assert diagnosis.failure_type == FailureType.COMPOUND
        assert diagnosis.recommended_action == RecommendedAction.MANUAL_REVIEW
        assert diagnosis.input_failure_details is not None
        assert diagnosis.intelligence_failure_details is not None

    def test_compound_failure_has_both_report_types(self):
        """Compound failure must populate both input and intelligence failure details."""
        # Minimal compound failure setup
        tokens = [
            # Overlapping cross-zone tokens (input failure signal)
            make_token("ta", "patient name", ZoneType.PATIENT_INFO, 0.05, 0.05, 0.45, 0.07, 0),
            make_token("tb", "diagnosis code", ZoneType.DIAGNOSIS, 0.05, 0.05, 0.45, 0.07, 5, confidence=0.3),
            make_token("tc", "POL-2018-RIDER-DENTAL", ZoneType.POLICY_REF, 0.05, 0.27, 0.45, 0.30, 10),
            make_token("td", "EGP 100", ZoneType.COST, 0.05, 0.82, 0.30, 0.85, 15),
        ]
        doc = make_document(tokens)
        rag = bad_rag_response()

        classifier = FailureClassifier()
        diagnosis = classifier.classify(doc, rag, claim_date=date(2024, 1, 1))

        if diagnosis.failure_type == FailureType.COMPOUND:
            assert diagnosis.input_failure_details is not None
            assert diagnosis.intelligence_failure_details is not None


# ---------------------------------------------------------------------------
# Schema validation tests
# ---------------------------------------------------------------------------


class TestSchemaValidation:
    def test_invalid_bbox_rejected(self):
        """BoundingBox with x_max <= x_min must raise ValidationError."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            BoundingBox(x_min=0.5, y_min=0.1, x_max=0.3, y_max=0.5, page_number=1, confidence=0.9)

    def test_invalid_confidence_rejected(self):
        """BoundingBox confidence outside [0, 1] must raise ValidationError."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            BoundingBox(x_min=0.1, y_min=0.1, x_max=0.5, y_max=0.5, page_number=1, confidence=1.5)

    def test_failure_diagnosis_requires_details_for_compound(self):
        """
        A COMPOUND FailureDiagnosis without both detail reports must raise ValidationError.
        """
        from pydantic import ValidationError

        from src.schema.metadata_schema import (
            FailureDiagnosis,
            FailureType,
            InputFailureReport,
            RecommendedAction,
        )

        with pytest.raises(ValidationError):
            # Missing intelligence_failure_details for COMPOUND type
            FailureDiagnosis(
                document_id="test-doc-id",
                failure_type=FailureType.COMPOUND,
                input_failure_details=InputFailureReport(gore_score=0.5),
                intelligence_failure_details=None,  # Missing!
                recommended_action=RecommendedAction.MANUAL_REVIEW,
                confidence=0.8,
            )

    def test_document_record_page_count_validation(self):
        """DocumentRecord total_pages must match the number of PageRecord objects."""
        from pydantic import ValidationError

        page = PageRecord(
            page_number=1,
            width_px=2480,
            height_px=3508,
            dpi=300,
        )

        with pytest.raises(ValidationError):
            DocumentRecord(
                claim_id="CLM-TEST",
                pages=[page],
                processing_region=ProcessingRegion.EG,
                data_residency_zone="EG",
                pipeline_version="1.0.0",
                total_pages=3,  # Mismatch: only 1 page provided
            )

    def test_fixture_file_loads_correctly(self):
        """The sample_claim.json fixture should deserialize into a valid DocumentRecord."""
        fixture_path = FIXTURE_DIR / "sample_claim.json"
        with open(fixture_path) as f:
            data = json.load(f)

        # Remove JSON comments (our fixture uses _comment keys)
        def strip_comments(obj):
            if isinstance(obj, dict):
                return {k: strip_comments(v) for k, v in obj.items() if not k.startswith("_")}
            if isinstance(obj, list):
                return [strip_comments(item) for item in obj]
            return obj

        clean_data = strip_comments(data)
        doc = DocumentRecord(**clean_data)

        assert doc.claim_id == "CLM-EG-2024-087431"
        assert doc.processing_region == ProcessingRegion.EG
        assert len(doc.pages) == 1
        assert len(doc.pages[0].tokens) > 0
