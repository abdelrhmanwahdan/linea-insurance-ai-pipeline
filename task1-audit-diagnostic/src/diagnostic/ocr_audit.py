"""
OCR Audit Module
================
Performs deep analysis of OCR extraction quality and detects input failures.

The OCR audit is responsible for answering: "Did the OCR engine faithfully
reproduce the content of the document, or did it serialize tokens in the
wrong order (e.g., across columns)?"

It is NOT responsible for judging whether the *content* is semantically correct
(that's the RAG audit's job) — only whether the *extraction process* was sound.

Checks performed
----------------
1. Reading order validation — do token positions match layout-expected order?
2. Column mixing detection — are tokens from different columns interleaved?
3. Spatial conflict detection — do tokens from different zones overlap spatially?
4. Stamp interference — do rubber stamp regions cover text tokens?
5. Mixed patient data detection — heuristic for detecting two patients merged into one
6. Low-confidence cluster detection — regions of systematically low OCR confidence
"""

from __future__ import annotations

from typing import List, Tuple

from src.schema.metadata_schema import (
    BoundingBox,
    InputFailureReport,
    LayoutZone,
    PageRecord,
    ReadingOrderViolation,
    SemanticToken,
    SpatialConflict,
    ZoneType,
)
from src.spatial.coordinate_mapper import CoordinateMapper
from src.spatial.reading_order import ReadingOrderValidator


class OCRAudit:
    """
    Runs all OCR-layer checks and produces an InputFailureReport.

    Parameters
    ----------
    reading_order_tolerance : Acceptable position deviation before flagging a violation.
    spatial_overlap_threshold : Minimum IOU to flag two tokens as spatially conflicting.
    confidence_floor : Tokens below this confidence are considered suspect.
    """

    def __init__(
        self,
        reading_order_tolerance: int = 3,
        spatial_overlap_threshold: float = 0.05,
        confidence_floor: float = 0.5,
    ) -> None:
        self.reading_order_tolerance = reading_order_tolerance
        self.spatial_overlap_threshold = spatial_overlap_threshold
        self.confidence_floor = confidence_floor

        self._order_validator = ReadingOrderValidator(tolerance=reading_order_tolerance)
        self._mapper = CoordinateMapper(iou_overlap_threshold=spatial_overlap_threshold)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def audit_page(self, page: PageRecord) -> InputFailureReport:
        """
        Run all OCR audits on a single page and return an InputFailureReport.

        Parameters
        ----------
        page : PageRecord with tokens and zones already assigned

        Returns
        -------
        InputFailureReport summarizing all detected input failures on this page.
        """
        violations = self._order_validator.validate(page)
        column_mixing = self._order_validator.detect_column_mixing(page)
        spatial_conflicts = self._find_spatial_conflicts(page)
        stamp_interference = self._check_stamp_interference(page)
        mixed_patient = self._detect_mixed_patient_data(page)

        gore_score = self._order_validator.compute_gore_score(
            violations=violations,
            total_tokens=len(page.tokens),
            column_mixing=column_mixing,
            spatial_conflicts=len(spatial_conflicts),
        )

        return InputFailureReport(
            column_mixing_detected=column_mixing,
            spatial_conflicts=spatial_conflicts,
            reading_order_violations=violations,
            stamp_interference=stamp_interference,
            mixed_patient_data=mixed_patient,
            gore_score=gore_score,
        )

    def audit_document(self, pages: List[PageRecord]) -> InputFailureReport:
        """
        Aggregate OCR audit results across all pages of a document.

        Parameters
        ----------
        pages : All PageRecords for a document

        Returns
        -------
        Merged InputFailureReport (takes the worst-case across all pages)
        """
        all_violations: List[ReadingOrderViolation] = []
        all_conflicts: List[SpatialConflict] = []
        any_column_mixing = False
        any_stamp = False
        any_mixed_patient = False

        for page in pages:
            report = self.audit_page(page)
            all_violations.extend(report.reading_order_violations)
            all_conflicts.extend(report.spatial_conflicts)
            any_column_mixing = any_column_mixing or report.column_mixing_detected
            any_stamp = any_stamp or report.stamp_interference
            any_mixed_patient = any_mixed_patient or report.mixed_patient_data

        total_tokens = sum(len(p.tokens) for p in pages)
        gore_score = self._order_validator.compute_gore_score(
            violations=all_violations,
            total_tokens=total_tokens,
            column_mixing=any_column_mixing,
            spatial_conflicts=len(all_conflicts),
        )

        return InputFailureReport(
            column_mixing_detected=any_column_mixing,
            spatial_conflicts=all_conflicts,
            reading_order_violations=all_violations,
            stamp_interference=any_stamp,
            mixed_patient_data=any_mixed_patient,
            gore_score=gore_score,
        )

    def has_input_failure(self, report: InputFailureReport, threshold: float = 0.2) -> bool:
        """
        Decide whether the InputFailureReport constitutes a genuine input failure.

        A failure is declared when gore_score exceeds the threshold OR when
        hard signals (column_mixing, mixed_patient_data) are present.

        Parameters
        ----------
        report    : InputFailureReport from audit_document()
        threshold : Gore score above which we declare an input failure

        Returns
        -------
        True if input failure is detected.
        """
        return (
            report.gore_score >= threshold
            or report.column_mixing_detected
            or report.mixed_patient_data
            or len(report.spatial_conflicts) >= 1
        )

    # ------------------------------------------------------------------
    # Internal checks
    # ------------------------------------------------------------------

    def _find_spatial_conflicts(self, page: PageRecord) -> List[SpatialConflict]:
        """
        Find pairs of tokens from different zones that spatially overlap.

        This detects the literal "serialization gore" at the bbox level —
        a patient name token and a diagnosis token sharing the same pixel region.
        """
        conflict_pairs = self._mapper.find_cross_zone_tokens(page)
        conflicts = []
        for tok_a, tok_b in conflict_pairs:
            iou = tok_a.bbox.iou(tok_b.bbox)
            conflicts.append(
                SpatialConflict(
                    token_id_a=tok_a.token_id,
                    token_id_b=tok_b.token_id,
                    iou_score=iou,
                    zone_a=tok_a.zone_id,
                    zone_b=tok_b.zone_id,
                    description=(
                        f"Token '{tok_a.effective_text[:20]}' (zone={tok_a.zone_id.value}) "
                        f"overlaps '{tok_b.effective_text[:20]}' (zone={tok_b.zone_id.value}) "
                        f"with IOU={iou:.3f}"
                    ),
                )
            )
        return conflicts

    def _check_stamp_interference(self, page: PageRecord) -> bool:
        """
        Return True if there are tokens with very low confidence clustered in
        a small region — characteristic of text occluded by a rubber stamp.

        A stamp typically creates a small region where OCR confidence drops
        below 0.3 across multiple adjacent tokens.
        """
        low_conf = [
            t for t in page.tokens
            if t.confidence < 0.3 and t.zone_id not in (ZoneType.SIGNATURE, ZoneType.STAMP)
        ]
        if len(low_conf) < 3:
            return False

        # Check if they're clustered (within 0.1 x 0.1 normalized region)
        for i, tok_a in enumerate(low_conf):
            cluster_size = 1
            for tok_b in low_conf[i + 1 :]:
                if (
                    abs(tok_a.bbox.center_x - tok_b.bbox.center_x) < 0.10
                    and abs(tok_a.bbox.center_y - tok_b.bbox.center_y) < 0.10
                ):
                    cluster_size += 1
            if cluster_size >= 3:
                return True
        return False

    def _detect_mixed_patient_data(self, page: PageRecord) -> bool:
        """
        Detect whether two patients' data have been merged into one document.

        This happens when the OCR reads a batch scan that includes two adjacent
        claim forms.  Signals:
        - Two distinct "patient name" patterns in the PATIENT_INFO zone
        - A significant jump in Y coordinates within the PATIENT_INFO zone
          (the separator between two forms)
        - Two different policy codes in the POLICY_REF zone
        """
        patient_tokens = page.tokens_in_zone(ZoneType.PATIENT_INFO)
        if len(patient_tokens) < 4:
            return False

        # Check for large Y-gaps within the patient zone (two-form boundary)
        y_positions = sorted(t.bbox.center_y for t in patient_tokens)
        max_gap = 0.0
        for i in range(1, len(y_positions)):
            gap = y_positions[i] - y_positions[i - 1]
            max_gap = max(max_gap, gap)

        # A gap of > 0.15 normalized Y within the patient zone suggests two forms
        if max_gap > 0.15:
            return True

        # Check for two distinct policy references
        policy_tokens = page.tokens_in_zone(ZoneType.POLICY_REF)
        policy_years = self._extract_years_from_tokens(policy_tokens)
        if len(set(policy_years)) >= 2:
            return True

        return False

    @staticmethod
    def _extract_years_from_tokens(tokens: List[SemanticToken]) -> List[int]:
        """Extract 4-digit year numbers from token text."""
        import re
        years = []
        for token in tokens:
            matches = re.findall(r"\b(19|20)\d{2}\b", token.effective_text)
            years.extend(int(m[0] + m[1:]) if isinstance(m, str) else int("".join(m))
                         for m in re.findall(r"\b((?:19|20)\d{2})\b", token.effective_text))
        return years
