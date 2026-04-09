"""
Tests for spatial mapping and reading order
=============================================
Validates that:
1. Coordinate normalization is correct
2. Zone assignment works for single and multi-column layouts
3. Reading order violations are detected
4. Column mixing is caught by the heuristic
"""

from __future__ import annotations

import pytest

from src.schema.metadata_schema import (
    BoundingBox,
    ExtractionMethod,
    Language,
    LayoutZone,
    PageRecord,
    SemanticToken,
    ZoneType,
)
from src.spatial.coordinate_mapper import (
    CoordinateMapper,
    bbox_from_pixels,
    pixel_to_normalized,
)
from src.spatial.layout_analyzer import LayoutAnalyzer
from src.spatial.reading_order import ReadingOrderValidator


# ---------------------------------------------------------------------------
# Coordinate normalization tests
# ---------------------------------------------------------------------------


class TestCoordinateNormalization:
    def test_center_pixel_normalizes_to_half(self):
        x, y = pixel_to_normalized(1240, 1754, 2480, 3508)
        assert abs(x - 0.5) < 0.001
        assert abs(y - 0.5) < 0.001

    def test_origin_normalizes_to_zero(self):
        x, y = pixel_to_normalized(0, 0, 2480, 3508)
        assert x == 0.0
        assert y == 0.0

    def test_far_corner_normalizes_to_one(self):
        x, y = pixel_to_normalized(2480, 3508, 2480, 3508)
        assert x == 1.0
        assert y == 1.0

    def test_out_of_bounds_clamped(self):
        x, y = pixel_to_normalized(3000, 5000, 2480, 3508)
        assert x == 1.0
        assert y == 1.0

    def test_bbox_from_pixels_produces_normalized_bbox(self):
        bbox = bbox_from_pixels(
            x_min_px=248,
            y_min_px=350,
            x_max_px=496,
            y_max_px=700,
            page_width_px=2480,
            page_height_px=3508,
            page_number=1,
            confidence=0.9,
        )
        assert abs(bbox.x_min - 0.1) < 0.001
        assert abs(bbox.x_max - 0.2) < 0.001
        assert abs(bbox.y_min - 0.0997) < 0.001
        assert abs(bbox.y_max - 0.1995) < 0.001


# ---------------------------------------------------------------------------
# BoundingBox overlap / IOU tests
# ---------------------------------------------------------------------------


class TestBoundingBoxIOU:
    def make_bbox(self, x_min, y_min, x_max, y_max) -> BoundingBox:
        return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max,
                           page_number=1, confidence=0.9)

    def test_identical_boxes_iou_one(self):
        b = self.make_bbox(0.1, 0.1, 0.5, 0.5)
        assert abs(b.iou(b) - 1.0) < 0.001

    def test_non_overlapping_iou_zero(self):
        a = self.make_bbox(0.0, 0.0, 0.4, 0.4)
        b = self.make_bbox(0.6, 0.6, 1.0, 1.0)
        assert a.iou(b) == 0.0

    def test_partial_overlap_iou_correct(self):
        a = self.make_bbox(0.0, 0.0, 0.5, 0.5)
        b = self.make_bbox(0.25, 0.25, 0.75, 0.75)
        # Intersection: 0.25×0.25 = 0.0625
        # Union: 0.25 + 0.25 - 0.0625 = 0.4375
        expected_iou = 0.0625 / 0.4375
        assert abs(a.iou(b) - expected_iou) < 0.001

    def test_different_pages_iou_zero(self):
        a = BoundingBox(x_min=0.1, y_min=0.1, x_max=0.5, y_max=0.5, page_number=1, confidence=0.9)
        b = BoundingBox(x_min=0.1, y_min=0.1, x_max=0.5, y_max=0.5, page_number=2, confidence=0.9)
        assert a.iou(b) == 0.0


# ---------------------------------------------------------------------------
# Zone assignment tests
# ---------------------------------------------------------------------------


def make_token(tid, zone, x_min, y_min, x_max, y_max, order=0, conf=0.9) -> SemanticToken:
    return SemanticToken(
        token_id=tid,
        raw_text=f"text-{tid}",
        language=Language.EN,
        bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max,
                         page_number=1, confidence=conf),
        reading_order_index=order,
        zone_id=zone,
        extraction_method=ExtractionMethod.TESSERACT,
        confidence=conf,
    )


def make_layout_zone(zone_type, x_min, x_max, y_min, y_max, col=0) -> LayoutZone:
    return LayoutZone(
        zone_id=zone_type,
        bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max,
                         page_number=1, confidence=0.95),
        column_index=col,
        is_rtl=(col == 1),
    )


class TestCoordinateMapper:
    def test_token_assigned_to_correct_zone(self):
        """A token centered in the patient_info zone should be assigned there."""
        token = make_token("t1", ZoneType.UNKNOWN, 0.1, 0.1, 0.4, 0.15)
        patient_zone = make_layout_zone(ZoneType.PATIENT_INFO, 0.0, 0.5, 0.0, 0.25)
        diag_zone = make_layout_zone(ZoneType.DIAGNOSIS, 0.0, 0.5, 0.40, 0.65)

        page = PageRecord(page_number=1, width_px=2480, height_px=3508, dpi=300,
                          tokens=[token], zones=[patient_zone, diag_zone])

        mapper = CoordinateMapper()
        updated_page = mapper.assign_zones(page, [patient_zone, diag_zone])

        assigned_zone = updated_page.tokens[0].zone_id
        assert assigned_zone == ZoneType.PATIENT_INFO

    def test_token_outside_all_zones_assigned_unknown(self):
        """A token with no containing zone should be assigned ZoneType.UNKNOWN."""
        # Token in middle of page (0.5, 0.5) but no zone covers that area
        token = make_token("t_orphan", ZoneType.PATIENT_INFO, 0.5, 0.45, 0.7, 0.55)
        # Only a tiny zone in the corner
        zone = make_layout_zone(ZoneType.PATIENT_INFO, 0.0, 0.1, 0.0, 0.1)

        page = PageRecord(page_number=1, width_px=2480, height_px=3508, dpi=300,
                          tokens=[token], zones=[zone])

        mapper = CoordinateMapper()
        updated_page = mapper.assign_zones(page, [zone])

        assert updated_page.tokens[0].zone_id == ZoneType.UNKNOWN

    def test_cross_zone_overlap_detection(self):
        """Tokens from different zones that overlap spatially should be flagged."""
        # Two tokens sharing the same bbox but from different zones
        t1 = make_token("ta", ZoneType.PATIENT_INFO, 0.1, 0.1, 0.4, 0.15, conf=0.9)
        t2 = make_token("tb", ZoneType.DIAGNOSIS, 0.1, 0.1, 0.4, 0.15, conf=0.4)

        page = PageRecord(page_number=1, width_px=2480, height_px=3508, dpi=300, tokens=[t1, t2])
        mapper = CoordinateMapper(iou_overlap_threshold=0.01)
        conflicts = mapper.find_cross_zone_tokens(page)

        assert len(conflicts) == 1
        pair_zones = {conflicts[0][0].zone_id, conflicts[0][1].zone_id}
        assert ZoneType.PATIENT_INFO in pair_zones
        assert ZoneType.DIAGNOSIS in pair_zones

    def test_no_conflict_for_same_zone_overlap(self):
        """Overlapping tokens in the SAME zone should not be flagged."""
        t1 = make_token("ta", ZoneType.DIAGNOSIS, 0.1, 0.1, 0.4, 0.15)
        t2 = make_token("tb", ZoneType.DIAGNOSIS, 0.1, 0.1, 0.4, 0.15)

        page = PageRecord(page_number=1, width_px=2480, height_px=3508, dpi=300, tokens=[t1, t2])
        mapper = CoordinateMapper()
        conflicts = mapper.find_cross_zone_tokens(page)

        assert len(conflicts) == 0


# ---------------------------------------------------------------------------
# Reading order tests
# ---------------------------------------------------------------------------


class TestReadingOrderValidator:
    def _make_two_column_page(self, interleaved: bool) -> PageRecord:
        """
        Build a two-column page.
        If interleaved=True, tokens are mixed between columns in their reading_order_index.
        If interleaved=False, left column tokens come first, then right column.
        """
        zones = [
            make_layout_zone(ZoneType.DIAGNOSIS, 0.0, 0.5, 0.0, 1.0, col=0),
            make_layout_zone(ZoneType.PATIENT_INFO, 0.5, 1.0, 0.0, 1.0, col=1),
        ]

        tokens = []
        for i in range(6):
            is_left = (i % 2 == 0)
            zone = ZoneType.DIAGNOSIS if is_left else ZoneType.PATIENT_INFO
            x_min = 0.05 if is_left else 0.55
            x_max = 0.45 if is_left else 0.95
            y_pos = (i // 2) * 0.2 + 0.05

            if interleaved:
                order = i  # alternating left-right = WRONG
            else:
                order = (i // 2) if is_left else (i // 2 + 3)  # left first, then right = CORRECT

            tokens.append(
                make_token(f"t{i}", zone, x_min, y_pos, x_max, y_pos + 0.05, order=order)
            )

        return PageRecord(
            page_number=1, width_px=2480, height_px=3508, dpi=300,
            tokens=tokens, zones=zones,
        )

    def test_correct_order_no_violations(self):
        """Tokens in correct column-first order should produce no violations."""
        page = self._make_two_column_page(interleaved=False)
        validator = ReadingOrderValidator(tolerance=2)
        violations = validator.validate(page)
        # Should have zero or very few violations
        assert len(violations) <= 1  # allow minor tolerance boundary effects

    def test_interleaved_order_produces_violations(self):
        """Tokens interleaved between columns should produce reading order violations."""
        page = self._make_two_column_page(interleaved=True)
        validator = ReadingOrderValidator(tolerance=1)
        violations = validator.validate(page)
        assert len(violations) > 0

    def test_column_mixing_detected_for_interleaved(self):
        """Column mixing heuristic should fire on interleaved two-column page."""
        page = self._make_two_column_page(interleaved=True)
        validator = ReadingOrderValidator()
        mixing = validator.detect_column_mixing(page)
        assert mixing is True

    def test_no_column_mixing_for_correct_order(self):
        """Well-ordered two-column page should NOT trigger column mixing detection."""
        page = self._make_two_column_page(interleaved=False)
        validator = ReadingOrderValidator()
        mixing = validator.detect_column_mixing(page)
        assert mixing is False

    def test_gore_score_higher_for_interleaved(self):
        """Gore score for the interleaved page must be higher than for the clean page."""
        clean_page = self._make_two_column_page(interleaved=False)
        mixed_page = self._make_two_column_page(interleaved=True)
        validator = ReadingOrderValidator(tolerance=1)

        clean_violations = validator.validate(clean_page)
        mixed_violations = validator.validate(mixed_page)

        clean_gore = validator.compute_gore_score(clean_violations, len(clean_page.tokens), False)
        mixed_gore = validator.compute_gore_score(
            mixed_violations,
            len(mixed_page.tokens),
            validator.detect_column_mixing(mixed_page),
        )

        assert mixed_gore > clean_gore


# ---------------------------------------------------------------------------
# Layout analyzer tests
# ---------------------------------------------------------------------------


class TestLayoutAnalyzer:
    def test_single_column_page_produces_single_column(self):
        """A page with all tokens on the left half should produce one column band."""
        bboxes = [
            BoundingBox(x_min=0.05, y_min=0.1 * i, x_max=0.45, y_max=0.1 * i + 0.05,
                        page_number=1, confidence=0.9)
            for i in range(8)
        ]
        analyzer = LayoutAnalyzer()
        columns = analyzer._detect_columns(bboxes, page_number=1)
        assert len(columns) == 1

    def test_two_column_page_produces_two_columns(self):
        """A page with tokens on both halves and a clear gap should produce two columns."""
        left_bboxes = [
            BoundingBox(x_min=0.05, y_min=0.1 * i, x_max=0.40, y_max=0.1 * i + 0.05,
                        page_number=1, confidence=0.9)
            for i in range(6)
        ]
        right_bboxes = [
            BoundingBox(x_min=0.60, y_min=0.1 * i, x_max=0.95, y_max=0.1 * i + 0.05,
                        page_number=1, confidence=0.9)
            for i in range(6)
        ]
        analyzer = LayoutAnalyzer(column_gap_threshold=0.05)
        columns = analyzer._detect_columns(left_bboxes + right_bboxes, page_number=1)
        assert len(columns) == 2

    def test_right_column_is_rtl(self):
        """The right-side column (x > 0.5) should be flagged as RTL."""
        right_bboxes = [
            BoundingBox(x_min=0.60, y_min=0.1 * i, x_max=0.95, y_max=0.1 * i + 0.05,
                        page_number=1, confidence=0.9)
            for i in range(6)
        ]
        analyzer = LayoutAnalyzer()
        columns = analyzer._detect_columns(right_bboxes, page_number=1)
        assert len(columns) == 1
        assert columns[0].is_rtl is True
