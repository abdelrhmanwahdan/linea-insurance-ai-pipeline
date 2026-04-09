"""
Coordinate Mapper
=================
Maps every extracted token to its page coordinates and assigns it to the
correct semantic zone based on spatial containment rules.

The mapper is the bridge between raw OCR output (which only knows pixel
coordinates) and the structured zone model used by the failure classifier.

Algorithm
---------
1. For each token bounding box, compute which zone's bounding box contains
   its center point (best-fit assignment).
2. If a token's center falls in multiple zones (due to stamp overlap), assign
   to the zone with the highest containment area.
3. If no zone contains the token, assign it to ZoneType.UNKNOWN.
4. Produce a global reading_order_index using the zone's column_index and
   the token's vertical position within its zone.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.schema.metadata_schema import (
    BoundingBox,
    LayoutZone,
    PageRecord,
    SemanticToken,
    ZoneType,
)


class CoordinateMapper:
    """
    Assigns tokens to zones and computes reading order indices.

    Usage
    -----
        mapper = CoordinateMapper()
        page = mapper.assign_zones(page, zones)
    """

    def __init__(self, iou_overlap_threshold: float = 0.01) -> None:
        """
        Parameters
        ----------
        iou_overlap_threshold : Minimum overlap (IOU) required for a token to
                                be considered "inside" a zone.  Lowered from
                                standard 0.5 because tokens are much smaller
                                than zones.
        """
        self.iou_overlap_threshold = iou_overlap_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assign_zones(
        self, page: PageRecord, zones: List[LayoutZone]
    ) -> PageRecord:
        """
        Return a new PageRecord with all tokens assigned to zones and
        reading_order_index values set.

        Parameters
        ----------
        page  : PageRecord with tokens but potentially unassigned zones
        zones : LayoutZones detected by the layout analyzer

        Returns
        -------
        PageRecord with tokens updated in-place (zone_id and reading_order_index)
        """
        token_zone_map: Dict[str, ZoneType] = {}
        for token in page.tokens:
            zone_id = self._find_best_zone(token.bbox, zones)
            token_zone_map[token.token_id] = zone_id

        # Rebuild tokens with corrected zone assignments
        updated_tokens = []
        for token in page.tokens:
            updated = token.model_copy(
                update={"zone_id": token_zone_map[token.token_id]}
            )
            updated_tokens.append(updated)

        # Assign reading order
        ordered_tokens = self._assign_reading_order(updated_tokens, zones)

        # Rebuild zones with token membership
        updated_zones = self._rebuild_zones(zones, ordered_tokens)

        return page.model_copy(update={"tokens": ordered_tokens, "zones": updated_zones})

    def find_cross_zone_tokens(
        self, page: PageRecord
    ) -> List[Tuple[SemanticToken, SemanticToken]]:
        """
        Find token pairs that spatially overlap but belong to different zones.

        This is the primary signal for "serialization gore" — two tokens from
        different semantic regions occupying the same spatial area, indicating
        the OCR engine bled across column boundaries.

        Returns
        -------
        List of (token_a, token_b) pairs that overlap AND have different zone_ids.
        """
        conflicts = []
        tokens = page.tokens
        for i, tok_a in enumerate(tokens):
            for tok_b in tokens[i + 1 :]:
                if tok_a.zone_id == tok_b.zone_id:
                    continue
                if tok_a.bbox.page_number != tok_b.bbox.page_number:
                    continue
                if tok_a.bbox.overlaps(tok_b.bbox, threshold=self.iou_overlap_threshold):
                    conflicts.append((tok_a, tok_b))
        return conflicts

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_best_zone(
        self, token_bbox: BoundingBox, zones: List[LayoutZone]
    ) -> ZoneType:
        """
        Assign token to the zone whose bounding box best contains it.

        Strategy: pick the zone with the highest intersection area between
        the token bbox and the zone bbox.  This handles edge cases where a
        token sits on a zone boundary.
        """
        best_zone: Optional[ZoneType] = None
        best_intersection = 0.0

        cx = token_bbox.center_x
        cy = token_bbox.center_y

        for zone in zones:
            zb = zone.bbox
            if zb.page_number != token_bbox.page_number:
                continue

            # Fast center-point check first
            if zb.x_min <= cx <= zb.x_max and zb.y_min <= cy <= zb.y_max:
                # Compute intersection area for tie-breaking
                inter_x = min(token_bbox.x_max, zb.x_max) - max(token_bbox.x_min, zb.x_min)
                inter_y = min(token_bbox.y_max, zb.y_max) - max(token_bbox.y_min, zb.y_min)
                if inter_x > 0 and inter_y > 0:
                    intersection = inter_x * inter_y
                    if intersection > best_intersection:
                        best_intersection = intersection
                        best_zone = zone.zone_id

        return best_zone if best_zone is not None else ZoneType.UNKNOWN

    def _assign_reading_order(
        self,
        tokens: List[SemanticToken],
        zones: List[LayoutZone],
    ) -> List[SemanticToken]:
        """
        Assign reading_order_index to each token using column-aware ordering.

        For a two-column Arabic document:
        - Right column (column_index=0, is_rtl=True) is read first
        - Within each column, tokens are ordered top-to-bottom
        - Within the same horizontal band, tokens are ordered right-to-left

        For English single-column: standard top-to-bottom, left-to-right.
        """
        zone_map: Dict[ZoneType, LayoutZone] = {z.zone_id: z for z in zones}

        def sort_key(token: SemanticToken) -> Tuple[int, float, float]:
            zone = zone_map.get(token.zone_id)
            col_idx = zone.column_index if zone else 99
            y = token.bbox.center_y
            # For RTL zones, invert x so right-to-left ordering works naturally
            x = (1.0 - token.bbox.center_x) if (zone and zone.is_rtl) else token.bbox.center_x
            return (col_idx, y, x)

        sorted_tokens = sorted(tokens, key=sort_key)
        result = []
        for idx, token in enumerate(sorted_tokens):
            result.append(token.model_copy(update={"reading_order_index": idx}))
        return result

    def _rebuild_zones(
        self,
        zones: List[LayoutZone],
        tokens: List[SemanticToken],
    ) -> List[LayoutZone]:
        """Populate each zone's token list from the assigned tokens."""
        zone_tokens: Dict[ZoneType, List[str]] = {z.zone_id: [] for z in zones}
        for token in tokens:
            if token.zone_id in zone_tokens:
                zone_tokens[token.zone_id].append(token.token_id)

        updated = []
        for zone in zones:
            updated.append(
                zone.model_copy(update={"tokens": zone_tokens.get(zone.zone_id, [])})
            )
        return updated


def pixel_to_normalized(
    x_px: float,
    y_px: float,
    page_width_px: int,
    page_height_px: int,
) -> Tuple[float, float]:
    """
    Convert absolute pixel coordinates to normalized [0, 1] coordinates.

    Parameters
    ----------
    x_px, y_px          : Pixel coordinates from OCR engine output
    page_width_px       : Total page width in pixels
    page_height_px      : Total page height in pixels

    Returns
    -------
    (x_norm, y_norm) clamped to [0, 1]
    """
    x_norm = max(0.0, min(1.0, x_px / page_width_px))
    y_norm = max(0.0, min(1.0, y_px / page_height_px))
    return x_norm, y_norm


def bbox_from_pixels(
    x_min_px: float,
    y_min_px: float,
    x_max_px: float,
    y_max_px: float,
    page_width_px: int,
    page_height_px: int,
    page_number: int,
    confidence: float,
) -> BoundingBox:
    """
    Factory function: create a normalized BoundingBox from pixel coordinates.

    This is the primary entry point for OCR engine adapters — they output pixels,
    we normalize immediately so the rest of the pipeline is DPI-agnostic.
    """
    x_min, y_min = pixel_to_normalized(x_min_px, y_min_px, page_width_px, page_height_px)
    x_max, y_max = pixel_to_normalized(x_max_px, y_max_px, page_width_px, page_height_px)
    return BoundingBox(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        page_number=page_number,
        confidence=confidence,
    )
