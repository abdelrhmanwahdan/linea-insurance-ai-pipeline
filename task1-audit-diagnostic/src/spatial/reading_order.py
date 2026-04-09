"""
Reading Order Validator
=======================
Determines and validates the correct linearization order for tokens on a page.

The core problem: OCR engines serialize tokens in scan order (top-to-bottom,
left-to-right) which is wrong for multi-column documents.  For a two-column
Arabic insurance form, the correct order is:

  Right column (RTL, top→bottom) THEN Left column (LTR, top→bottom)

When OCR reads across both columns simultaneously, tokens from the "diagnosis"
column appear interleaved with tokens from the "patient name" column.  This
is what we call "serialization gore."

This module:
1. Reconstructs the *expected* reading order from spatial layout.
2. Compares it against the OCR-assigned order.
3. Returns a list of ReadingOrderViolation records for any mismatches.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from src.schema.metadata_schema import (
    LayoutZone,
    PageRecord,
    ReadingOrderViolation,
    SemanticToken,
    ZoneType,
)


class ReadingOrderValidator:
    """
    Validates that the reading order assigned by the OCR engine matches
    the expected order derived from the detected layout.

    Parameters
    ----------
    tolerance : How far (in reading order positions) a token can deviate
                from its expected position before it's flagged as a violation.
                A value of 3 means a token can be off by up to 3 positions.
    """

    def __init__(self, tolerance: int = 3) -> None:
        self.tolerance = tolerance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_expected_order(
        self,
        tokens: List[SemanticToken],
        zones: List[LayoutZone],
    ) -> List[str]:
        """
        Compute the correct reading order for a list of tokens given their zones.

        Returns a list of token_ids in the expected reading order.

        Algorithm
        ---------
        1. Group tokens by (column_index, zone_id).
        2. Within each group, sort by Y (top-to-bottom).
        3. For RTL zones, further sort by descending X within the same Y band.
        4. Order groups by column_index ascending, then zone Y position ascending.
        """
        zone_map: Dict[ZoneType, LayoutZone] = {z.zone_id: z for z in zones}

        def token_sort_key(token: SemanticToken) -> Tuple[int, float, float, float]:
            zone = zone_map.get(token.zone_id)
            col = zone.column_index if zone else 99
            zone_y_min = zone.bbox.y_min if zone else 0.5
            y = token.bbox.center_y
            # Invert X for RTL zones so right-to-left order sorts naturally
            x = (1.0 - token.bbox.center_x) if (zone and zone.is_rtl) else token.bbox.center_x
            return (col, zone_y_min, y, x)

        sorted_tokens = sorted(tokens, key=token_sort_key)
        return [t.token_id for t in sorted_tokens]

    def validate(
        self,
        page: PageRecord,
    ) -> List[ReadingOrderViolation]:
        """
        Compare the OCR-assigned reading order against the expected order.

        Returns a list of ReadingOrderViolation records — one per token that
        deviates from expected by more than self.tolerance positions.

        Parameters
        ----------
        page : PageRecord with tokens and zones populated

        Returns
        -------
        List of ReadingOrderViolation (empty if the order is correct)
        """
        if not page.tokens or not page.zones:
            return []

        expected_order = self.compute_expected_order(page.tokens, page.zones)

        # Map: token_id → expected index
        expected_pos: Dict[str, int] = {tid: idx for idx, tid in enumerate(expected_order)}

        violations = []
        for token in page.tokens:
            expected_idx = expected_pos.get(token.token_id)
            if expected_idx is None:
                continue

            deviation = abs(token.reading_order_index - expected_idx)
            if deviation > self.tolerance:
                # Compute the "expected range" as the window of acceptable positions
                lo = max(0, expected_idx - self.tolerance)
                hi = min(len(expected_order) - 1, expected_idx + self.tolerance)
                violations.append(
                    ReadingOrderViolation(
                        token_id=token.token_id,
                        expected_index_range=(lo, hi),
                        actual_index=token.reading_order_index,
                        affected_zone=token.zone_id,
                    )
                )
        return violations

    def detect_column_mixing(
        self,
        page: PageRecord,
    ) -> bool:
        """
        Detect "serialization gore" — tokens from different columns interleaved
        in reading order.

        A fast heuristic: sort tokens by their reading_order_index, then look
        for a run of tokens where the column_index alternates between values.
        If column_index alternates more than twice in a window of 10 tokens,
        the OCR engine was reading across columns.

        Parameters
        ----------
        page : PageRecord with zone-assigned tokens

        Returns
        -------
        True if column mixing is detected.
        """
        if not page.zones:
            return False

        zone_map: Dict[ZoneType, LayoutZone] = {z.zone_id: z for z in page.zones}
        ordered_tokens = sorted(page.tokens, key=lambda t: t.reading_order_index)

        column_sequence = []
        for token in ordered_tokens:
            zone = zone_map.get(token.zone_id)
            if zone:
                column_sequence.append(zone.column_index)

        if len(column_sequence) < 4:
            return False

        # Count alternations in a sliding window (adaptive to sequence length)
        window_size = min(10, len(column_sequence))
        max_alternations = 0
        for start in range(max(1, len(column_sequence) - window_size + 1)):
            window = column_sequence[start : start + window_size]
            alternations = sum(
                1 for i in range(1, len(window)) if window[i] != window[i - 1]
            )
            max_alternations = max(max_alternations, alternations)

        # More than half the window transitions = column mixing
        return max_alternations > window_size // 2

    def compute_gore_score(
        self,
        violations: List[ReadingOrderViolation],
        total_tokens: int,
        column_mixing: bool,
        spatial_conflicts: int = 0,
    ) -> float:
        """
        Compute a composite "serialization gore" severity score (0–1).

        Parameters
        ----------
        violations        : ReadingOrderViolation list from validate()
        total_tokens      : Total number of tokens in the document
        column_mixing     : Boolean flag from detect_column_mixing()
        spatial_conflicts : Number of cross-zone bounding box overlaps

        Returns
        -------
        float in [0, 1] where 1.0 = completely garbled document
        """
        if total_tokens == 0:
            return 0.0

        violation_ratio = len(violations) / total_tokens
        conflict_ratio = min(0.3, spatial_conflicts / max(1, total_tokens))

        # Violations and conflicts both contribute; column mixing adds a flat penalty
        score = min(
            1.0,
            violation_ratio * 2.0
            + conflict_ratio
            + (0.3 if column_mixing else 0.0),
        )
        return round(score, 4)
