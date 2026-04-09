"""
Layout Analyzer
===============
Detects the logical structure of a scanned insurance document before OCR runs.

The layout analyzer answers: "How many columns does this page have, where are
the semantic zones (patient info, diagnosis, policy reference, etc.), and are
there any obstacles like stamps or handwritten annotations that the OCR engine
must navigate?"

For this scaffold we implement rule-based detection on synthetic bounding box
inputs (simulating what a real layout model like DocLayNet or DiT would output).
In production, replace `detect_zones()` with a call to the chosen layout model.

Key problems solved
-------------------
1. **Column detection** — Arabic insurance forms often have a 2-column layout
   where patient demographics are on the right (RTL) and the diagnosis/cost
   columns are on the left.  Confusing the two produces "serialization gore".

2. **Stamp regions** — Rubber stamps are detected as high-density ink regions
   that don't align with any text baseline.  Tokens inside stamp regions get
   flagged and receive lower confidence.

3. **Handwriting regions** — Detected via stroke width transform heuristics
   (or a classifier in production).  Handwritten zones are routed to a
   VLM rather than a standard OCR engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.schema.metadata_schema import BoundingBox, LayoutZone, PageRecord, ZoneType


@dataclass
class ColumnBand:
    """
    A vertical column band detected on the page.

    Attributes
    ----------
    column_index : 0-indexed, left-to-right in display coordinates
                   (for RTL reading, column 0 is still the leftmost pixel column)
    x_min, x_max : Normalized horizontal extent of this column band
    is_rtl       : Whether text within this column flows right-to-left
    """

    column_index: int
    x_min: float
    x_max: float
    is_rtl: bool = False
    zones: List[LayoutZone] = field(default_factory=list)


class LayoutAnalyzer:
    """
    Analyzes document layout and returns detected zones per page.

    In this scaffold, layout detection is driven by a simplified rule-based
    heuristic.  The interface is designed so that swapping in a neural layout
    model (DocLayNet, LayoutLMv3, etc.) requires only changing `_detect_columns`
    and `_assign_zone_types`.

    Parameters
    ----------
    column_gap_threshold : Minimum normalized horizontal gap between two clusters
                           of text to consider them separate columns.
    stamp_density_threshold : Minimum token density in a region to flag it as a stamp.
    """

    # Canonical zone Y-positions in a typical Arabic insurance form (normalized)
    # These are tuned for the most common form layout used by major GCC insurers.
    CANONICAL_ZONES: Dict[ZoneType, Tuple[float, float]] = {
        ZoneType.PATIENT_INFO:  (0.0,  0.25),
        ZoneType.POLICY_REF:    (0.25, 0.40),
        ZoneType.DIAGNOSIS:     (0.40, 0.65),
        ZoneType.TREATMENT:     (0.65, 0.80),
        ZoneType.COST:          (0.80, 0.92),
        ZoneType.SIGNATURE:     (0.92, 1.00),
    }

    def __init__(
        self,
        column_gap_threshold: float = 0.05,
        stamp_density_threshold: float = 0.8,
    ) -> None:
        self.column_gap_threshold = column_gap_threshold
        self.stamp_density_threshold = stamp_density_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_page(
        self,
        page: PageRecord,
        raw_token_bboxes: Optional[List[BoundingBox]] = None,
    ) -> List[LayoutZone]:
        """
        Detect and return all layout zones for a single page.

        Parameters
        ----------
        page              : PageRecord (used for dimensions and existing token data)
        raw_token_bboxes  : Optional list of raw token bounding boxes from a
                            preliminary OCR pass used to detect columns.
                            If None, uses tokens already on the page.

        Returns
        -------
        List of LayoutZone objects covering all detected regions.
        """
        bboxes = raw_token_bboxes or [t.bbox for t in page.tokens]

        columns = self._detect_columns(bboxes, page.page_number)
        zones = self._build_zones_from_columns(columns, page.page_number)

        return zones

    def detect_stamps(self, page: PageRecord) -> List[BoundingBox]:
        """
        Return bounding boxes of detected rubber stamp regions.

        Heuristic: a region is a stamp if it contains tokens from 3+ different
        zones (stamps overlap everything) and the token density exceeds the threshold.
        In production, use an ink-density classifier or a pretrained stamp detector.

        Parameters
        ----------
        page : PageRecord with zone-assigned tokens

        Returns
        -------
        List of BoundingBox for each detected stamp region.
        """
        # Group tokens by approximate spatial cluster (0.1 x 0.1 grid cells)
        grid: Dict[Tuple[int, int], List[ZoneType]] = {}
        for token in page.tokens:
            cell = (
                int(token.bbox.center_x * 10),
                int(token.bbox.center_y * 10),
            )
            if cell not in grid:
                grid[cell] = []
            grid[cell].append(token.zone_id)

        stamp_bboxes = []
        for (gx, gy), zone_ids in grid.items():
            unique_zones = set(zone_ids)
            if len(unique_zones) >= 3:
                # This cell has tokens from 3+ zones — likely a stamp overlap
                stamp_bboxes.append(
                    BoundingBox(
                        x_min=gx / 10,
                        y_min=gy / 10,
                        x_max=(gx + 1) / 10,
                        y_max=(gy + 1) / 10,
                        page_number=page.page_number,
                        confidence=0.7,
                    )
                )
        return stamp_bboxes

    def detect_handwriting_regions(self, page: PageRecord) -> List[BoundingBox]:
        """
        Identify regions likely containing handwritten text.

        Heuristic (production would use a stroke-width transform or classifier):
        tokens with very low OCR confidence (< 0.4) clustered together indicate
        handwriting, since handwriting confuses character-level OCR models.

        Parameters
        ----------
        page : PageRecord with confidence-scored tokens

        Returns
        -------
        List of bounding boxes covering suspected handwritten regions.
        """
        low_conf_tokens = [t for t in page.tokens if t.confidence < 0.4]
        if not low_conf_tokens:
            return []

        # Cluster adjacent low-confidence tokens
        clusters: List[List[BoundingBox]] = []
        current_cluster: List[BoundingBox] = []

        for token in sorted(low_conf_tokens, key=lambda t: (t.bbox.center_y, t.bbox.center_x)):
            if not current_cluster:
                current_cluster.append(token.bbox)
            else:
                prev = current_cluster[-1]
                # Tokens within 0.05 normalized units are considered adjacent
                if abs(token.bbox.center_y - prev.center_y) < 0.05:
                    current_cluster.append(token.bbox)
                else:
                    clusters.append(current_cluster)
                    current_cluster = [token.bbox]

        if current_cluster:
            clusters.append(current_cluster)

        result = []
        for cluster in clusters:
            result.append(
                BoundingBox(
                    x_min=min(b.x_min for b in cluster),
                    y_min=min(b.y_min for b in cluster),
                    x_max=max(b.x_max for b in cluster),
                    y_max=max(b.y_max for b in cluster),
                    page_number=page.page_number,
                    confidence=0.6,
                )
            )
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect_columns(
        self, bboxes: List[BoundingBox], page_number: int
    ) -> List[ColumnBand]:
        """
        Detect column bands by finding horizontal gaps in token distribution.

        Algorithm:
        1. Project all token centers onto the X axis.
        2. Find gaps (ranges of X with no tokens) wider than column_gap_threshold.
        3. Each segment between gaps is a column band.
        4. Assign is_rtl=True to columns whose mean X > 0.5 (right-side columns
           in a two-column Arabic form tend to be the Arabic/RTL column).
        """
        page_bboxes = [b for b in bboxes if b.page_number == page_number]
        if not page_bboxes:
            return [ColumnBand(column_index=0, x_min=0.0, x_max=1.0)]

        # Build X-axis histogram with 20 bins
        bins = 20
        histogram = [0] * bins
        for bbox in page_bboxes:
            bin_idx = min(int(bbox.center_x * bins), bins - 1)
            histogram[bin_idx] += 1

        # Find gap boundaries
        column_edges: List[float] = [0.0]
        in_gap = False
        for i, count in enumerate(histogram):
            x = i / bins
            if count == 0 and not in_gap:
                if i > 0 and histogram[i - 1] > 0:
                    # Check if gap is wide enough
                    in_gap = True
            elif count > 0 and in_gap:
                gap_width = x - column_edges[-1]
                if gap_width >= self.column_gap_threshold:
                    column_edges.append(x)
                in_gap = False
        column_edges.append(1.0)

        # Compute mean X of tokens in each column band for accurate RTL detection
        # (using band midpoint is wrong when all tokens cluster on one side)
        band_token_xs: list[list[float]] = [[] for _ in range(len(column_edges) - 1)]
        for bbox in page_bboxes:
            cx = bbox.center_x
            for idx in range(len(column_edges) - 1):
                if column_edges[idx] <= cx <= column_edges[idx + 1]:
                    band_token_xs[idx].append(cx)
                    break

        # Build ColumnBand objects
        columns = []
        for idx in range(len(column_edges) - 1):
            x_min = column_edges[idx]
            x_max = column_edges[idx + 1]
            token_xs = band_token_xs[idx]
            # Use mean X of actual tokens; fall back to band midpoint if no tokens
            mean_x = sum(token_xs) / len(token_xs) if token_xs else (x_min + x_max) / 2
            # Right side of page (mean_x > 0.5) → likely Arabic/RTL column
            is_rtl = mean_x > 0.5
            columns.append(
                ColumnBand(
                    column_index=idx,
                    x_min=x_min,
                    x_max=x_max,
                    is_rtl=is_rtl,
                )
            )

        return columns if columns else [ColumnBand(column_index=0, x_min=0.0, x_max=1.0)]

    def _build_zones_from_columns(
        self, columns: List[ColumnBand], page_number: int
    ) -> List[LayoutZone]:
        """
        Create LayoutZone objects by intersecting column bands with canonical
        Y-position ranges for each zone type.

        For each column × canonical zone combination, we create one LayoutZone.
        A single-column document produces one zone per canonical zone type;
        a two-column document produces two per type (but only the relevant one
        will contain tokens after the coordinate mapper runs).
        """
        zones = []
        for col in columns:
            for zone_type, (y_min, y_max) in self.CANONICAL_ZONES.items():
                zones.append(
                    LayoutZone(
                        zone_id=zone_type,
                        bbox=BoundingBox(
                            x_min=col.x_min,
                            y_min=y_min,
                            x_max=col.x_max,
                            y_max=y_max,
                            page_number=page_number,
                            confidence=0.9,
                        ),
                        column_index=col.column_index,
                        is_rtl=col.is_rtl,
                    )
                )
        return zones
