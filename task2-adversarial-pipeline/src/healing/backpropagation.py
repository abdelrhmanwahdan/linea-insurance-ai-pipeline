"""
Back-Propagation Mechanism: Targeted VLM Re-Scan
=================================================
When the Knowledge Graph detects a logical conflict, this module triggers
a VLM re-scan of ONLY the specific pixel regions involved — NOT the whole
document, and DEFINITELY NOT the whole batch.

Key design principle:
  99,999 documents in a 100k-doc batch are UNAFFECTED when one document
  has a conflict.  The batch continues processing normally.  Only the
  suspect coordinates of the one conflicted document are re-queued for VLM.

This is fundamentally different from naive error handling which often
restarts entire batches or pipelines.

Flow:
  GraphConflict
      │
      ▼
  Extract affected_coordinates (bounding boxes)
      │
      ▼
  Crop those regions from the original document image (in production)
      │
      ▼
  Send to VLM with a CONTEXT-AWARE prompt explaining what the graph expects
      │
      ├── VLM agrees with OCR → data is genuinely anomalous → CONFIRM_ANOMALY
      └── VLM disagrees → OCR misread → UPDATE_RECORD + re-validate
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from src.agents.schemas import BoundingBox, GraphConflict, RescanResult


class TargetedRescan:
    """
    Executes a targeted VLM re-scan for a specific GraphConflict.

    Parameters
    ----------
    vlm_client  : VLM client (e.g., Anthropic Claude Vision, GPT-4V).
                  Pass None for mock mode.
    image_store : Callable(document_id) → PIL.Image or bytes.
                  Used to retrieve the original scan image.
    record_store: Callable to update a DocumentRecord after correction.
    """

    def __init__(
        self,
        vlm_client=None,
        image_store: Optional[Callable[[str], Any]] = None,
        record_store=None,
    ) -> None:
        self._vlm = vlm_client
        self._image_store = image_store
        self._record_store = record_store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def trigger_rescan(
        self,
        conflict: GraphConflict,
        document_data: Dict[str, Any],
    ) -> RescanResult:
        """
        Re-scan only the coordinates involved in a graph conflict.

        Parameters
        ----------
        conflict       : GraphConflict with affected_coordinates
        document_data  : Original document extraction data

        Returns
        -------
        RescanResult indicating whether OCR was wrong or data is anomalous.

        IMPORTANT: This method processes a SUBSET of the document.
        The rest of the batch continues unaffected.
        """
        if self._vlm:
            return self._rescan_with_vlm(conflict, document_data)
        return self._rescan_mock(conflict, document_data)

    # ------------------------------------------------------------------
    # Mock rescan (deterministic, for testing)
    # ------------------------------------------------------------------

    def _rescan_mock(
        self,
        conflict: GraphConflict,
        doc: Dict[str, Any],
    ) -> RescanResult:
        """
        Deterministic mock of VLM re-scan.

        In tests, we inject known OCR errors so this method can
        deterministically "correct" them.
        """
        original_texts = list(conflict.original_ocr_texts)
        corrected_texts = list(original_texts)
        ocr_was_wrong = False

        # Apply mock corrections based on known test scenarios
        mock_corrections = doc.get("_mock_vlm_corrections", {})
        for i, text in enumerate(original_texts):
            if text in mock_corrections:
                corrected_texts[i] = mock_corrections[text]
                ocr_was_wrong = True

        if ocr_was_wrong and self._record_store:
            self._record_store(
                doc.get("document_id", ""),
                dict(zip(original_texts, corrected_texts)),
            )

        outcome = "ocr_corrected" if ocr_was_wrong else "confirmed_anomaly"
        return RescanResult(
            conflict_id=conflict.conflict_id,
            document_id=conflict.document_id,
            ocr_was_wrong=ocr_was_wrong,
            original_texts=original_texts,
            corrected_texts=corrected_texts,
            vlm_confidence=0.92 if ocr_was_wrong else 0.88,
            corrected_coordinates=conflict.affected_coordinates,
            record_updated=ocr_was_wrong and bool(self._record_store),
            outcome=outcome,
        )

    # ------------------------------------------------------------------
    # Production VLM rescan
    # ------------------------------------------------------------------

    def _rescan_with_vlm(
        self,
        conflict: GraphConflict,
        doc: Dict[str, Any],
    ) -> RescanResult:
        """
        Production path: crops the exact coordinates and sends to VLM.

        Steps:
        1. Load the original document image from the image store
        2. Crop each affected bounding box (with 5% padding)
        3. Build a context-aware prompt explaining what the graph expects
        4. Call the VLM and parse the structured response
        5. Compare VLM reading to original OCR text
        6. If different: update the DocumentRecord and re-validate

        In production with Anthropic Claude Vision:

            image_bytes = self._image_store(conflict.document_id)
            cropped = [self._crop(image_bytes, bbox) for bbox in conflict.affected_coordinates]

            response = self._vlm.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=500,
                messages=[{
                    "role": "user",
                    "content": [
                        *[{"type": "image", "source": {"type": "base64",
                           "media_type": "image/png", "data": b64}} for b64 in cropped],
                        {"type": "text", "text": self._build_rescan_prompt(conflict)}
                    ]
                }]
            )
        """
        raise NotImplementedError("Pass vlm_client=None for mock mode.")

    def _build_rescan_prompt(self, conflict: GraphConflict) -> str:
        """
        Build a context-aware VLM prompt that tells the model what the
        Knowledge Graph expects, so it can focus its re-read.
        """
        return (
            f"The Knowledge Graph has detected the following constraint violation:\n"
            f"{conflict.violation_description}\n\n"
            f"The OCR system originally read the following text from the highlighted "
            f"regions:\n{chr(10).join(conflict.original_ocr_texts)}\n\n"
            f"Please carefully re-read the text in each highlighted region and "
            f"return the corrected values.  Pay special attention to:\n"
            f"- Digits that may be misread (1/l, 0/O, 5/S)\n"
            f"- Decimal points that may be missing or misplaced\n"
            f"- Dates in non-standard formats (DD/MM/YY vs MM/DD/YY)\n"
            f"- Arabic numerals that may be read in wrong column order\n\n"
            f"Return a JSON object with key 'corrections': "
            f"{{original_text: corrected_text, ...}}"
        )

    @staticmethod
    def _crop(image_bytes: bytes, bbox: BoundingBox, padding: float = 0.02) -> bytes:
        """
        Crop a region from a document image given normalized bounding box coordinates.
        In production, uses Pillow (PIL) for image manipulation.
        """
        # In production:
        # from PIL import Image
        # import io, base64
        # img = Image.open(io.BytesIO(image_bytes))
        # w, h = img.size
        # left = max(0, int((bbox.x_min - padding) * w))
        # top = max(0, int((bbox.y_min - padding) * h))
        # right = min(w, int((bbox.x_max + padding) * w))
        # bottom = min(h, int((bbox.y_max + padding) * h))
        # cropped = img.crop((left, top, right, bottom))
        # buf = io.BytesIO(); cropped.save(buf, format="PNG")
        # return base64.b64encode(buf.getvalue()).decode()
        raise NotImplementedError("Image store not available in scaffold mode.")


class BackpropagationCoordinator:
    """
    Coordinates multiple targeted rescans from a batch of graph conflicts.

    Each conflict is processed INDEPENDENTLY — a failure in one rescan
    does not block others.  The batch is never restarted.

    Parameters
    ----------
    rescan : TargetedRescan instance
    max_concurrent : Maximum concurrent VLM calls (rate limiting)
    """

    def __init__(
        self,
        rescan: TargetedRescan,
        max_concurrent: int = 5,
    ) -> None:
        self._rescan = rescan
        self.max_concurrent = max_concurrent
        self._results: List[RescanResult] = []

    def process_conflicts(
        self,
        conflicts: List[GraphConflict],
        document_data: Dict[str, Any],
    ) -> List[RescanResult]:
        """
        Process all conflicts for a single document, each targeted to specific
        coordinates.  The batch continues processing concurrently.

        CRITICAL: This processes one document's conflicts.  All other documents
        in the 100k batch continue unaffected.  Never restart the batch.

        Parameters
        ----------
        conflicts     : List of GraphConflict from GraphValidator
        document_data : Original document data

        Returns
        -------
        List of RescanResult, one per conflict.
        """
        results = []
        for conflict in conflicts:
            try:
                result = self._rescan.trigger_rescan(conflict, document_data)
                results.append(result)
            except Exception as e:
                # A failed rescan for conflict X does NOT affect other conflicts
                # or other documents.  Log and continue.
                results.append(
                    RescanResult(
                        conflict_id=conflict.conflict_id,
                        document_id=conflict.document_id,
                        ocr_was_wrong=False,
                        original_texts=conflict.original_ocr_texts,
                        corrected_texts=conflict.original_ocr_texts,
                        vlm_confidence=0.0,
                        corrected_coordinates=conflict.affected_coordinates,
                        outcome="no_change",
                    )
                )
        self._results.extend(results)
        return results

    def summary(self) -> Dict[str, Any]:
        """Return a summary of all rescans performed."""
        corrections = [r for r in self._results if r.ocr_was_wrong]
        anomalies = [r for r in self._results if not r.ocr_was_wrong]
        return {
            "total_rescans": len(self._results),
            "ocr_corrections": len(corrections),
            "confirmed_anomalies": len(anomalies),
            "documents_affected": len({r.document_id for r in self._results}),
            "batch_was_restarted": False,  # Always False — this is the key invariant
        }
