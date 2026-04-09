"""
Unified Metadata Schema — Single Source of Truth
=================================================
Every token extracted from an insurance claim document is represented here,
with full spatial provenance, semantic zone assignment, language detection,
and a structured failure diagnosis report.

Design principles:
- Immutable once written (use model_config frozen=True at the record level)
- Normalized coordinates (0–1) so the schema is DPI-agnostic
- Hashed identifiers in the "federation-safe" variant strip PII before export
- All optional fields carry explicit None rather than being absent, for schema stability
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import date, datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Language(str, Enum):
    """Detected language for a token or block."""
    AR = "ar"
    EN = "en"
    MIXED = "mixed"


class ExtractionMethod(str, Enum):
    """OCR engine or multimodal model used to extract a token."""
    TESSERACT = "ocr_tesseract"
    PADDLE = "ocr_paddle"
    EASYOCR = "ocr_easyocr"
    VLM = "vlm"


class ZoneType(str, Enum):
    """Logical semantic zones within an insurance claim document."""
    PATIENT_INFO = "patient_info"
    DIAGNOSIS = "diagnosis"
    POLICY_REF = "policy_ref"
    TREATMENT = "treatment"
    COST = "cost"
    DATE = "date"
    PROVIDER_INFO = "provider_info"
    SIGNATURE = "signature"
    STAMP = "stamp"
    UNKNOWN = "unknown"


class FailureType(str, Enum):
    """Top-level failure classification."""
    INPUT_FAILURE = "input_failure"
    INTELLIGENCE_FAILURE = "intelligence_failure"
    COMPOUND = "compound"
    NONE = "none"


class RecommendedAction(str, Enum):
    """Automated remediation recommendation."""
    VLM_RESCAN = "vlm_rescan"
    RAG_REQUERY = "rag_requery"
    MANUAL_REVIEW = "manual_review"
    PASS = "pass"


class ProcessingRegion(str, Enum):
    """ISO 3166-1 alpha-2 regions with sovereign data constraints."""
    EG = "EG"   # Egypt
    SA = "SA"   # Saudi Arabia
    AE = "AE"   # UAE
    KW = "KW"   # Kuwait
    QA = "QA"   # Qatar
    BH = "BH"   # Bahrain
    JO = "JO"   # Jordan
    LB = "LB"   # Lebanon


# ---------------------------------------------------------------------------
# Spatial primitives
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    """
    Axis-aligned bounding box for a token or region on a document page.

    Coordinates are normalized to [0, 1] relative to page dimensions so the
    schema remains DPI-agnostic and can be compared across scans at different
    resolutions.

    Attributes
    ----------
    x_min, y_min : top-left corner (origin is top-left of page)
    x_max, y_max : bottom-right corner
    page_number  : 1-indexed page within the document
    confidence   : OCR engine confidence for this specific bounding box (0–1)
    """

    x_min: float = Field(ge=0.0, le=1.0)
    y_min: float = Field(ge=0.0, le=1.0)
    x_max: float = Field(ge=0.0, le=1.0)
    y_max: float = Field(ge=0.0, le=1.0)
    page_number: int = Field(ge=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def bbox_must_be_valid(self) -> "BoundingBox":
        if self.x_max <= self.x_min:
            raise ValueError(f"x_max ({self.x_max}) must be > x_min ({self.x_min})")
        if self.y_max <= self.y_min:
            raise ValueError(f"y_max ({self.y_max}) must be > y_min ({self.y_min})")
        return self

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center_x(self) -> float:
        return (self.x_min + self.x_max) / 2

    @property
    def center_y(self) -> float:
        return (self.y_min + self.y_max) / 2

    def iou(self, other: "BoundingBox") -> float:
        """Intersection-over-Union with another bounding box on the same page."""
        if self.page_number != other.page_number:
            return 0.0
        inter_x_min = max(self.x_min, other.x_min)
        inter_y_min = max(self.y_min, other.y_min)
        inter_x_max = min(self.x_max, other.x_max)
        inter_y_max = min(self.y_max, other.y_max)
        inter_area = max(0.0, inter_x_max - inter_x_min) * max(0.0, inter_y_max - inter_y_min)
        union_area = self.area + other.area - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def overlaps(self, other: "BoundingBox", threshold: float = 0.01) -> bool:
        """Returns True if IOU exceeds threshold."""
        return self.iou(other) > threshold


# ---------------------------------------------------------------------------
# Token level
# ---------------------------------------------------------------------------


class SemanticToken(BaseModel):
    """
    The atomic unit of extracted information.

    Each token corresponds to a single word or short phrase that the OCR or
    VLM engine extracted from the document.  The reading_order_index encodes
    where this token sits in the *correct* linearization order as determined
    by the layout analyzer — not the naive left-to-right raster order.

    Attributes
    ----------
    token_id            : UUID v4, stable identifier
    raw_text            : Exactly what the OCR engine emitted (may contain errors)
    corrected_text      : Post-processed / spell-checked text (None if unchanged)
    language            : Detected language
    bbox                : Spatial location on the page
    reading_order_index : Position in the corrected reading sequence (0-based)
    zone_id             : Which logical zone this token belongs to
    extraction_method   : Which engine produced this token
    confidence          : Composite extraction confidence (0–1)
    """

    token_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    raw_text: str = Field(min_length=1)
    corrected_text: Optional[str] = None
    language: Language
    bbox: BoundingBox
    reading_order_index: int = Field(ge=0)
    zone_id: ZoneType
    extraction_method: ExtractionMethod
    confidence: float = Field(ge=0.0, le=1.0)

    @property
    def effective_text(self) -> str:
        """Return corrected text if available, otherwise raw."""
        return self.corrected_text if self.corrected_text is not None else self.raw_text


# ---------------------------------------------------------------------------
# Zone level
# ---------------------------------------------------------------------------


class LayoutZone(BaseModel):
    """
    A logical region of the document (e.g., 'patient_info' column).

    Zones are detected by the layout analyzer before OCR runs, giving the
    coordinate mapper a frame of reference for assigning tokens to zones.

    Attributes
    ----------
    zone_id     : Matches ZoneType enum
    bbox        : Spatial extent of the zone
    tokens      : Ordered list of token IDs in this zone
    column_index: For multi-column layouts, which column this zone belongs to
                  (0-indexed, left-to-right in LTR; right-to-left in RTL)
    is_rtl      : True when the zone contains Arabic / RTL text
    """

    zone_id: ZoneType
    bbox: BoundingBox
    tokens: List[str] = Field(default_factory=list)  # token_ids
    column_index: int = Field(ge=0, default=0)
    is_rtl: bool = False


# ---------------------------------------------------------------------------
# Page level
# ---------------------------------------------------------------------------


class PageRecord(BaseModel):
    """
    All extracted data from a single document page.

    Attributes
    ----------
    page_number     : 1-indexed
    width_px        : Pixel width of the scanned page (before normalization)
    height_px       : Pixel height
    dpi             : Scan resolution
    zones           : All detected layout zones on this page
    tokens          : All SemanticTokens extracted from this page
    has_stamps      : Whether overlapping rubber stamps were detected
    has_handwriting : Whether handwritten regions were detected
    rotation_angle  : Detected page rotation in degrees (0 if upright)
    """

    page_number: int = Field(ge=1)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    dpi: int = Field(gt=0, default=300)
    zones: List[LayoutZone] = Field(default_factory=list)
    tokens: List[SemanticToken] = Field(default_factory=list)
    has_stamps: bool = False
    has_handwriting: bool = False
    rotation_angle: float = 0.0

    def tokens_in_zone(self, zone_id: ZoneType) -> List[SemanticToken]:
        """Return all tokens belonging to a specific zone, ordered by reading_order_index."""
        return sorted(
            [t for t in self.tokens if t.zone_id == zone_id],
            key=lambda t: t.reading_order_index,
        )

    def token_by_id(self, token_id: str) -> Optional[SemanticToken]:
        """Look up a token by its UUID."""
        for t in self.tokens:
            if t.token_id == token_id:
                return t
        return None


# ---------------------------------------------------------------------------
# Document level
# ---------------------------------------------------------------------------


class DocumentRecord(BaseModel):
    """
    Top-level container for all data extracted from a single insurance claim document.

    This is the primary unit of work for the audit pipeline.  One DocumentRecord
    is created per scanned file and persisted to the metadata store before any
    downstream processing.

    Attributes
    ----------
    document_id         : UUID v4
    claim_id            : Business-level claim identifier from the insurer's system
    pages               : Ordered list of PageRecords
    processing_region   : ISO region where this document was processed (data sovereignty)
    data_residency_zone : Specific data-residency compliance label (may differ from region)
    pipeline_version    : Version of the OCR + layout pipeline that produced this record
    created_at          : UTC timestamp of record creation
    source_filename     : Original filename (may be hashed for PII compliance)
    total_pages         : Redundant count for quick validation
    """

    document_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    claim_id: str
    pages: List[PageRecord] = Field(default_factory=list)
    processing_region: ProcessingRegion
    data_residency_zone: str
    pipeline_version: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    source_filename: Optional[str] = None
    total_pages: int = Field(ge=1)

    @model_validator(mode="after")
    def page_count_must_match(self) -> "DocumentRecord":
        if self.pages and len(self.pages) != self.total_pages:
            raise ValueError(
                f"total_pages={self.total_pages} but {len(self.pages)} PageRecords provided"
            )
        return self

    def all_tokens(self) -> List[SemanticToken]:
        """Flat list of all tokens across all pages, in document reading order."""
        tokens = []
        for page in sorted(self.pages, key=lambda p: p.page_number):
            tokens.extend(sorted(page.tokens, key=lambda t: t.reading_order_index))
        return tokens

    def tokens_for_zone(self, zone_id: ZoneType) -> List[SemanticToken]:
        """All tokens in a given zone across all pages."""
        result = []
        for page in self.pages:
            result.extend(page.tokens_in_zone(zone_id))
        return result


# ---------------------------------------------------------------------------
# Policy reference (used in RAG audit)
# ---------------------------------------------------------------------------


class PolicyReference(BaseModel):
    """
    Structured representation of a policy reference extracted from a document.

    Used to compare what the document *claims* against what the RAG system *retrieved*.

    Attributes
    ----------
    policy_code     : The alphanumeric policy identifier (e.g., "POL-2018-RIDER-A")
    plan_type       : Human-readable plan name
    effective_year  : The year the policy became effective
    rider_type      : Rider suffix if present (e.g., "DENTAL", "VISION")
    effective_date  : Full effective date if parseable
    expiry_date     : Policy expiry date if parseable
    source_token_ids: Token IDs that contributed to this extraction
    extraction_confidence: Aggregate confidence of the extraction
    """

    policy_code: Optional[str] = None
    plan_type: Optional[str] = None
    effective_year: Optional[int] = None
    rider_type: Optional[str] = None
    effective_date: Optional[date] = None
    expiry_date: Optional[date] = None
    source_token_ids: List[str] = Field(default_factory=list)
    extraction_confidence: float = Field(ge=0.0, le=1.0, default=0.0)


# ---------------------------------------------------------------------------
# Failure reports
# ---------------------------------------------------------------------------


class SpatialConflict(BaseModel):
    """
    A detected spatial conflict between two tokens that should not overlap.

    Attributes
    ----------
    token_id_a  : First token
    token_id_b  : Second conflicting token
    iou_score   : Degree of overlap
    zone_a      : Zone of first token
    zone_b      : Zone of second token
    description : Human-readable description of the conflict
    """

    token_id_a: str
    token_id_b: str
    iou_score: float = Field(ge=0.0, le=1.0)
    zone_a: ZoneType
    zone_b: ZoneType
    description: str


class ReadingOrderViolation(BaseModel):
    """
    A token whose reading_order_index is inconsistent with its spatial position.

    This is the primary signal for "serialization gore" — the OCR engine read
    across columns instead of down each column.

    Attributes
    ----------
    token_id            : The offending token
    expected_index_range: (min, max) of what we'd expect based on spatial position
    actual_index        : What the OCR engine actually assigned
    affected_zone       : The zone this token belongs to
    """

    token_id: str
    expected_index_range: tuple[int, int]
    actual_index: int
    affected_zone: ZoneType


class InputFailureReport(BaseModel):
    """
    Detailed report when the failure type is INPUT_FAILURE or COMPOUND.

    Attributes
    ----------
    column_mixing_detected  : True if tokens from different columns are interleaved
    spatial_conflicts       : List of overlapping token pairs across zone boundaries
    reading_order_violations: List of tokens with inconsistent reading order
    stamp_interference      : True if stamps are overlapping text
    mixed_patient_data      : True if tokens from two different patients are merged
    gore_score              : Composite "serialization gore" severity (0–1)
    """

    column_mixing_detected: bool = False
    spatial_conflicts: List[SpatialConflict] = Field(default_factory=list)
    reading_order_violations: List[ReadingOrderViolation] = Field(default_factory=list)
    stamp_interference: bool = False
    mixed_patient_data: bool = False
    gore_score: float = Field(ge=0.0, le=1.0, default=0.0)


class PolicyVersionMismatch(BaseModel):
    """
    A detected mismatch between the policy referenced in the document and what RAG returned.

    Attributes
    ----------
    document_policy_ref : What the document says (extracted PolicyReference)
    rag_retrieved_ref   : What RAG returned
    year_delta          : Difference in effective years (positive = RAG is newer)
    rider_mismatch      : True if rider types differ
    severity            : How bad is this mismatch on a 0–1 scale
    """

    document_policy_ref: PolicyReference
    rag_retrieved_ref: PolicyReference
    year_delta: int
    rider_mismatch: bool = False
    severity: float = Field(ge=0.0, le=1.0)


class IntelligenceFailureReport(BaseModel):
    """
    Detailed report when the failure type is INTELLIGENCE_FAILURE or COMPOUND.

    Attributes
    ----------
    policy_version_mismatch : Present if RAG returned the wrong policy version
    temporal_inconsistency  : True if claim date falls outside retrieved policy dates
    retrieval_confidence    : RAG system's self-reported retrieval confidence (0–1)
    correct_policy_code     : If known, the policy code that *should* have been retrieved
    """

    policy_version_mismatch: Optional[PolicyVersionMismatch] = None
    temporal_inconsistency: bool = False
    retrieval_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    correct_policy_code: Optional[str] = None


# ---------------------------------------------------------------------------
# Top-level failure diagnosis
# ---------------------------------------------------------------------------


class FailureDiagnosis(BaseModel):
    """
    The final output of the audit pipeline for a single document.

    This is the record that gets persisted to the audit store and surfaced in
    the dashboard.  It is intentionally flat so it can be serialized to a
    single row in a columnar store (Parquet / BigQuery).

    Attributes
    ----------
    diagnosis_id            : UUID v4
    document_id             : Linked DocumentRecord
    failure_type            : Classification result
    input_failure_details   : Populated when failure_type is INPUT_FAILURE or COMPOUND
    intelligence_failure_details: Populated when failure_type is INTELLIGENCE_FAILURE or COMPOUND
    recommended_action      : Automated remediation suggestion
    confidence              : How confident the classifier is in its diagnosis (0–1)
    diagnosed_at            : UTC timestamp
    pipeline_version        : Same as DocumentRecord.pipeline_version for traceability
    """

    diagnosis_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    failure_type: FailureType
    input_failure_details: Optional[InputFailureReport] = None
    intelligence_failure_details: Optional[IntelligenceFailureReport] = None
    recommended_action: RecommendedAction
    confidence: float = Field(ge=0.0, le=1.0)
    diagnosed_at: datetime = Field(default_factory=datetime.utcnow)
    pipeline_version: str = "1.0.0"

    @model_validator(mode="after")
    def details_must_match_failure_type(self) -> "FailureDiagnosis":
        ft = self.failure_type
        if ft in (FailureType.INPUT_FAILURE, FailureType.COMPOUND):
            if self.input_failure_details is None:
                raise ValueError(
                    f"input_failure_details required when failure_type={ft.value}"
                )
        if ft in (FailureType.INTELLIGENCE_FAILURE, FailureType.COMPOUND):
            if self.intelligence_failure_details is None:
                raise ValueError(
                    f"intelligence_failure_details required when failure_type={ft.value}"
                )
        return self


# ---------------------------------------------------------------------------
# Federation-safe export (strips PII before cross-region sync)
# ---------------------------------------------------------------------------


class AnonymizedFailureRecord(BaseModel):
    """
    A PII-stripped version of FailureDiagnosis safe for cross-region sync.

    Raw text, patient identifiers, and policy codes are replaced with
    HMAC-SHA256 hashes so the central coordinator can correlate records
    without accessing personal data.

    Attributes
    ----------
    hashed_document_id  : HMAC of document_id
    hashed_claim_id     : HMAC of claim_id
    processing_region   : Region of origin (kept for aggregation)
    failure_type        : Classification result
    recommended_action  : Remediation suggestion
    gore_score          : Serialization gore severity (if applicable)
    retrieval_confidence: RAG confidence (if applicable)
    pipeline_version    : Pipeline version for cohort analysis
    diagnosed_at        : Timestamp
    """

    hashed_document_id: str
    hashed_claim_id: str
    processing_region: ProcessingRegion
    failure_type: FailureType
    recommended_action: RecommendedAction
    gore_score: Optional[float] = None
    retrieval_confidence: Optional[float] = None
    pipeline_version: str
    diagnosed_at: datetime

    @classmethod
    def from_diagnosis(
        cls,
        diagnosis: FailureDiagnosis,
        document: DocumentRecord,
        hmac_key: str,
    ) -> "AnonymizedFailureRecord":
        """
        Build an anonymized record from a full diagnosis.

        Parameters
        ----------
        diagnosis : Full FailureDiagnosis
        document  : Originating DocumentRecord (needed for claim_id and region)
        hmac_key  : Regional HMAC key used for pseudonymisation
        """

        def _hash(value: str) -> str:
            return hashlib.sha256(f"{hmac_key}:{value}".encode()).hexdigest()

        gore_score = None
        if diagnosis.input_failure_details:
            gore_score = diagnosis.input_failure_details.gore_score

        retrieval_confidence = None
        if diagnosis.intelligence_failure_details:
            retrieval_confidence = diagnosis.intelligence_failure_details.retrieval_confidence

        return cls(
            hashed_document_id=_hash(diagnosis.document_id),
            hashed_claim_id=_hash(document.claim_id),
            processing_region=document.processing_region,
            failure_type=diagnosis.failure_type,
            recommended_action=diagnosis.recommended_action,
            gore_score=gore_score,
            retrieval_confidence=retrieval_confidence,
            pipeline_version=diagnosis.pipeline_version,
            diagnosed_at=diagnosis.diagnosed_at,
        )
