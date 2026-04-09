"""
Agent Schema Models
===================
All structured outputs produced by the multi-agent pipeline.

Design rules:
- Every agent emits a Pydantic model, never free text.
- All coordinate references trace back to `BoundingBox` from Task 1's schema space.
- Failure patterns carry vector embeddings so similarity search works across future docs.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    x_min: float = Field(ge=0.0, le=1.0)
    y_min: float = Field(ge=0.0, le=1.0)
    x_max: float = Field(ge=0.0, le=1.0)
    y_max: float = Field(ge=0.0, le=1.0)
    page_number: int = Field(ge=1, default=1)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class CoordinateEvidence(BaseModel):
    """
    A cited piece of evidence: text extracted at a specific location.

    Agents MUST include a CoordinateEvidence for every factual claim they make.
    This allows the Adversary to inspect the confidence and location of each fact.
    """
    bbox: BoundingBox
    extracted_text: str
    ocr_confidence: float = Field(ge=0.0, le=1.0)
    zone_id: str
    token_id: str


# ---------------------------------------------------------------------------
# Adjuster output
# ---------------------------------------------------------------------------


class ClaimDecision(str, Enum):
    APPROVE = "approve"
    DENY = "deny"
    FLAG = "flag"           # Uncertain — send to manual review
    ESCALATE = "escalate"   # Trigger Adversary agent


class AdjudicationResult(BaseModel):
    """
    Output of the Adjuster Agent.

    Every factual claim (patient age, policy code, procedure cost) must be
    backed by a CoordinateEvidence entry — this is what the Adversary scrutinizes.
    """
    adjudication_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    claim_id: str
    decision: ClaimDecision
    reasoning_chain: List[str]                  # Step-by-step justification
    cited_evidence: List[CoordinateEvidence]    # EVERY fact cited here
    policy_version_used: str
    policy_effective_date: Optional[str] = None
    patient_age_at_claim: Optional[int] = None
    total_claim_amount: Optional[float] = None
    procedure_codes: List[str] = Field(default_factory=list)
    drug_names: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    adjudicated_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Adversary output
# ---------------------------------------------------------------------------


class VulnerabilitySeverity(str, Enum):
    CRITICAL = "critical"   # Logical impossibility — must be investigated
    HIGH = "high"           # Strong anomaly — very likely an error
    MEDIUM = "medium"       # Unusual but possible — needs context
    LOW = "low"             # Minor inconsistency — informational


class Vulnerability(BaseModel):
    """
    A single weakness found by the Adversary Agent in the Adjuster's reasoning.
    """
    vulnerability_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    severity: VulnerabilitySeverity
    attacked_evidence: CoordinateEvidence       # Which cited evidence is suspect
    attack_argument: str                        # Why this evidence is unreliable
    graph_constraint_violated: Optional[str] = None   # Which Neo4j rule was broken
    confidence_penalty: float = Field(ge=0.0, le=1.0, default=0.0)


class AdversarialReport(BaseModel):
    """
    Output of the Adversary Agent.
    """
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    adjudication_id: str
    document_id: str
    vulnerabilities: List[Vulnerability]
    overall_attack_success: bool    # True if Adversary believes the adjudication was flawed
    attack_summary: str
    recommended_override: Optional[ClaimDecision] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def critical_count(self) -> int:
        return sum(1 for v in self.vulnerabilities if v.severity == VulnerabilitySeverity.CRITICAL)

    @property
    def max_severity(self) -> Optional[VulnerabilitySeverity]:
        if not self.vulnerabilities:
            return None
        order = [VulnerabilitySeverity.CRITICAL, VulnerabilitySeverity.HIGH,
                 VulnerabilitySeverity.MEDIUM, VulnerabilitySeverity.LOW]
        for s in order:
            if any(v.severity == s for v in self.vulnerabilities):
                return s
        return None


# ---------------------------------------------------------------------------
# Arbiter output
# ---------------------------------------------------------------------------


class ArbitrationResult(BaseModel):
    """
    Output of the Arbiter Agent.

    The Arbiter is the tiebreaker — it reviews both the Adjuster's reasoning
    and the Adversary's attack, then makes the final call.
    """
    arbitration_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    adjudication_id: str
    adversarial_report_id: str
    document_id: str
    upholds_original: bool          # True = Adjuster was right; False = Adversary was right
    final_decision: ClaimDecision
    reasoning: str
    post_mortem_required: bool      # True = failure confirmed, hand off to PostMortem agent
    post_mortem_priority: Literal["critical", "high", "medium", "low"] = "medium"
    arbitrated_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Post-mortem schema
# ---------------------------------------------------------------------------


class FailureType(str, Enum):
    OCR_MISREAD = "ocr_misread"
    WRONG_POLICY_VERSION = "wrong_policy_version"
    LOGICAL_IMPOSSIBILITY = "logical_impossibility"
    MEDICAL_INCONSISTENCY = "medical_inconsistency"
    TEMPORAL_CONFLICT = "temporal_conflict"
    FINANCIAL_ANOMALY = "financial_anomaly"


class RemediationActionType(str, Enum):
    VLM_RESCAN_REGION = "vlm_rescan_region"
    RAG_REQUERY_WITH_VERSION = "rag_requery_with_version"
    ADD_GRAPH_CONSTRAINT = "add_graph_constraint"
    FLAG_FOR_MANUAL = "flag_for_manual"
    UPDATE_READING_ORDER_MODEL = "update_reading_order_model"


class CypherConstraint(BaseModel):
    """
    A new Neo4j constraint rule generated by the Post-Mortem Agent.
    Added to the graph so future documents are protected.
    """
    constraint_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    cypher_query: str
    description: str
    constraint_type: str        # e.g., "age_impossibility", "drug_dosage", "temporal"
    created_by: str = "post_mortem_agent"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    severity: VulnerabilitySeverity = VulnerabilitySeverity.HIGH


class FailurePattern(BaseModel):
    """
    A generalized failure pattern extracted from a specific incident.

    NOT specific to one document — describes a class of failures that
    may recur across many documents in the future.
    """
    pattern_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    pattern_type: str           # e.g., "column_crossing_date_amount"
    description: str
    detection_signature: Dict[str, Any]   # Structured features for exact matching
    embedding: List[float] = Field(default_factory=list)  # Vector for similarity search
    example_document_id: str
    occurrence_count: int = 1
    last_seen: datetime = Field(default_factory=datetime.utcnow)


class RemediationAction(BaseModel):
    action: RemediationActionType
    target_coordinates: Optional[List[BoundingBox]] = None
    target_document_id: Optional[str] = None
    priority: Literal["critical", "high", "medium", "low"] = "medium"
    description: str
    estimated_fix_confidence: float = Field(ge=0.0, le=1.0, default=0.8)


class PostMortemReport(BaseModel):
    """
    The complete post-mortem analysis of a confirmed pipeline failure.

    This is the key output of the self-healing loop:
    - Root cause in natural language
    - Generalized failure pattern for future detection
    - Optional new Neo4j constraint to prevent recurrence
    - Targeted remediation action (specific coordinates, not whole batch)
    """
    failure_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    arbitration_id: str
    document_id: str
    failure_type: FailureType
    root_cause: str
    affected_coordinates: List[BoundingBox]
    failure_pattern: FailurePattern
    remediation: RemediationAction
    new_constraint: Optional[CypherConstraint] = None
    system_updated: bool = False    # True after rule has been written to Neo4j
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Back-propagation (targeted VLM re-scan)
# ---------------------------------------------------------------------------


class GraphConflict(BaseModel):
    """
    A logical conflict detected by the Knowledge Graph validator.

    Contains the specific coordinates involved so the backpropagation
    mechanism can target ONLY those pixels for VLM re-scan.
    """
    conflict_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    constraint_violated: str            # Which Neo4j rule fired
    violation_description: str
    affected_coordinates: List[BoundingBox]
    original_ocr_texts: List[str]       # What OCR extracted at those coordinates
    constraint_severity: VulnerabilitySeverity
    detected_at: datetime = Field(default_factory=datetime.utcnow)


class RescanResult(BaseModel):
    """
    Result of a targeted VLM re-scan triggered by a GraphConflict.
    """
    rescan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conflict_id: str
    document_id: str
    ocr_was_wrong: bool         # True = OCR misread; False = data is genuinely anomalous
    original_texts: List[str]
    corrected_texts: List[str]  # VLM's reading (may match original if OCR was correct)
    vlm_confidence: float = Field(ge=0.0, le=1.0)
    corrected_coordinates: List[BoundingBox]
    record_updated: bool = False
    outcome: Literal["ocr_corrected", "confirmed_anomaly", "no_change"] = "no_change"
    rescanned_at: datetime = Field(default_factory=datetime.utcnow)
