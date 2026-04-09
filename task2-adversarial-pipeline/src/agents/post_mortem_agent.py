"""
Post-Mortem Agent (The Self-Healing Core)
==========================================
Analyzes confirmed failures, extracts generalized patterns, and updates
the system to prevent recurrence.

This is THE key innovation: it doesn't just log failures — it generalizes
them into reusable rules and writes those rules back into Neo4j so that
future documents are protected automatically.

The full self-healing loop:
1. Arbiter confirms a failure → calls PostMortemAgent.analyze()
2. Agent classifies the failure type
3. Agent extracts a GENERALIZED pattern ("not just doc X, but any doc where...")
4. Agent generates a new Cypher constraint (if applicable)
5. Agent writes the constraint to Neo4j via RuleUpdater
6. Agent stores the pattern embedding in the vector store
7. Agent triggers targeted VLM re-scan via Backpropagation module

LLM Integration Notes
---------------------
In production, `_classify_failure()` and `_extract_pattern()` use LLM calls.
The scaffold implements these deterministically based on the vulnerability types.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any, Dict, List, Optional

from src.agents.schemas import (
    AdjudicationResult,
    AdversarialReport,
    ArbitrationResult,
    BoundingBox,
    ClaimDecision,
    CypherConstraint,
    FailurePattern,
    FailureType,
    PostMortemReport,
    RemediationAction,
    RemediationActionType,
    Vulnerability,
    VulnerabilitySeverity,
)


class PostMortemAgent:
    """
    Analyzes confirmed failures and updates the system's constraint graph.

    Parameters
    ----------
    llm_client   : LLM client. None = deterministic mode.
    rule_updater : RuleUpdater instance to write new constraints to Neo4j.
    pattern_store: FailurePatternStore to persist learned patterns.
    embedding_fn : Optional function to compute semantic embeddings.
                   Signature: (text: str) -> List[float]
    """

    def __init__(
        self,
        llm_client=None,
        rule_updater=None,
        pattern_store=None,
        embedding_fn=None,
    ) -> None:
        self._llm = llm_client
        self._rule_updater = rule_updater
        self._pattern_store = pattern_store
        self._embed = embedding_fn or self._deterministic_embedding

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        arbitration: ArbitrationResult,
        adjudication: AdjudicationResult,
        adversarial_report: AdversarialReport,
        document_data: Dict[str, Any],
    ) -> PostMortemReport:
        """
        Run the full post-mortem analysis on a confirmed failure.

        Parameters
        ----------
        arbitration       : The Arbiter's verdict (post_mortem_required=True)
        adjudication      : The original Adjuster decision (to extract context)
        adversarial_report: The Adversary's findings (to identify root cause)
        document_data     : Original document extraction (for coordinates)

        Returns
        -------
        PostMortemReport with pattern, constraint, and remediation action.
        """
        assert arbitration.post_mortem_required, (
            "PostMortemAgent.analyze() called without post_mortem_required=True"
        )

        # Step 1: Classify the failure
        failure_type = self._classify_failure(adversarial_report)

        # Step 2: Identify the coordinates involved
        affected_coords = self._extract_affected_coordinates(
            adversarial_report, document_data
        )

        # Step 3: Generate root cause explanation
        root_cause = self._generate_root_cause(
            failure_type, adversarial_report, adjudication
        )

        # Step 4: Extract generalized failure pattern
        pattern = self._extract_pattern(
            failure_type, adversarial_report, adjudication, document_data
        )

        # Step 5: Generate new Neo4j constraint (if applicable)
        new_constraint = self._generate_constraint(failure_type, adversarial_report)

        # Step 6: Determine remediation action
        remediation = self._determine_remediation(
            failure_type, affected_coords, adjudication.document_id
        )

        report = PostMortemReport(
            arbitration_id=arbitration.arbitration_id,
            document_id=adjudication.document_id,
            failure_type=failure_type,
            root_cause=root_cause,
            affected_coordinates=affected_coords,
            failure_pattern=pattern,
            remediation=remediation,
            new_constraint=new_constraint,
            system_updated=False,
        )

        # Step 7: Persist the pattern and update Neo4j
        self._persist(report)

        return report

    # ------------------------------------------------------------------
    # Classification logic
    # ------------------------------------------------------------------

    def _classify_failure(self, report: AdversarialReport) -> FailureType:
        """
        Classify the failure type based on which vulnerabilities were found.

        Priority order:
        CRITICAL > LOGICAL_IMPOSSIBILITY > MEDICAL > TEMPORAL > FINANCIAL > OCR
        """
        constraint_names = {
            v.graph_constraint_violated
            for v in report.vulnerabilities
            if v.graph_constraint_violated
        }

        if "AGE_IMPOSSIBILITY" in constraint_names:
            return FailureType.LOGICAL_IMPOSSIBILITY

        if "DRUG_DOSAGE_EXCEEDS_LIMIT" in constraint_names:
            return FailureType.MEDICAL_INCONSISTENCY

        if "TEMPORAL_CONFLICT" in constraint_names or any(
            "temporal" in (v.description or "").lower() for v in report.vulnerabilities
        ):
            return FailureType.TEMPORAL_CONFLICT

        if "POLICY_VERSION_MISMATCH" in constraint_names:
            return FailureType.WRONG_POLICY_VERSION

        if "PROCEDURE_COST_ANOMALY" in constraint_names:
            return FailureType.FINANCIAL_ANOMALY

        # Fallback: if all vulnerabilities are low-confidence OCR issues → ocr_misread
        all_ocr = all(
            "confidence" in v.description.lower() or "ocr" in v.description.lower()
            for v in report.vulnerabilities
        )
        if all_ocr:
            return FailureType.OCR_MISREAD

        return FailureType.LOGICAL_IMPOSSIBILITY  # Safe default for unknowns

    # ------------------------------------------------------------------
    # Coordinate extraction
    # ------------------------------------------------------------------

    def _extract_affected_coordinates(
        self,
        report: AdversarialReport,
        doc: Dict[str, Any],
    ) -> List[BoundingBox]:
        """Collect the specific bounding boxes involved in the failure."""
        coords = []
        for vuln in report.vulnerabilities:
            if vuln.severity in (VulnerabilitySeverity.CRITICAL, VulnerabilitySeverity.HIGH):
                coords.append(vuln.attacked_evidence.bbox)
        return coords if coords else [
            BoundingBox(x_min=0.0, y_min=0.0, x_max=0.1, y_max=0.05)
        ]

    # ------------------------------------------------------------------
    # Root cause generation
    # ------------------------------------------------------------------

    def _generate_root_cause(
        self,
        failure_type: FailureType,
        report: AdversarialReport,
        adj: AdjudicationResult,
    ) -> str:
        """
        Generate a natural-language root cause explanation.

        In production, this calls an LLM with a summarization prompt.
        Here we template based on failure type.
        """
        templates = {
            FailureType.LOGICAL_IMPOSSIBILITY: (
                "The document contains a logical impossibility: {desc}. "
                "This is most likely caused by OCR column-mixing — a field from one "
                "semantic zone (e.g., birthdate) was incorrectly placed in another "
                "(e.g., policy number). The adjudicator failed to detect this because "
                "the cited evidence had borderline confidence scores."
            ),
            FailureType.MEDICAL_INCONSISTENCY: (
                "A prescribed drug dosage exceeds the clinically established maximum: "
                "{desc}. This is typically caused by an OCR decimal-point misread "
                "(e.g., '50mg' read as '500mg') or unit confusion (mg vs g). "
                "The adjudicator should have flagged this against the drug database."
            ),
            FailureType.TEMPORAL_CONFLICT: (
                "The claim references dates that are temporally inconsistent: {desc}. "
                "The most common cause is a policy version mismatch — the RAG system "
                "retrieved a newer policy version than the one referenced in the document."
            ),
            FailureType.WRONG_POLICY_VERSION: (
                "The adjudicator used policy version '{policy}' but the correct version "
                "is different: {desc}. This is a RAG retrieval failure — the vector "
                "similarity search returned the wrong policy document."
            ),
            FailureType.FINANCIAL_ANOMALY: (
                "The claimed amount is anomalously high relative to typical procedure "
                "costs: {desc}. This likely indicates an OCR misread of the amount "
                "(e.g., missing decimal point) or potential fraud."
            ),
            FailureType.OCR_MISREAD: (
                "One or more key values were extracted with low OCR confidence and "
                "appear to be misread: {desc}. A targeted VLM re-scan of the affected "
                "regions should correct the extraction."
            ),
        }
        top_vuln = max(
            report.vulnerabilities,
            key=lambda v: {"critical": 4, "high": 3, "medium": 2, "low": 1}[v.severity.value],
            default=None,
        )
        desc = top_vuln.description if top_vuln else "unknown cause"
        template = templates.get(failure_type, "Failure detected: {desc}.")
        return template.format(
            desc=desc,
            policy=adj.policy_version_used,
        )

    # ------------------------------------------------------------------
    # Pattern extraction (the generalization step)
    # ------------------------------------------------------------------

    def _extract_pattern(
        self,
        failure_type: FailureType,
        report: AdversarialReport,
        adj: AdjudicationResult,
        doc: Dict[str, Any],
    ) -> FailurePattern:
        """
        Generalize from a specific failure to a reusable detection pattern.

        KEY DESIGN PRINCIPLE: the pattern describes a CLASS of failures,
        not just this one document.  Future documents matching this pattern
        will be pre-emptively flagged before the adjudicator sees them.
        """
        # Build a detection signature — features that identify this pattern
        signature = self._build_detection_signature(failure_type, report, doc)

        # Create a human-readable pattern description
        pattern_description = self._describe_pattern(failure_type, signature)

        # Generate an embedding for similarity search against future documents
        pattern_text = f"{failure_type.value}: {pattern_description}"
        embedding = self._embed(pattern_text)

        return FailurePattern(
            pattern_type=failure_type.value,
            description=pattern_description,
            detection_signature=signature,
            embedding=embedding,
            example_document_id=adj.document_id,
        )

    def _build_detection_signature(
        self,
        failure_type: FailureType,
        report: AdversarialReport,
        doc: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build a structured feature dict for exact-match future detection."""
        base = {
            "failure_type": failure_type.value,
            "vulnerability_count": len(report.vulnerabilities),
            "max_severity": report.max_severity.value if report.max_severity else "low",
            "violated_constraints": [
                v.graph_constraint_violated
                for v in report.vulnerabilities
                if v.graph_constraint_violated
            ],
        }

        # Add failure-type-specific features
        if failure_type == FailureType.MEDICAL_INCONSISTENCY:
            base["feature_type"] = "drug_dosage_ratio"
            base["threshold_ratio"] = 1.5   # > 1.5x max dose triggers this pattern

        elif failure_type == FailureType.LOGICAL_IMPOSSIBILITY:
            base["feature_type"] = "temporal_impossibility"
            base["check"] = "patient_age_at_claim < 0 OR patient_age_at_claim > 130"

        elif failure_type == FailureType.FINANCIAL_ANOMALY:
            base["feature_type"] = "procedure_cost_ratio"
            base["threshold_ratio"] = 10.0  # > 10x typical max → flag

        elif failure_type == FailureType.WRONG_POLICY_VERSION:
            base["feature_type"] = "policy_version_mismatch"
            base["check"] = "doc.policy_version != rag.policy_version"

        elif failure_type == FailureType.OCR_MISREAD:
            min_conf = min(
                (v.attacked_evidence.ocr_confidence for v in report.vulnerabilities),
                default=0.5,
            )
            base["feature_type"] = "low_ocr_confidence"
            base["min_confidence_seen"] = round(min_conf, 3)
            base["threshold"] = 0.4  # Re-trigger if confidence < 0.4

        return base

    @staticmethod
    def _describe_pattern(failure_type: FailureType, signature: Dict) -> str:
        descriptions = {
            FailureType.LOGICAL_IMPOSSIBILITY: (
                "Any document where the computed patient age at claim date is negative "
                "or exceeds 130 years — indicating a date-field OCR misread or "
                "column-crossing between patient info and policy dates."
            ),
            FailureType.MEDICAL_INCONSISTENCY: (
                f"Any prescription where the documented dose exceeds "
                f"{signature.get('threshold_ratio', 1.5)}x the drug's maximum daily "
                f"dose — indicating an OCR decimal/unit misread."
            ),
            FailureType.TEMPORAL_CONFLICT: (
                "Any claim where the claim date falls outside the effective/expiry "
                "window of the retrieved policy — indicating a RAG version mismatch."
            ),
            FailureType.WRONG_POLICY_VERSION: (
                "Any document where the policy code extracted by OCR differs from "
                "the policy version returned by RAG — indicating stale vector embeddings."
            ),
            FailureType.FINANCIAL_ANOMALY: (
                f"Any claim where the total amount exceeds "
                f"{signature.get('threshold_ratio', 10.0)}x the typical maximum for "
                f"the referenced procedure — indicating OCR decimal misread or fraud."
            ),
            FailureType.OCR_MISREAD: (
                f"Any document where critical fields (patient ID, dates, amounts) have "
                f"OCR confidence below {signature.get('threshold', 0.4)} — "
                f"requiring VLM re-scan of those specific regions."
            ),
        }
        return descriptions.get(failure_type, f"Unknown pattern: {failure_type.value}")

    # ------------------------------------------------------------------
    # Cypher constraint generation
    # ------------------------------------------------------------------

    def _generate_constraint(
        self,
        failure_type: FailureType,
        report: AdversarialReport,
    ) -> Optional[CypherConstraint]:
        """
        Generate a new Neo4j constraint rule to prevent recurrence.

        Only certain failure types warrant a new graph constraint.
        OCR misreads, for example, are better addressed by lowering the
        confidence threshold — not by adding a graph rule.
        """
        generators = {
            FailureType.LOGICAL_IMPOSSIBILITY: self._cypher_age_impossibility,
            FailureType.MEDICAL_INCONSISTENCY: self._cypher_drug_dosage,
            FailureType.TEMPORAL_CONFLICT: self._cypher_temporal_conflict,
            FailureType.WRONG_POLICY_VERSION: self._cypher_policy_version,
            FailureType.FINANCIAL_ANOMALY: self._cypher_financial_anomaly,
        }
        gen = generators.get(failure_type)
        return gen(report) if gen else None

    @staticmethod
    def _cypher_age_impossibility(_report) -> CypherConstraint:
        return CypherConstraint(
            cypher_query="""
MATCH (p:Patient)-[:FILED_CLAIM]->(c:Claim)
WHERE duration.between(date(p.dob), date(c.date)).years < 0
   OR duration.between(date(p.dob), date(c.date)).years > 130
RETURN p.id AS patient_id, c.id AS claim_id,
       'IMPOSSIBLE: Patient age at claim date is ' +
       toString(duration.between(date(p.dob), date(c.date)).years) +
       ' years' AS violation
""".strip(),
            description=(
                "Detects claims where the patient age at claim date is negative "
                "or exceeds 130 years."
            ),
            constraint_type="age_impossibility",
            severity=VulnerabilitySeverity.CRITICAL,
        )

    @staticmethod
    def _cypher_drug_dosage(_report) -> CypherConstraint:
        return CypherConstraint(
            cypher_query="""
MATCH (c:Claim)-[:INCLUDES_DRUG]->(d:Drug)
WHERE c.dosage_mg > d.max_daily_dose_mg * 1.5
RETURN c.id AS claim_id, d.name AS drug_name,
       c.dosage_mg AS prescribed_mg,
       d.max_daily_dose_mg AS max_daily_mg,
       'WARNING: Dosage ' + toString(c.dosage_mg) + 'mg exceeds ' +
       toString(toFloat(c.dosage_mg) / d.max_daily_dose_mg) +
       'x max daily dose' AS violation
""".strip(),
            description=(
                "Detects drug prescriptions exceeding 150% of the maximum daily dose."
            ),
            constraint_type="drug_dosage_exceeds_limit",
            severity=VulnerabilitySeverity.HIGH,
        )

    @staticmethod
    def _cypher_temporal_conflict(_report) -> CypherConstraint:
        return CypherConstraint(
            cypher_query="""
MATCH (c:Claim)-[:REFERENCES_POLICY]->(pol:Policy)
WHERE date(c.date) < date(pol.effective_date)
   OR date(c.date) > date(pol.expiry_date)
RETURN c.id AS claim_id, pol.id AS policy_id,
       c.date AS claim_date,
       pol.effective_date AS eff_date,
       pol.expiry_date AS exp_date,
       'IMPOSSIBLE: Claim date ' + c.date +
       ' outside policy period [' + pol.effective_date +
       ', ' + pol.expiry_date + ']' AS violation
""".strip(),
            description=(
                "Detects claims with dates outside the referenced policy's "
                "effective period."
            ),
            constraint_type="temporal_conflict",
            severity=VulnerabilitySeverity.CRITICAL,
        )

    @staticmethod
    def _cypher_policy_version(_report) -> CypherConstraint:
        return CypherConstraint(
            cypher_query="""
MATCH (c:Claim)-[:REFERENCES_POLICY]->(pol:Policy)
WHERE c.extracted_policy_version IS NOT NULL
  AND c.extracted_policy_version <> pol.version
RETURN c.id AS claim_id, pol.id AS policy_id,
       c.extracted_policy_version AS doc_version,
       pol.version AS db_version,
       'MISMATCH: Document references ' + c.extracted_policy_version +
       ' but retrieved version is ' + pol.version AS violation
""".strip(),
            description=(
                "Detects claims where the policy version extracted from the document "
                "does not match the version in the knowledge graph."
            ),
            constraint_type="policy_version_mismatch",
            severity=VulnerabilitySeverity.HIGH,
        )

    @staticmethod
    def _cypher_financial_anomaly(_report) -> CypherConstraint:
        return CypherConstraint(
            cypher_query="""
MATCH (c:Claim)-[:FOR_PROCEDURE]->(proc:Procedure)
WHERE c.amount > proc.typical_cost_range_max * 10
RETURN c.id AS claim_id, proc.code AS procedure_code,
       c.amount AS claimed_amount,
       proc.typical_cost_range_max AS typical_max,
       'ANOMALY: Claimed ' + toString(c.amount) +
       ' is ' + toString(toFloat(c.amount) / proc.typical_cost_range_max) +
       'x typical maximum' AS violation
""".strip(),
            description=(
                "Detects claim amounts exceeding 10x the typical maximum for "
                "the referenced procedure."
            ),
            constraint_type="procedure_cost_anomaly",
            severity=VulnerabilitySeverity.HIGH,
        )

    # ------------------------------------------------------------------
    # Remediation
    # ------------------------------------------------------------------

    def _determine_remediation(
        self,
        failure_type: FailureType,
        affected_coords: List[BoundingBox],
        document_id: str,
    ) -> RemediationAction:
        """Map failure type to the most appropriate targeted remediation."""
        action_map = {
            FailureType.OCR_MISREAD: RemediationActionType.VLM_RESCAN_REGION,
            FailureType.LOGICAL_IMPOSSIBILITY: RemediationActionType.VLM_RESCAN_REGION,
            FailureType.MEDICAL_INCONSISTENCY: RemediationActionType.VLM_RESCAN_REGION,
            FailureType.WRONG_POLICY_VERSION: RemediationActionType.RAG_REQUERY_WITH_VERSION,
            FailureType.TEMPORAL_CONFLICT: RemediationActionType.RAG_REQUERY_WITH_VERSION,
            FailureType.FINANCIAL_ANOMALY: RemediationActionType.VLM_RESCAN_REGION,
        }
        priority_map = {
            FailureType.LOGICAL_IMPOSSIBILITY: "critical",
            FailureType.MEDICAL_INCONSISTENCY: "critical",
            FailureType.FINANCIAL_ANOMALY: "high",
            FailureType.TEMPORAL_CONFLICT: "high",
            FailureType.WRONG_POLICY_VERSION: "medium",
            FailureType.OCR_MISREAD: "medium",
        }
        action = action_map.get(failure_type, RemediationActionType.FLAG_FOR_MANUAL)
        priority = priority_map.get(failure_type, "medium")

        descriptions = {
            RemediationActionType.VLM_RESCAN_REGION: (
                f"Re-scan {len(affected_coords)} specific coordinate region(s) with VLM. "
                f"Batch is NOT restarted — only these pixels are re-processed."
            ),
            RemediationActionType.RAG_REQUERY_WITH_VERSION: (
                "Re-run RAG lookup with explicit policy version constraint to prevent "
                "retrieval of an incorrect version."
            ),
        }

        return RemediationAction(
            action=action,
            target_coordinates=affected_coords,
            target_document_id=document_id,
            priority=priority,
            description=descriptions.get(action, "Manual review required."),
            estimated_fix_confidence=0.85 if action == RemediationActionType.VLM_RESCAN_REGION else 0.75,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist(self, report: PostMortemReport) -> None:
        """Write the new constraint to Neo4j and store the pattern embedding."""
        if self._rule_updater and report.new_constraint:
            self._rule_updater.add_constraint(report.new_constraint)
            report.system_updated = True

        if self._pattern_store:
            self._pattern_store.upsert(report.failure_pattern)

    # ------------------------------------------------------------------
    # Deterministic embedding (for testing without an embedding model)
    # ------------------------------------------------------------------

    @staticmethod
    def _deterministic_embedding(text: str) -> List[float]:
        """
        Produce a deterministic pseudo-embedding from text for testing.
        In production, replace with a real embedding model call.
        """
        h = hashlib.sha256(text.encode()).digest()
        # Convert 32 bytes → 32 floats in [-1, 1]
        return [(b / 127.5) - 1.0 for b in h]
