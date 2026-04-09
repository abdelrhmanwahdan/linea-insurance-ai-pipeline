"""
Adversary Agent (Red-Team)
==========================
Actively searches for weaknesses in the Adjuster's reasoning.

The Adversary's mandate is to be ADVERSARIAL — not to be fair to the Adjuster.
It assumes the worst about every piece of evidence and looks for any way to
challenge the adjudication.

Attack vectors:
1. Low OCR confidence — "You cited this value but OCR confidence was only 0.3"
2. Coordinate cross-zone conflicts — "This token is in the wrong zone for its claimed meaning"
3. Policy version challenges — "The policy you used expired 3 years before this claim"
4. Knowledge Graph violations — "Neo4j says this drug dosage is clinically impossible"
5. Temporal anomalies — "The patient was born after the claim date"
6. Financial anomalies — "This procedure costs 50x the typical range"

The Adversary does NOT make the final decision. It produces AdversarialReport
which the Arbiter evaluates.

LLM Integration Notes
---------------------
In production, `_attack()` calls an adversarially-prompted LLM.
In test/scaffold mode, attacks are deterministic rule-based checks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.agents.schemas import (
    AdversarialReport,
    AdjudicationResult,
    BoundingBox,
    ClaimDecision,
    CoordinateEvidence,
    Vulnerability,
    VulnerabilitySeverity,
)


class AdversaryAgent:
    """
    Red-team agent that attacks the Adjuster's reasoning.

    Parameters
    ----------
    llm_client            : LLM client. None = deterministic mode.
    graph_validator       : Knowledge graph validator instance.
    low_confidence_floor  : OCR confidence below this is an attack target.
    """

    def __init__(
        self,
        llm_client=None,
        graph_validator=None,
        low_confidence_floor: float = 0.6,
    ) -> None:
        self._llm = llm_client
        self._graph = graph_validator
        self.low_confidence_floor = low_confidence_floor

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def attack(
        self,
        adjudication: AdjudicationResult,
        document_data: Dict[str, Any],
        rag_policy: Dict[str, Any],
    ) -> AdversarialReport:
        """
        Attack the Adjuster's adjudication and return found vulnerabilities.

        Parameters
        ----------
        adjudication  : The AdjudicationResult to attack
        document_data : Original document extraction data
        rag_policy    : The policy the Adjuster used

        Returns
        -------
        AdversarialReport with all found vulnerabilities.
        """
        if self._llm:
            return self._attack_llm(adjudication, document_data, rag_policy)
        return self._attack_deterministic(adjudication, document_data, rag_policy)

    # ------------------------------------------------------------------
    # Deterministic attack logic
    # ------------------------------------------------------------------

    def _attack_deterministic(
        self,
        adj: AdjudicationResult,
        doc: Dict[str, Any],
        policy: Dict[str, Any],
    ) -> AdversarialReport:
        vulnerabilities: List[Vulnerability] = []

        # Attack vector 1: Low OCR confidence
        vulnerabilities.extend(self._attack_low_confidence(adj.cited_evidence))

        # Attack vector 2: Policy date coverage
        vulnerabilities.extend(self._attack_policy_dates(adj, policy))

        # Attack vector 3: Age impossibility
        vulnerabilities.extend(self._attack_patient_age(adj, doc))

        # Attack vector 4: Financial anomaly
        vulnerabilities.extend(self._attack_financial(adj, doc, policy))

        # Attack vector 5: Drug dosage
        vulnerabilities.extend(self._attack_drug_dosage(doc))

        # Attack vector 6: Knowledge Graph constraints
        if self._graph:
            vulnerabilities.extend(self._attack_via_graph(adj, doc))

        attack_success = any(
            v.severity in (VulnerabilitySeverity.CRITICAL, VulnerabilitySeverity.HIGH)
            for v in vulnerabilities
        )

        # If attack succeeds and adjuster approved → recommend override to FLAG
        override = None
        if attack_success and adj.decision == ClaimDecision.APPROVE:
            override = ClaimDecision.FLAG

        return AdversarialReport(
            adjudication_id=adj.adjudication_id,
            document_id=adj.document_id,
            vulnerabilities=vulnerabilities,
            overall_attack_success=attack_success,
            attack_summary=self._build_summary(vulnerabilities, attack_success),
            recommended_override=override,
        )

    # ------------------------------------------------------------------
    # Individual attack vectors
    # ------------------------------------------------------------------

    def _attack_low_confidence(
        self, evidence: List[CoordinateEvidence]
    ) -> List[Vulnerability]:
        """Flag any evidence cited with OCR confidence below the floor."""
        vulns = []
        for ev in evidence:
            if ev.ocr_confidence < self.low_confidence_floor:
                severity = (
                    VulnerabilitySeverity.HIGH
                    if ev.ocr_confidence < 0.3
                    else VulnerabilitySeverity.MEDIUM
                )
                vulns.append(
                    Vulnerability(
                        description=(
                            f"Evidence '{ev.extracted_text[:30]}' at zone={ev.zone_id} "
                            f"has OCR confidence {ev.ocr_confidence:.2f} "
                            f"(below floor {self.low_confidence_floor})"
                        ),
                        severity=severity,
                        attacked_evidence=ev,
                        attack_argument=(
                            f"OCR confidence {ev.ocr_confidence:.2f} is below the "
                            f"minimum trustworthy threshold of {self.low_confidence_floor}. "
                            f"This value may be misread. The adjudicator should not rely "
                            f"on this token without VLM confirmation."
                        ),
                        confidence_penalty=1.0 - ev.ocr_confidence,
                    )
                )
        return vulns

    def _attack_policy_dates(
        self,
        adj: AdjudicationResult,
        policy: Dict[str, Any],
    ) -> List[Vulnerability]:
        """Check if the policy version cited by the Adjuster is actually current."""
        vulns = []
        pol_version = adj.policy_version_used
        available_version = policy.get("policy_code", "")

        if pol_version and available_version and pol_version != available_version:
            dummy_ev = CoordinateEvidence(
                bbox=BoundingBox(x_min=0.05, y_min=0.27, x_max=0.45, y_max=0.30),
                extracted_text=pol_version,
                ocr_confidence=0.8,
                zone_id="policy_ref",
                token_id="policy-version-token",
            )
            vulns.append(
                Vulnerability(
                    description=(
                        f"Policy version mismatch: Adjuster used '{pol_version}' "
                        f"but the available version is '{available_version}'"
                    ),
                    severity=VulnerabilitySeverity.HIGH,
                    attacked_evidence=dummy_ev,
                    attack_argument=(
                        f"The Adjuster cited policy '{pol_version}' but the policy "
                        f"retrieved by RAG is '{available_version}'. The benefit "
                        f"schedule may differ between versions, making the adjudication "
                        f"invalid."
                    ),
                    graph_constraint_violated="POLICY_VERSION_MISMATCH",
                )
            )
        return vulns

    def _attack_patient_age(
        self,
        adj: AdjudicationResult,
        doc: Dict[str, Any],
    ) -> List[Vulnerability]:
        """Check for impossible patient ages."""
        vulns = []
        age = adj.patient_age_at_claim
        if age is not None:
            if age < 0:
                dummy_ev = CoordinateEvidence(
                    bbox=BoundingBox(x_min=0.05, y_min=0.05, x_max=0.45, y_max=0.10),
                    extracted_text=str(doc.get("patient_dob", "")),
                    ocr_confidence=0.85,
                    zone_id="patient_info",
                    token_id="dob-token",
                )
                vulns.append(
                    Vulnerability(
                        description=f"IMPOSSIBLE: Patient age at claim date is {age} years",
                        severity=VulnerabilitySeverity.CRITICAL,
                        attacked_evidence=dummy_ev,
                        attack_argument=(
                            f"Patient age {age} is negative — the patient's recorded "
                            f"birthdate is AFTER the claim date. This is a logical "
                            f"impossibility indicating either an OCR misread of the "
                            f"birthdate or incorrect claim date extraction."
                        ),
                        graph_constraint_violated="AGE_IMPOSSIBILITY",
                        confidence_penalty=1.0,
                    )
                )
            elif age > 130:
                dummy_ev = CoordinateEvidence(
                    bbox=BoundingBox(x_min=0.05, y_min=0.05, x_max=0.45, y_max=0.10),
                    extracted_text=str(doc.get("patient_dob", "")),
                    ocr_confidence=0.7,
                    zone_id="patient_info",
                    token_id="dob-token-2",
                )
                vulns.append(
                    Vulnerability(
                        description=f"SUSPICIOUS: Patient age {age} exceeds biological maximum",
                        severity=VulnerabilitySeverity.HIGH,
                        attacked_evidence=dummy_ev,
                        attack_argument=(
                            f"Patient age {age} exceeds the verified maximum human lifespan "
                            f"of ~130 years. The birthdate was likely misread by OCR."
                        ),
                        graph_constraint_violated="AGE_BIOLOGICAL_MAXIMUM",
                        confidence_penalty=0.9,
                    )
                )
        return vulns

    def _attack_financial(
        self,
        adj: AdjudicationResult,
        doc: Dict[str, Any],
        policy: Dict[str, Any],
    ) -> List[Vulnerability]:
        """Check if claim amount is anomalous relative to procedure cost ranges."""
        vulns = []
        amount = adj.total_claim_amount or 0
        procedures = doc.get("procedure_cost_ranges", {})

        for proc_code, (min_cost, max_cost) in procedures.items():
            if amount > max_cost * 10:  # 10x the typical max is highly anomalous
                dummy_ev = CoordinateEvidence(
                    bbox=BoundingBox(x_min=0.05, y_min=0.82, x_max=0.45, y_max=0.85),
                    extracted_text=str(amount),
                    ocr_confidence=0.88,
                    zone_id="cost",
                    token_id="amount-token",
                )
                vulns.append(
                    Vulnerability(
                        description=(
                            f"Claim amount {amount} is {amount/max_cost:.0f}x the typical "
                            f"maximum for procedure {proc_code} (typical max: {max_cost})"
                        ),
                        severity=VulnerabilitySeverity.HIGH,
                        attacked_evidence=dummy_ev,
                        attack_argument=(
                            f"Procedure {proc_code} typically costs between {min_cost} "
                            f"and {max_cost}. The claimed amount {amount} is "
                            f"{amount/max_cost:.0f}x the maximum. This strongly suggests "
                            f"either a decimal point OCR error (e.g., 1000.00 read as "
                            f"100000) or fraudulent inflation."
                        ),
                        graph_constraint_violated="PROCEDURE_COST_ANOMALY",
                    )
                )
        return vulns

    def _attack_drug_dosage(self, doc: Dict[str, Any]) -> List[Vulnerability]:
        """Check if prescribed drug dosages exceed clinical limits."""
        vulns = []
        for drug in doc.get("drugs", []):
            prescribed = drug.get("prescribed_dose_mg", 0)
            max_dose = drug.get("max_daily_dose_mg", float("inf"))
            if prescribed > max_dose * 1.5:
                dummy_ev = CoordinateEvidence(
                    bbox=BoundingBox(x_min=0.05, y_min=0.65, x_max=0.45, y_max=0.70),
                    extracted_text=f"{prescribed}mg {drug.get('name', '')}",
                    ocr_confidence=0.75,
                    zone_id="treatment",
                    token_id=f"drug-{drug.get('name', 'unknown')}-token",
                )
                factor = prescribed / max_dose
                severity = (
                    VulnerabilitySeverity.CRITICAL if factor > 10
                    else VulnerabilitySeverity.HIGH
                )
                vulns.append(
                    Vulnerability(
                        description=(
                            f"Drug {drug.get('name')} prescribed at {prescribed}mg "
                            f"({factor:.1f}x max daily dose of {max_dose}mg)"
                        ),
                        severity=severity,
                        attacked_evidence=dummy_ev,
                        attack_argument=(
                            f"The prescribed dose of {prescribed}mg is {factor:.1f}x "
                            f"the maximum safe daily dose of {max_dose}mg for "
                            f"{drug.get('name')}. This is likely an OCR decimal error "
                            f"(e.g., '50' misread as '500') or unit confusion (mg vs g)."
                        ),
                        graph_constraint_violated="DRUG_DOSAGE_EXCEEDS_LIMIT",
                        confidence_penalty=min(1.0, (factor - 1.5) / 10),
                    )
                )
        return vulns

    def _attack_via_graph(
        self,
        adj: AdjudicationResult,
        doc: Dict[str, Any],
    ) -> List[Vulnerability]:
        """Run the Knowledge Graph validator and convert conflicts to vulnerabilities."""
        vulns = []
        conflicts = self._graph.validate_document(doc)
        for conflict in conflicts:
            dummy_ev = CoordinateEvidence(
                bbox=conflict.affected_coordinates[0] if conflict.affected_coordinates
                     else BoundingBox(x_min=0.0, y_min=0.0, x_max=0.1, y_max=0.05),
                extracted_text=", ".join(conflict.original_ocr_texts[:2]),
                ocr_confidence=0.7,
                zone_id="unknown",
                token_id=f"kg-conflict-{conflict.conflict_id}",
            )
            vulns.append(
                Vulnerability(
                    description=conflict.violation_description,
                    severity=conflict.constraint_severity,
                    attacked_evidence=dummy_ev,
                    attack_argument=(
                        f"Knowledge Graph constraint '{conflict.constraint_violated}' "
                        f"was violated: {conflict.violation_description}"
                    ),
                    graph_constraint_violated=conflict.constraint_violated,
                )
            )
        return vulns

    # ------------------------------------------------------------------
    # LLM integration point
    # ------------------------------------------------------------------

    def _attack_llm(self, adj, doc, policy) -> AdversarialReport:
        """
        Production path: calls an adversarially-prompted LLM.

        The system prompt instructs the model to:
        1. Assume the Adjuster is wrong until proven otherwise
        2. Check every cited coordinate for plausibility
        3. Look for internal contradictions in the reasoning chain
        4. Use the Knowledge Graph to find logical impossibilities
        """
        raise NotImplementedError("Pass llm_client=None for deterministic mode.")

    @staticmethod
    def _build_summary(
        vulns: List[Vulnerability], success: bool
    ) -> str:
        if not vulns:
            return "No vulnerabilities found. Adjudication appears sound."
        critical = [v for v in vulns if v.severity == VulnerabilitySeverity.CRITICAL]
        high = [v for v in vulns if v.severity == VulnerabilitySeverity.HIGH]
        summary = f"Found {len(vulns)} vulnerabilities"
        if critical:
            summary += f" ({len(critical)} CRITICAL"
            if high:
                summary += f", {len(high)} HIGH"
            summary += ")"
        summary += ". "
        if success:
            summary += "Adjudication is challenged — routing to Arbiter."
        else:
            summary += "Weaknesses found but not sufficient to override adjudication."
        return summary
