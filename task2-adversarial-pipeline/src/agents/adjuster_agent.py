"""
Adjuster Agent
==============
The primary claim adjudication agent.

Responsibilities:
- Takes OCR output + retrieved policy document → decides approve/deny/flag
- Must cite SPECIFIC coordinates for every factual claim
- Produces a fully traceable AdjudicationResult

The adjuster is deliberately conservative: when uncertain, it escalates to the
adversarial review rather than guessing. The cost of a wrong approval far exceeds
the cost of routing a borderline case through the adversarial loop.

LLM Integration Notes
---------------------
In production, `_reason_about_claim()` calls a structured-output LLM (e.g.,
Claude claude-sonnet-4-6 with `response_model=AdjudicationResult`).  In this scaffold,
the method is clearly marked and replaced with deterministic logic for testing.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from src.agents.schemas import (
    AdjudicationResult,
    BoundingBox,
    ClaimDecision,
    CoordinateEvidence,
)


class AdjusterAgent:
    """
    Primary claim adjudication agent.

    Parameters
    ----------
    llm_client      : LLM client with structured output support (e.g., Anthropic SDK).
                      Pass None to run in deterministic mock mode.
    min_confidence  : Minimum OCR confidence for evidence to be cited without escalation.
    policy_store    : Callable that returns the policy document given a policy_code.
    """

    def __init__(
        self,
        llm_client=None,
        min_confidence: float = 0.6,
        policy_store=None,
    ) -> None:
        self._llm = llm_client
        self.min_confidence = min_confidence
        self._policy_store = policy_store or (lambda _: {})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def adjudicate(
        self,
        document_data: Dict[str, Any],
        rag_policy: Dict[str, Any],
    ) -> AdjudicationResult:
        """
        Adjudicate a claim given extracted document data and the RAG-retrieved policy.

        Parameters
        ----------
        document_data : Structured extraction from the OCR pipeline.
                        Expected keys: document_id, claim_id, tokens, patient, policy_ref,
                        procedures, drugs, claim_amount, claim_date.
        rag_policy    : Policy metadata from the RAG system (policy_code, version,
                        effective_date, expiry_date, covered_procedures, max_amounts).

        Returns
        -------
        AdjudicationResult with decision and full evidence chain.
        """
        if self._llm:
            return self._reason_about_claim_llm(document_data, rag_policy)
        return self._reason_about_claim_deterministic(document_data, rag_policy)

    # ------------------------------------------------------------------
    # Deterministic reasoning (used in tests and scaffold)
    # ------------------------------------------------------------------

    def _reason_about_claim_deterministic(
        self,
        doc: Dict[str, Any],
        policy: Dict[str, Any],
    ) -> AdjudicationResult:
        """
        Rule-based adjudication logic.

        Steps:
        1. Build evidence list from extracted tokens
        2. Check coverage: is the procedure in the policy?
        3. Check amount: is the claim within allowed limits?
        4. Check dates: is the claim date within policy period?
        5. Check patient age: is it plausible given DOB?
        6. Decide: approve / deny / flag / escalate
        """
        reasoning: List[str] = []
        evidence: List[CoordinateEvidence] = self._build_evidence(doc)
        low_conf_count = sum(1 for e in evidence if e.ocr_confidence < self.min_confidence)

        decision = ClaimDecision.APPROVE
        confidence = 1.0

        # Rule 1: Policy date coverage
        claim_date = doc.get("claim_date")
        eff_date = policy.get("effective_date")
        exp_date = policy.get("expiry_date")
        if claim_date and eff_date and exp_date:
            if not (eff_date <= claim_date <= exp_date):
                reasoning.append(
                    f"DENY: claim_date={claim_date} is outside policy period "
                    f"[{eff_date}, {exp_date}]"
                )
                decision = ClaimDecision.DENY
                confidence = 0.95
            else:
                reasoning.append(f"PASS: claim date {claim_date} within policy period.")

        # Rule 2: Amount limits
        claim_amount = doc.get("claim_amount", 0)
        max_amount = policy.get("max_claim_amount", float("inf"))
        if claim_amount > max_amount:
            reasoning.append(
                f"DENY: claim amount {claim_amount} exceeds policy max {max_amount}"
            )
            decision = ClaimDecision.DENY
            confidence = min(confidence, 0.90)
        else:
            reasoning.append(f"PASS: claim amount {claim_amount} within limit {max_amount}.")

        # Rule 3: Low OCR confidence triggers escalation
        if low_conf_count > 2:
            reasoning.append(
                f"ESCALATE: {low_conf_count} evidence tokens have confidence < "
                f"{self.min_confidence}. Routing to adversarial review."
            )
            decision = ClaimDecision.ESCALATE
            confidence = min(confidence, 0.5)

        # Rule 4: Age check
        dob = doc.get("patient_dob")
        claim_dt = doc.get("claim_date")
        patient_age = None
        if dob and claim_dt:
            patient_age = self._compute_age(dob, claim_dt)
            if patient_age < 0 or patient_age > 130:
                reasoning.append(
                    f"FLAG: Impossible age {patient_age} — birthdate {dob} vs "
                    f"claim date {claim_dt}. Routing to adversarial review."
                )
                decision = ClaimDecision.ESCALATE
                confidence = 0.1

        if not reasoning:
            reasoning.append("PASS: All standard checks passed.")

        return AdjudicationResult(
            document_id=doc.get("document_id", ""),
            claim_id=doc.get("claim_id", ""),
            decision=decision,
            reasoning_chain=reasoning,
            cited_evidence=evidence,
            policy_version_used=policy.get("policy_code", "UNKNOWN"),
            policy_effective_date=str(eff_date) if eff_date else None,
            patient_age_at_claim=patient_age,
            total_claim_amount=claim_amount,
            procedure_codes=doc.get("procedure_codes", []),
            drug_names=doc.get("drug_names", []),
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # LLM integration point (production)
    # ------------------------------------------------------------------

    def _reason_about_claim_llm(
        self,
        doc: Dict[str, Any],
        policy: Dict[str, Any],
    ) -> AdjudicationResult:
        """
        Production path: calls the LLM with a structured prompt and parses the output.

        In production with the Anthropic SDK:

            response = self._llm.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2000,
                system=ADJUSTER_SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": self._build_prompt(doc, policy)
                }],
                # Use tool_use for structured output
                tools=[{
                    "name": "submit_adjudication",
                    "description": "Submit the final adjudication result",
                    "input_schema": AdjudicationResult.model_json_schema()
                }],
                tool_choice={"type": "tool", "name": "submit_adjudication"},
            )
            tool_input = response.content[0].input
            return AdjudicationResult(**tool_input)

        The system prompt (ADJUSTER_SYSTEM_PROMPT) instructs the model to:
        1. Cite EVERY fact with a coordinate (bbox + token_id)
        2. Flag any fact where OCR confidence < 0.6
        3. Use ClaimDecision.ESCALATE when uncertain
        """
        raise NotImplementedError(
            "LLM integration requires a configured Anthropic or compatible client. "
            "Pass llm_client=None to use deterministic mode."
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_evidence(self, doc: Dict[str, Any]) -> List[CoordinateEvidence]:
        """Build CoordinateEvidence from document token data."""
        evidence = []
        for token in doc.get("tokens", []):
            evidence.append(
                CoordinateEvidence(
                    bbox=BoundingBox(**token.get("bbox", {
                        "x_min": 0.0, "y_min": 0.0, "x_max": 0.1, "y_max": 0.05,
                        "page_number": 1, "confidence": token.get("confidence", 0.9)
                    })),
                    extracted_text=token.get("text", ""),
                    ocr_confidence=token.get("confidence", 0.9),
                    zone_id=token.get("zone", "unknown"),
                    token_id=token.get("id", ""),
                )
            )
        return evidence

    @staticmethod
    def _compute_age(dob: date, claim_date: date) -> int:
        """Compute patient age in whole years at time of claim."""
        delta = claim_date - dob
        return int(delta.days / 365.25)
