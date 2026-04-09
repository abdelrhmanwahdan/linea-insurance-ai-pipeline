"""
Arbiter Agent
=============
The tiebreaker between the Adjuster and the Adversary.

The Arbiter is only invoked when the Adversary finds issues.  It reviews:
- The Adjuster's original reasoning and cited evidence
- The Adversary's vulnerabilities and attack arguments

Then makes a final binding decision:
- Uphold Adjuster → adversarial challenge was not sufficient
- Override Adjuster → adversarial challenge was valid, trigger Post-Mortem

The Arbiter must be MORE conservative than both agents: when in doubt, it
triggers a post-mortem rather than letting a potentially-wrong decision through.

LLM Integration Notes
---------------------
In production, the Arbiter calls a different (larger) model than the Adjuster
and Adversary — ideally one with longer context to review both full reports.
"""

from __future__ import annotations

from typing import Any, Dict, List

from src.agents.schemas import (
    AdversarialReport,
    AdjudicationResult,
    ArbitrationResult,
    ClaimDecision,
    Vulnerability,
    VulnerabilitySeverity,
)


class ArbiterAgent:
    """
    Arbiter agent that resolves adjuster-adversary disagreements.

    Parameters
    ----------
    llm_client              : LLM client. None = deterministic mode.
    critical_threshold      : Number of CRITICAL vulnerabilities that auto-override.
    high_threshold          : Number of HIGH vulnerabilities that auto-override.
    post_mortem_on_override : Always trigger post-mortem when Arbiter overrides.
    """

    def __init__(
        self,
        llm_client=None,
        critical_threshold: int = 1,
        high_threshold: int = 2,
        post_mortem_on_override: bool = True,
    ) -> None:
        self._llm = llm_client
        self.critical_threshold = critical_threshold
        self.high_threshold = high_threshold
        self.post_mortem_on_override = post_mortem_on_override

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def arbitrate(
        self,
        adjudication: AdjudicationResult,
        adversarial_report: AdversarialReport,
    ) -> ArbitrationResult:
        """
        Review the Adjuster's and Adversary's positions and make the final call.

        Parameters
        ----------
        adjudication       : The Adjuster's original decision
        adversarial_report : The Adversary's list of vulnerabilities

        Returns
        -------
        ArbitrationResult with final decision and post-mortem flag.
        """
        if self._llm:
            return self._arbitrate_llm(adjudication, adversarial_report)
        return self._arbitrate_deterministic(adjudication, adversarial_report)

    # ------------------------------------------------------------------
    # Deterministic arbitration logic
    # ------------------------------------------------------------------

    def _arbitrate_deterministic(
        self,
        adj: AdjudicationResult,
        report: AdversarialReport,
    ) -> ArbitrationResult:
        """
        Scoring-based arbitration:
        1. Score each vulnerability by severity weight
        2. Apply a "benefit of the doubt" bonus to the Adjuster
        3. If Adversary's score exceeds threshold → override
        4. Always post-mortem on CRITICAL vulnerabilities
        """
        severity_weights = {
            VulnerabilitySeverity.CRITICAL: 10.0,
            VulnerabilitySeverity.HIGH: 3.0,
            VulnerabilitySeverity.MEDIUM: 1.0,
            VulnerabilitySeverity.LOW: 0.2,
        }

        total_attack_score = sum(
            severity_weights[v.severity] for v in report.vulnerabilities
        )

        # Adjuster gets a baseline defense score based on its confidence
        adjuster_defense = adj.confidence * 5.0

        critical_vulns = [
            v for v in report.vulnerabilities
            if v.severity == VulnerabilitySeverity.CRITICAL
        ]
        high_vulns = [
            v for v in report.vulnerabilities
            if v.severity == VulnerabilitySeverity.HIGH
        ]

        # Auto-override rules (deterministic — no LLM judgment needed)
        override = False
        if len(critical_vulns) >= self.critical_threshold:
            override = True
            reasoning = (
                f"CRITICAL vulnerability found: {critical_vulns[0].description}. "
                f"Logical impossibilities cannot be adjudicated — must investigate."
            )
        elif len(high_vulns) >= self.high_threshold:
            override = True
            reasoning = (
                f"{len(high_vulns)} HIGH-severity vulnerabilities found. "
                f"Combined attack score {total_attack_score:.1f} exceeds "
                f"adjuster defense {adjuster_defense:.1f}."
            )
        elif total_attack_score > adjuster_defense * 1.5:
            override = True
            reasoning = (
                f"Adversary score {total_attack_score:.1f} exceeds 1.5x "
                f"adjuster defense {adjuster_defense:.1f}."
            )
        else:
            reasoning = (
                f"Adversary raised {len(report.vulnerabilities)} issues but total "
                f"attack score {total_attack_score:.1f} does not overcome "
                f"adjuster confidence {adj.confidence:.0%} "
                f"(defense {adjuster_defense:.1f}). Upholding original decision."
            )

        upholds_original = not override

        if override:
            final_decision = report.recommended_override or ClaimDecision.FLAG
        else:
            final_decision = adj.decision

        post_mortem_required = (
            override and self.post_mortem_on_override
        ) or bool(critical_vulns)

        priority = "low"
        if critical_vulns:
            priority = "critical"
        elif len(high_vulns) >= 2:
            priority = "high"
        elif high_vulns:
            priority = "medium"

        return ArbitrationResult(
            adjudication_id=adj.adjudication_id,
            adversarial_report_id=report.report_id,
            document_id=adj.document_id,
            upholds_original=upholds_original,
            final_decision=final_decision,
            reasoning=reasoning,
            post_mortem_required=post_mortem_required,
            post_mortem_priority=priority,
        )

    # ------------------------------------------------------------------
    # LLM integration point
    # ------------------------------------------------------------------

    def _arbitrate_llm(self, adj, report) -> ArbitrationResult:
        """
        Production path: calls a high-capacity LLM with full context.

        The system prompt instructs the model to:
        1. Read the full adjudication reasoning chain
        2. Read each vulnerability and its attack argument
        3. Decide which side is more credible
        4. Be conservative: when a CRITICAL vulnerability exists, always investigate
        """
        raise NotImplementedError("Pass llm_client=None for deterministic mode.")
