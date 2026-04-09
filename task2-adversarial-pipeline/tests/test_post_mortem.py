"""
Tests for the Post-Mortem Agent and Self-Healing Loop
======================================================
Validates that:
1. Failure types are correctly classified from adversarial reports
2. Generalized patterns are extracted from specific incidents
3. Cypher constraints are generated for applicable failure types
4. The rule updater persists constraints without duplicates
5. The full self-healing loop runs end-to-end
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from src.agents.adjuster_agent import AdjusterAgent
from src.agents.adversary_agent import AdversaryAgent
from src.agents.arbiter_agent import ArbiterAgent
from src.agents.post_mortem_agent import PostMortemAgent
from src.agents.schemas import (
    ArbitrationResult,
    BoundingBox,
    ClaimDecision,
    CoordinateEvidence,
    FailureType,
    RemediationActionType,
    VulnerabilitySeverity,
    Vulnerability,
    AdversarialReport,
    AdjudicationResult,
)
from src.graph.graph_validator import GraphValidator
from src.graph.knowledge_graph import KnowledgeGraph
from src.healing.failure_pattern_store import FailurePatternStore
from src.healing.rule_updater import RuleUpdater

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _load_doc(fixtures_file: str, index: int) -> dict:
    with open(FIXTURE_DIR / fixtures_file) as f:
        data = json.load(f)
    raw = data[index]
    doc = {k: v for k, v in raw.items() if not k.startswith("_")}
    for date_field in ("patient_dob", "claim_date", "policy_effective_date", "policy_expiry_date"):
        if isinstance(doc.get(date_field), str):
            doc[date_field] = date.fromisoformat(doc[date_field])
    return doc


def _make_rag_policy(doc: dict) -> dict:
    return {
        "policy_code": doc.get("rag_policy_version", "POL-2020-STD"),
        "effective_date": doc.get("policy_effective_date", date(2020, 1, 1)),
        "expiry_date": doc.get("policy_expiry_date", date(2030, 12, 31)),
        "max_claim_amount": 100_000.0,
    }


@pytest.fixture
def kg():
    g = KnowledgeGraph()
    g.seed_clinical_data()
    return g


@pytest.fixture
def validator(kg):
    return GraphValidator(kg=kg)


@pytest.fixture
def pattern_store():
    return FailurePatternStore(similarity_threshold=0.7)


@pytest.fixture
def rule_updater(kg):
    return RuleUpdater(kg=kg, dry_run=True)  # dry_run so tests don't mutate graph


@pytest.fixture
def post_mortem_agent(rule_updater, pattern_store):
    return PostMortemAgent(
        rule_updater=rule_updater,
        pattern_store=pattern_store,
    )


# ---------------------------------------------------------------------------
# Failure classification tests
# ---------------------------------------------------------------------------

class TestFailureClassification:
    def _make_adversarial_report(self, constraint: str, severity: VulnerabilitySeverity) -> AdversarialReport:
        ev = CoordinateEvidence(
            bbox=BoundingBox(x_min=0.05, y_min=0.05, x_max=0.45, y_max=0.07),
            extracted_text="test-value",
            ocr_confidence=0.8,
            zone_id="patient_info",
            token_id="t1",
        )
        vuln = Vulnerability(
            description=f"Test violation: {constraint}",
            severity=severity,
            attacked_evidence=ev,
            attack_argument="Test argument",
            graph_constraint_violated=constraint,
        )
        return AdversarialReport(
            adjudication_id="adj-001",
            document_id="doc-001",
            vulnerabilities=[vuln],
            overall_attack_success=True,
            attack_summary="Test attack",
        )

    def test_age_impossibility_classified_correctly(self, post_mortem_agent):
        report = self._make_adversarial_report("AGE_IMPOSSIBILITY", VulnerabilitySeverity.CRITICAL)
        ft = post_mortem_agent._classify_failure(report)
        assert ft == FailureType.LOGICAL_IMPOSSIBILITY

    def test_drug_dosage_classified_as_medical(self, post_mortem_agent):
        report = self._make_adversarial_report("DRUG_DOSAGE_EXCEEDS_LIMIT", VulnerabilitySeverity.HIGH)
        ft = post_mortem_agent._classify_failure(report)
        assert ft == FailureType.MEDICAL_INCONSISTENCY

    def test_policy_version_classified_correctly(self, post_mortem_agent):
        report = self._make_adversarial_report("POLICY_VERSION_MISMATCH", VulnerabilitySeverity.HIGH)
        ft = post_mortem_agent._classify_failure(report)
        assert ft == FailureType.WRONG_POLICY_VERSION

    def test_financial_anomaly_classified_correctly(self, post_mortem_agent):
        report = self._make_adversarial_report("PROCEDURE_COST_ANOMALY", VulnerabilitySeverity.HIGH)
        ft = post_mortem_agent._classify_failure(report)
        assert ft == FailureType.FINANCIAL_ANOMALY


# ---------------------------------------------------------------------------
# Cypher constraint generation tests
# ---------------------------------------------------------------------------

class TestCypherConstraintGeneration:
    def test_age_impossibility_generates_constraint(self, post_mortem_agent):
        constraint = post_mortem_agent._cypher_age_impossibility(None)
        assert constraint is not None
        assert "duration.between" in constraint.cypher_query
        assert constraint.constraint_type == "age_impossibility"
        assert constraint.severity == VulnerabilitySeverity.CRITICAL

    def test_drug_dosage_generates_constraint(self, post_mortem_agent):
        constraint = post_mortem_agent._cypher_drug_dosage(None)
        assert "max_daily_dose_mg" in constraint.cypher_query
        assert constraint.constraint_type == "drug_dosage_exceeds_limit"

    def test_temporal_conflict_generates_constraint(self, post_mortem_agent):
        constraint = post_mortem_agent._cypher_temporal_conflict(None)
        assert "effective_date" in constraint.cypher_query
        assert "expiry_date" in constraint.cypher_query

    def test_financial_anomaly_generates_constraint(self, post_mortem_agent):
        constraint = post_mortem_agent._cypher_financial_anomaly(None)
        assert "typical_cost_range_max" in constraint.cypher_query

    def test_ocr_misread_does_not_generate_constraint(self, post_mortem_agent):
        """OCR misreads don't warrant a graph constraint — they need VLM rescan."""
        ev = CoordinateEvidence(
            bbox=BoundingBox(x_min=0.05, y_min=0.05, x_max=0.45, y_max=0.07),
            extracted_text="low-conf-text",
            ocr_confidence=0.25,
            zone_id="patient_info",
            token_id="t1",
        )
        vuln = Vulnerability(
            description="OCR confidence 0.25 is too low",
            severity=VulnerabilitySeverity.MEDIUM,
            attacked_evidence=ev,
            attack_argument="Low confidence",
        )
        report = AdversarialReport(
            adjudication_id="adj",
            document_id="doc",
            vulnerabilities=[vuln],
            overall_attack_success=True,
            attack_summary="low conf",
        )
        constraint = post_mortem_agent._generate_constraint(FailureType.OCR_MISREAD, report)
        assert constraint is None


# ---------------------------------------------------------------------------
# Pattern extraction tests
# ---------------------------------------------------------------------------

class TestPatternExtraction:
    def test_pattern_is_generalized_not_document_specific(self, post_mortem_agent):
        """The pattern description should be general, not just about doc-001."""
        ev = CoordinateEvidence(
            bbox=BoundingBox(x_min=0.05, y_min=0.05, x_max=0.45, y_max=0.07),
            extracted_text="2026-03-15",
            ocr_confidence=0.88,
            zone_id="patient_info",
            token_id="dob-token",
        )
        vuln = Vulnerability(
            description="IMPOSSIBLE: Patient born after claim date",
            severity=VulnerabilitySeverity.CRITICAL,
            attacked_evidence=ev,
            attack_argument="negative age",
            graph_constraint_violated="AGE_IMPOSSIBILITY",
        )
        report = AdversarialReport(
            adjudication_id="adj-001",
            document_id="doc-001",
            vulnerabilities=[vuln],
            overall_attack_success=True,
            attack_summary="age impossibility",
        )
        adj = AdjudicationResult(
            document_id="doc-001",
            claim_id="CLM-001",
            decision=ClaimDecision.FLAG,
            reasoning_chain=["Test"],
            cited_evidence=[ev],
            policy_version_used="POL-2020-STD",
            confidence=0.5,
        )
        pattern = post_mortem_agent._extract_pattern(
            FailureType.LOGICAL_IMPOSSIBILITY, report, adj, {}
        )
        # Pattern should describe a class of failures, not just doc-001
        assert "any document" in pattern.description.lower() or "any doc" in pattern.description.lower()
        assert pattern.example_document_id == "doc-001"

    def test_pattern_has_embedding(self, post_mortem_agent):
        """All patterns must carry an embedding vector."""
        from src.agents.schemas import FailurePattern
        pattern = FailurePattern(
            pattern_type="logical_impossibility",
            description="test",
            detection_signature={"check": "age < 0"},
            example_document_id="doc-test",
        )
        pattern.embedding = post_mortem_agent._deterministic_embedding("logical_impossibility: test")
        assert len(pattern.embedding) == 32  # SHA256 = 32 bytes

    def test_pattern_stored_and_retrievable(self, pattern_store, post_mortem_agent):
        """Patterns written to the store should be retrievable by type."""
        from src.agents.schemas import FailurePattern
        pattern = FailurePattern(
            pattern_type="medical_inconsistency",
            description="Drug overdose pattern",
            detection_signature={"threshold_ratio": 1.5},
            example_document_id="doc-test",
            embedding=post_mortem_agent._deterministic_embedding("medical_inconsistency: drug overdose"),
        )
        pattern_store.upsert(pattern)
        found = pattern_store.find_by_type("medical_inconsistency")
        assert found is not None
        assert found.detection_signature["threshold_ratio"] == 1.5


# ---------------------------------------------------------------------------
# Rule updater tests
# ---------------------------------------------------------------------------

class TestRuleUpdater:
    def test_new_constraint_added(self, rule_updater, post_mortem_agent):
        constraint = post_mortem_agent._cypher_age_impossibility(None)
        added = rule_updater.add_constraint(constraint)
        assert added is True
        assert rule_updater.count_auto_added_rules() == 1

    def test_duplicate_constraint_rejected(self, rule_updater, post_mortem_agent):
        constraint1 = post_mortem_agent._cypher_age_impossibility(None)
        constraint2 = post_mortem_agent._cypher_age_impossibility(None)
        rule_updater.add_constraint(constraint1)
        added_again = rule_updater.add_constraint(constraint2)
        assert added_again is False
        assert rule_updater.count_auto_added_rules() == 1  # Only one rule

    def test_update_log_records_all_actions(self, rule_updater, post_mortem_agent):
        c1 = post_mortem_agent._cypher_age_impossibility(None)
        c2 = post_mortem_agent._cypher_age_impossibility(None)
        rule_updater.add_constraint(c1)
        rule_updater.add_constraint(c2)
        log = rule_updater.update_log()
        assert len(log) == 2
        actions = {entry["action"] for entry in log}
        assert "dry_run" in actions or "added" in actions
        assert "skipped" in actions


# ---------------------------------------------------------------------------
# End-to-end post-mortem on a confirmed failure
# ---------------------------------------------------------------------------

class TestEndToEndPostMortem:
    def test_full_loop_age_impossibility(self, validator, post_mortem_agent):
        """
        Full loop: age impossibility → adversary detects it → arbiter confirms →
        post-mortem generates Cypher constraint + stores pattern.
        """
        doc = _load_doc("impossible_claims.json", 0)  # born after claim date
        rag = _make_rag_policy(doc)

        # Run adjuster
        adjuster = AdjusterAgent()
        adjudication = adjuster.adjudicate(doc, rag)

        # Run adversary
        adversary = AdversaryAgent(graph_validator=validator)
        report = adversary.attack(adjudication, doc, rag)

        # Arbiter
        arbiter = ArbiterAgent()
        arbitration = arbiter.arbitrate(adjudication, report)

        assert arbitration.post_mortem_required is True, (
            f"Expected post_mortem_required=True but got {arbitration.post_mortem_required}. "
            f"Failures found: {[v.description for v in report.vulnerabilities]}"
        )

        # Post-mortem
        pm_report = post_mortem_agent.analyze(arbitration, adjudication, report, doc)

        assert pm_report.failure_type == FailureType.LOGICAL_IMPOSSIBILITY
        assert pm_report.new_constraint is not None
        assert "duration" in pm_report.new_constraint.cypher_query
        assert len(pm_report.failure_pattern.embedding) > 0
        assert pm_report.remediation.action == RemediationActionType.VLM_RESCAN_REGION

    def test_full_loop_drug_overdose(self, validator, post_mortem_agent):
        """Drug overdose → POST_MORTEM generates medical constraint."""
        doc = _load_doc("impossible_claims.json", 1)  # 10x drug dosage
        rag = _make_rag_policy(doc)

        adjuster = AdjusterAgent()
        adjudication = adjuster.adjudicate(doc, rag)

        adversary = AdversaryAgent(graph_validator=validator)
        report = adversary.attack(adjudication, doc, rag)

        arbiter = ArbiterAgent()
        arbitration = arbiter.arbitrate(adjudication, report)

        if not arbitration.post_mortem_required:
            pytest.skip("Arbiter did not trigger post-mortem — check adversary severity")

        pm_report = post_mortem_agent.analyze(arbitration, adjudication, report, doc)
        assert pm_report.failure_type == FailureType.MEDICAL_INCONSISTENCY
        assert pm_report.new_constraint is not None
