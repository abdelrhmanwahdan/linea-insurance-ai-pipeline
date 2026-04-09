"""
Tests for the Knowledge Graph Validator
========================================
Tests that the GraphValidator correctly detects all five categories of
logical impossibilities using the built-in Python predicates (no Neo4j required).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from src.agents.schemas import VulnerabilitySeverity
from src.graph.constraint_rules import (
    BUILTIN_RULES,
    RULE_AGE_IMPOSSIBILITY,
    RULE_DRUG_DOSAGE,
    RULE_TEMPORAL_CONFLICT,
    RULE_PROCEDURE_COST_ANOMALY,
    RULE_POLICY_VERSION_MISMATCH,
)
from src.graph.graph_validator import GraphValidator
from src.graph.knowledge_graph import KnowledgeGraph

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def kg() -> KnowledgeGraph:
    """In-memory KG (mock mode, no Neo4j required)."""
    graph = KnowledgeGraph()
    graph.seed_clinical_data()
    return graph


@pytest.fixture
def validator(kg) -> GraphValidator:
    return GraphValidator(kg=kg)


@pytest.fixture
def impossible_claims():
    with open(FIXTURE_DIR / "impossible_claims.json") as f:
        return json.load(f)


def _strip_comments(obj):
    if isinstance(obj, dict):
        return {k: v for k, v in obj.items() if not k.startswith("_")}
    return obj


def _make_doc(**kwargs) -> dict:
    """Build a minimal valid document dict."""
    base = {
        "document_id": "test-doc",
        "claim_id": "test-claim",
        "patient_dob": date(1985, 1, 1),
        "claim_date": date(2024, 1, 1),
        "claim_amount": 500.0,
        "drugs": [],
        "procedure_codes": [],
        "procedure_cost_ranges": {},
        "extracted_policy_version": "POL-2020-STD",
        "rag_policy_version": "POL-2020-STD",
        "policy_effective_date": date(2020, 1, 1),
        "policy_expiry_date": date(2030, 12, 31),
        "tokens": [],
    }
    base.update(kwargs)
    return base


# ---------------------------------------------------------------------------
# Age impossibility tests
# ---------------------------------------------------------------------------

class TestAgeImpossibility:
    def test_born_after_claim_date_is_critical(self, validator):
        doc = _make_doc(
            patient_dob=date(2026, 3, 15),  # born in the future
            claim_date=date(2024, 1, 10),
        )
        conflicts = validator.validate_document(doc)
        age_conflicts = [c for c in conflicts if c.constraint_violated == "AGE_IMPOSSIBILITY"]
        assert len(age_conflicts) == 1
        assert age_conflicts[0].constraint_severity == VulnerabilitySeverity.CRITICAL

    def test_age_over_130_detected(self, validator):
        doc = _make_doc(
            patient_dob=date(1870, 1, 1),   # age ~154 years
            claim_date=date(2024, 1, 10),
        )
        conflicts = validator.validate_document(doc)
        age_conflicts = [c for c in conflicts if c.constraint_violated == "AGE_IMPOSSIBILITY"]
        assert len(age_conflicts) == 1

    def test_normal_age_passes(self, validator):
        doc = _make_doc(
            patient_dob=date(1985, 6, 15),
            claim_date=date(2024, 3, 1),
        )
        conflicts = validator.validate_document(doc)
        age_conflicts = [c for c in conflicts if c.constraint_violated == "AGE_IMPOSSIBILITY"]
        assert len(age_conflicts) == 0

    def test_fixture_born_after_claim_date(self, validator, impossible_claims):
        """The first fixture case (born after claim date) should trigger age impossibility."""
        raw = impossible_claims[0]
        doc = {k: v for k, v in raw.items() if not k.startswith("_")}
        doc["patient_dob"] = date.fromisoformat(doc["patient_dob"])
        doc["claim_date"] = date.fromisoformat(doc["claim_date"])
        doc["policy_effective_date"] = date.fromisoformat(doc["policy_effective_date"])
        doc["policy_expiry_date"] = date.fromisoformat(doc["policy_expiry_date"])

        conflicts = validator.validate_document(doc)
        age_conflicts = [c for c in conflicts if c.constraint_violated == "AGE_IMPOSSIBILITY"]
        assert len(age_conflicts) >= 1


# ---------------------------------------------------------------------------
# Drug dosage tests
# ---------------------------------------------------------------------------

class TestDrugDosage:
    def test_10x_overdose_detected(self, validator):
        doc = _make_doc(drugs=[
            {"name": "Amoxicillin", "prescribed_dose_mg": 30000, "max_daily_dose_mg": 3000}
        ])
        conflicts = validator.validate_document(doc)
        drug_conflicts = [c for c in conflicts if c.constraint_violated == "DRUG_DOSAGE_EXCEEDS_LIMIT"]
        assert len(drug_conflicts) == 1

    def test_1_4x_overdose_passes_rule(self, validator):
        """1.4x is below the 1.5x threshold — should not trigger."""
        doc = _make_doc(drugs=[
            {"name": "Amoxicillin", "prescribed_dose_mg": 4200, "max_daily_dose_mg": 3000}
        ])
        conflicts = validator.validate_document(doc)
        drug_conflicts = [c for c in conflicts if c.constraint_violated == "DRUG_DOSAGE_EXCEEDS_LIMIT"]
        assert len(drug_conflicts) == 0

    def test_exactly_150_percent_triggers_rule(self, validator):
        """1.51x should trigger; 1.49x should not."""
        doc_over = _make_doc(drugs=[
            {"name": "Ibuprofen", "prescribed_dose_mg": 4833, "max_daily_dose_mg": 3200}
        ])
        conflicts = validator.validate_document(doc_over)
        drug_conflicts = [c for c in conflicts if c.constraint_violated == "DRUG_DOSAGE_EXCEEDS_LIMIT"]
        assert len(drug_conflicts) == 1

    def test_fixture_10x_amoxicillin(self, validator, impossible_claims):
        """Second fixture (30000mg Amoxicillin) should trigger dosage rule."""
        raw = impossible_claims[1]
        doc = {k: v for k, v in raw.items() if not k.startswith("_")}
        doc["patient_dob"] = date.fromisoformat(doc["patient_dob"])
        doc["claim_date"] = date.fromisoformat(doc["claim_date"])
        doc["policy_effective_date"] = date.fromisoformat(doc["policy_effective_date"])
        doc["policy_expiry_date"] = date.fromisoformat(doc["policy_expiry_date"])

        conflicts = validator.validate_document(doc)
        drug_conflicts = [c for c in conflicts if c.constraint_violated == "DRUG_DOSAGE_EXCEEDS_LIMIT"]
        assert len(drug_conflicts) >= 1


# ---------------------------------------------------------------------------
# Temporal conflict tests
# ---------------------------------------------------------------------------

class TestTemporalConflict:
    def test_claim_before_policy_effective(self, validator):
        doc = _make_doc(
            claim_date=date(2018, 6, 1),
            policy_effective_date=date(2020, 1, 1),
            policy_expiry_date=date(2030, 12, 31),
        )
        conflicts = validator.validate_document(doc)
        temporal = [c for c in conflicts if c.constraint_violated == "TEMPORAL_CONFLICT"]
        assert len(temporal) == 1

    def test_claim_after_policy_expiry(self, validator):
        doc = _make_doc(
            claim_date=date(2024, 6, 15),
            policy_effective_date=date(2015, 1, 1),
            policy_expiry_date=date(2019, 12, 31),
        )
        conflicts = validator.validate_document(doc)
        temporal = [c for c in conflicts if c.constraint_violated == "TEMPORAL_CONFLICT"]
        assert len(temporal) == 1

    def test_valid_claim_within_period(self, validator):
        doc = _make_doc(
            claim_date=date(2024, 3, 1),
            policy_effective_date=date(2020, 1, 1),
            policy_expiry_date=date(2030, 12, 31),
        )
        conflicts = validator.validate_document(doc)
        temporal = [c for c in conflicts if c.constraint_violated == "TEMPORAL_CONFLICT"]
        assert len(temporal) == 0

    def test_fixture_expired_policy(self, validator, impossible_claims):
        """Third fixture (policy expired 2019, claim in 2024)."""
        raw = impossible_claims[2]
        doc = {k: v for k, v in raw.items() if not k.startswith("_")}
        doc["patient_dob"] = date.fromisoformat(doc["patient_dob"])
        doc["claim_date"] = date.fromisoformat(doc["claim_date"])
        doc["policy_effective_date"] = date.fromisoformat(doc["policy_effective_date"])
        doc["policy_expiry_date"] = date.fromisoformat(doc["policy_expiry_date"])

        conflicts = validator.validate_document(doc)
        temporal = [c for c in conflicts if c.constraint_violated == "TEMPORAL_CONFLICT"]
        assert len(temporal) >= 1


# ---------------------------------------------------------------------------
# Financial anomaly tests
# ---------------------------------------------------------------------------

class TestFinancialAnomaly:
    def test_50x_typical_max_detected(self, validator):
        doc = _make_doc(
            claim_amount=90000.0,
            procedure_cost_ranges={"99213": (80, 250)},
        )
        conflicts = validator.validate_document(doc)
        financial = [c for c in conflicts if c.constraint_violated == "PROCEDURE_COST_ANOMALY"]
        assert len(financial) == 1

    def test_normal_amount_passes(self, validator):
        doc = _make_doc(
            claim_amount=180.0,
            procedure_cost_ranges={"99213": (80, 250)},
        )
        conflicts = validator.validate_document(doc)
        financial = [c for c in conflicts if c.constraint_violated == "PROCEDURE_COST_ANOMALY"]
        assert len(financial) == 0

    def test_exactly_10x_triggers(self, validator):
        doc = _make_doc(
            claim_amount=2501.0,
            procedure_cost_ranges={"99213": (80, 250)},
        )
        conflicts = validator.validate_document(doc)
        financial = [c for c in conflicts if c.constraint_violated == "PROCEDURE_COST_ANOMALY"]
        assert len(financial) == 1


# ---------------------------------------------------------------------------
# Policy version mismatch tests
# ---------------------------------------------------------------------------

class TestPolicyVersionMismatch:
    def test_version_mismatch_detected(self, validator):
        doc = _make_doc(
            extracted_policy_version="POL-2018-DENTAL-RIDER",
            rag_policy_version="POL-2025-STANDARD",
        )
        conflicts = validator.validate_document(doc)
        version = [c for c in conflicts if c.constraint_violated == "POLICY_VERSION_MISMATCH"]
        assert len(version) == 1

    def test_matching_versions_pass(self, validator):
        doc = _make_doc(
            extracted_policy_version="POL-2020-STD",
            rag_policy_version="POL-2020-STD",
        )
        conflicts = validator.validate_document(doc)
        version = [c for c in conflicts if c.constraint_violated == "POLICY_VERSION_MISMATCH"]
        assert len(version) == 0


# ---------------------------------------------------------------------------
# Conflict severity ordering
# ---------------------------------------------------------------------------

class TestConflictSeverityOrdering:
    def test_critical_conflicts_come_first(self, validator):
        """Conflicts must be sorted CRITICAL → HIGH → MEDIUM → LOW."""
        doc = _make_doc(
            patient_dob=date(2026, 1, 1),         # age impossibility → CRITICAL
            claim_amount=90000.0,                   # financial → HIGH
            procedure_cost_ranges={"99213": (80, 250)},
            drugs=[{"name": "Amoxicillin", "prescribed_dose_mg": 10000, "max_daily_dose_mg": 3000}],
        )
        conflicts = validator.validate_document(doc)
        assert len(conflicts) >= 2
        assert conflicts[0].constraint_severity == VulnerabilitySeverity.CRITICAL
