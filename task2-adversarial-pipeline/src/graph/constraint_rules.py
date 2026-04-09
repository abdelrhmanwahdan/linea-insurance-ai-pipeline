"""
Built-in Constraint Rules
==========================
The initial set of logical impossibility and clinical consistency rules.

These rules are the "seed knowledge" that the graph starts with.
The self-healing loop ADDS to these rules over time — it never replaces them.

Each rule:
1. Is a dataclass with a Cypher query and metadata
2. Can be serialized to a Neo4j ConstraintRule node
3. Is runnable against the in-memory mock for testing

Rule categories:
- AGE: Patient age consistency
- DRUG: Clinical drug dosage limits
- TEMPORAL: Date and policy-period consistency
- FINANCIAL: Procedure cost ranges
- POLICY: Policy version consistency
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class BuiltinRule:
    """
    A built-in constraint rule with both a Cypher query (for Neo4j)
    and a Python predicate (for in-memory validation in tests).
    """
    rule_id: str
    name: str
    description: str
    category: str
    severity: str                    # critical, high, medium, low
    cypher_query: str
    python_check: Callable[[Dict[str, Any]], Optional[str]]
    # Returns None if check passes, or a violation string if it fails


# ---------------------------------------------------------------------------
# Age rules
# ---------------------------------------------------------------------------

def _check_age_impossibility(doc: Dict[str, Any]) -> Optional[str]:
    from datetime import date as dt
    dob = doc.get("patient_dob")
    claim_date = doc.get("claim_date")
    if dob and claim_date:
        age = (claim_date - dob).days / 365.25
        if age < 0:
            return f"IMPOSSIBLE: Patient born after claim date (age={age:.1f} years)"
        if age > 130:
            return f"IMPOSSIBLE: Patient age {age:.1f} exceeds biological maximum"
    return None


RULE_AGE_IMPOSSIBILITY = BuiltinRule(
    rule_id="AGE_IMPOSSIBILITY",
    name="Patient Age Impossibility",
    description="Detects patients born after their claim date or with age > 130 years",
    category="AGE",
    severity="critical",
    cypher_query="""
MATCH (p:Patient)-[:FILED_CLAIM]->(c:Claim)
WHERE duration.between(date(p.dob), date(c.date)).years < 0
   OR duration.between(date(p.dob), date(c.date)).years > 130
RETURN p.id AS patient_id, c.id AS claim_id,
       duration.between(date(p.dob), date(c.date)).years AS age_years,
       'IMPOSSIBLE: Patient age at claim date is invalid' AS violation
""",
    python_check=_check_age_impossibility,
)


# ---------------------------------------------------------------------------
# Drug rules
# ---------------------------------------------------------------------------

def _check_drug_dosage(doc: Dict[str, Any]) -> Optional[str]:
    for drug in doc.get("drugs", []):
        prescribed = drug.get("prescribed_dose_mg", 0)
        max_dose = drug.get("max_daily_dose_mg", float("inf"))
        if max_dose and prescribed > max_dose * 1.5:
            return (
                f"WARNING: {drug.get('name')} prescribed at {prescribed}mg "
                f"({prescribed/max_dose:.1f}x max daily dose of {max_dose}mg)"
            )
    return None


RULE_DRUG_DOSAGE = BuiltinRule(
    rule_id="DRUG_DOSAGE_EXCEEDS_LIMIT",
    name="Drug Dosage Exceeds Clinical Maximum",
    description="Detects prescriptions exceeding 150% of the maximum daily dose",
    category="DRUG",
    severity="high",
    cypher_query="""
MATCH (c:Claim)-[:INCLUDES_DRUG]->(d:Drug)
WHERE c.dosage_mg > d.max_daily_dose_mg * 1.5
RETURN c.id AS claim_id, d.name AS drug_name,
       c.dosage_mg AS prescribed_mg,
       d.max_daily_dose_mg AS max_daily_mg,
       toFloat(c.dosage_mg) / d.max_daily_dose_mg AS ratio,
       'WARNING: Dosage exceeds clinical maximum' AS violation
""",
    python_check=_check_drug_dosage,
)


def _check_drug_interaction(doc: Dict[str, Any]) -> Optional[str]:
    drug_names = {d.get("name", "").lower() for d in doc.get("drugs", [])}
    known_pairs = {("warfarin", "aspirin"), ("warfarin", "ibuprofen")}
    for a, b in known_pairs:
        if a in drug_names and b in drug_names:
            return f"WARNING: Contraindicated drug combination: {a} + {b}"
    return None


RULE_DRUG_INTERACTION = BuiltinRule(
    rule_id="DRUG_CONTRAINDICATION",
    name="Contraindicated Drug Combination",
    description="Detects claims that include drugs with known contraindications",
    category="DRUG",
    severity="high",
    cypher_query="""
MATCH (c:Claim)-[:INCLUDES_DRUG]->(d1:Drug)-[:CONTRAINDICATED_WITH]->(d2:Drug)
WHERE (c)-[:INCLUDES_DRUG]->(d2)
RETURN c.id AS claim_id, d1.name AS drug_a, d2.name AS drug_b,
       'WARNING: Contraindicated drug combination' AS violation
""",
    python_check=_check_drug_interaction,
)


# ---------------------------------------------------------------------------
# Temporal rules
# ---------------------------------------------------------------------------

def _check_temporal_conflict(doc: Dict[str, Any]) -> Optional[str]:
    claim_date = doc.get("claim_date")
    eff = doc.get("policy_effective_date")
    exp = doc.get("policy_expiry_date")
    if claim_date and eff and claim_date < eff:
        return f"IMPOSSIBLE: Claim date {claim_date} before policy effective {eff}"
    if claim_date and exp and claim_date > exp:
        return f"IMPOSSIBLE: Claim date {claim_date} after policy expiry {exp}"
    return None


RULE_TEMPORAL_CONFLICT = BuiltinRule(
    rule_id="TEMPORAL_CONFLICT",
    name="Claim Date Outside Policy Period",
    description="Detects claim dates that fall outside the policy's effective period",
    category="TEMPORAL",
    severity="critical",
    cypher_query="""
MATCH (c:Claim)-[:REFERENCES_POLICY]->(pol:Policy)
WHERE date(c.date) < date(pol.effective_date)
   OR date(c.date) > date(pol.expiry_date)
RETURN c.id AS claim_id, pol.id AS policy_id,
       c.date AS claim_date, pol.effective_date AS eff, pol.expiry_date AS exp,
       'IMPOSSIBLE: Claim date outside policy period' AS violation
""",
    python_check=_check_temporal_conflict,
)


# ---------------------------------------------------------------------------
# Policy version rules
# ---------------------------------------------------------------------------

def _check_policy_version_mismatch(doc: Dict[str, Any]) -> Optional[str]:
    doc_version = doc.get("extracted_policy_version")
    rag_version = doc.get("rag_policy_version")
    if doc_version and rag_version and doc_version != rag_version:
        return (
            f"MISMATCH: Document references policy '{doc_version}' "
            f"but RAG retrieved '{rag_version}'"
        )
    return None


RULE_POLICY_VERSION_MISMATCH = BuiltinRule(
    rule_id="POLICY_VERSION_MISMATCH",
    name="Policy Version Mismatch",
    description="Detects when OCR-extracted policy version differs from RAG-retrieved version",
    category="POLICY",
    severity="high",
    cypher_query="""
MATCH (c:Claim)-[:REFERENCES_POLICY]->(pol:Policy)
WHERE c.extracted_policy_version IS NOT NULL
  AND c.extracted_policy_version <> pol.version
RETURN c.id AS claim_id, pol.id AS policy_id,
       c.extracted_policy_version AS doc_version, pol.version AS db_version,
       'MISMATCH: Extracted policy version differs from retrieved version' AS violation
""",
    python_check=_check_policy_version_mismatch,
)


# ---------------------------------------------------------------------------
# Financial rules
# ---------------------------------------------------------------------------

def _check_procedure_cost_anomaly(doc: Dict[str, Any]) -> Optional[str]:
    amount = doc.get("claim_amount", 0)
    for code, (min_cost, max_cost) in doc.get("procedure_cost_ranges", {}).items():
        if amount > max_cost * 10:
            return (
                f"ANOMALY: Claim amount {amount} is {amount/max_cost:.0f}x typical "
                f"maximum {max_cost} for procedure {code}"
            )
    return None


RULE_PROCEDURE_COST_ANOMALY = BuiltinRule(
    rule_id="PROCEDURE_COST_ANOMALY",
    name="Procedure Cost Anomaly",
    description="Detects claim amounts exceeding 10x the typical maximum for the procedure",
    category="FINANCIAL",
    severity="high",
    cypher_query="""
MATCH (c:Claim)-[:FOR_PROCEDURE]->(proc:Procedure)
WHERE c.amount > proc.typical_cost_range_max * 10
RETURN c.id AS claim_id, proc.code AS procedure_code,
       c.amount AS claimed_amount, proc.typical_cost_range_max AS typical_max,
       toFloat(c.amount) / proc.typical_cost_range_max AS ratio,
       'ANOMALY: Claim amount far exceeds typical cost range' AS violation
""",
    python_check=_check_procedure_cost_anomaly,
)


# ---------------------------------------------------------------------------
# Rule registry
# ---------------------------------------------------------------------------

BUILTIN_RULES: List[BuiltinRule] = [
    RULE_AGE_IMPOSSIBILITY,
    RULE_DRUG_DOSAGE,
    RULE_DRUG_INTERACTION,
    RULE_TEMPORAL_CONFLICT,
    RULE_POLICY_VERSION_MISMATCH,
    RULE_PROCEDURE_COST_ANOMALY,
]

RULES_BY_ID: Dict[str, BuiltinRule] = {r.rule_id: r for r in BUILTIN_RULES}
