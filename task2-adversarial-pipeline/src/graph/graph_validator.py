"""
Graph Validator
===============
Runs extracted document data through all active Neo4j constraint rules
and returns a list of GraphConflict objects.

The validator is the bridge between the OCR extraction pipeline and the
Knowledge Graph.  It:
1. Runs all built-in Python predicates first (fast, no DB round-trip)
2. Then runs any dynamically-added Cypher rules against Neo4j (if available)
3. Returns conflicts sorted by severity

Conflicts feed into:
- The Adversary Agent (attack vectors)
- The Backpropagation module (targeted VLM re-scan triggers)
"""

from __future__ import annotations

from typing import Any, Dict, List

from src.agents.schemas import BoundingBox, GraphConflict, VulnerabilitySeverity
from src.graph.constraint_rules import BUILTIN_RULES, BuiltinRule
from src.graph.knowledge_graph import KnowledgeGraph


SEVERITY_ORDER = {
    VulnerabilitySeverity.CRITICAL: 0,
    VulnerabilitySeverity.HIGH: 1,
    VulnerabilitySeverity.MEDIUM: 2,
    VulnerabilitySeverity.LOW: 3,
}


class GraphValidator:
    """
    Validates a document against the full constraint rule set.

    Parameters
    ----------
    kg : KnowledgeGraph instance (may be in mock mode)
    """

    def __init__(self, kg: KnowledgeGraph) -> None:
        self._kg = kg

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate_document(self, doc: Dict[str, Any]) -> List[GraphConflict]:
        """
        Run all constraint rules against the document and return violations.

        Parameters
        ----------
        doc : Document data dict with keys:
              document_id, claim_id, patient_dob, claim_date, claim_amount,
              drugs, procedure_cost_ranges, extracted_policy_version, etc.

        Returns
        -------
        List of GraphConflict sorted by severity (CRITICAL first).
        """
        conflicts: List[GraphConflict] = []

        # 1. Run built-in Python predicates (always works, no DB needed)
        for rule in BUILTIN_RULES:
            conflict = self._run_python_rule(rule, doc)
            if conflict:
                conflicts.append(conflict)

        # 2. Run dynamically-added Cypher rules (if Neo4j is available)
        if not self._kg.is_mock:
            dynamic_rules = self._kg.get_constraint_rules()
            for rule_data in dynamic_rules:
                cypher = rule_data.get("cypher_query", "")
                if cypher:
                    violations = self._kg.run_constraint(cypher)
                    for v in violations:
                        if v.get("claim_id") == doc.get("claim_id"):
                            conflict = self._cypher_result_to_conflict(v, rule_data, doc)
                            if conflict:
                                conflicts.append(conflict)

        return sorted(conflicts, key=lambda c: SEVERITY_ORDER[c.constraint_severity])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_python_rule(
        self, rule: BuiltinRule, doc: Dict[str, Any]
    ) -> GraphConflict | None:
        """Run a single Python predicate check. Returns None if no violation."""
        violation = rule.python_check(doc)
        if violation is None:
            return None

        # Identify affected coordinates based on rule category
        affected = self._infer_affected_coordinates(rule.category, doc)
        original_texts = self._infer_original_texts(rule.category, doc)

        return GraphConflict(
            document_id=doc.get("document_id", ""),
            constraint_violated=rule.rule_id,
            violation_description=violation,
            affected_coordinates=affected,
            original_ocr_texts=original_texts,
            constraint_severity=VulnerabilitySeverity(rule.severity),
        )

    @staticmethod
    def _infer_affected_coordinates(
        category: str, doc: Dict[str, Any]
    ) -> List[BoundingBox]:
        """
        Infer which page regions are involved based on rule category.
        In production, tokens carry their bboxes — we look them up by zone.
        """
        # Map category to typical zone Y positions in normalized coordinates
        zone_y_ranges = {
            "AGE": (0.05, 0.12),       # patient_info zone
            "DRUG": (0.65, 0.80),      # treatment zone
            "TEMPORAL": (0.25, 0.40),  # policy_ref zone
            "POLICY": (0.25, 0.40),    # policy_ref zone
            "FINANCIAL": (0.80, 0.92), # cost zone
        }
        y_min, y_max = zone_y_ranges.get(category, (0.0, 0.1))
        return [
            BoundingBox(x_min=0.05, y_min=y_min, x_max=0.95, y_max=y_max)
        ]

    @staticmethod
    def _infer_original_texts(category: str, doc: Dict[str, Any]) -> List[str]:
        """Extract the relevant OCR texts for the affected category."""
        if category == "AGE":
            return [str(doc.get("patient_dob", "")), str(doc.get("claim_date", ""))]
        if category == "DRUG":
            return [
                f"{d.get('name')} {d.get('prescribed_dose_mg')}mg"
                for d in doc.get("drugs", [])[:2]
            ]
        if category in ("TEMPORAL", "POLICY"):
            return [
                str(doc.get("extracted_policy_version", "")),
                str(doc.get("claim_date", "")),
            ]
        if category == "FINANCIAL":
            return [str(doc.get("claim_amount", ""))]
        return []

    @staticmethod
    def _cypher_result_to_conflict(
        result: Dict[str, Any],
        rule_data: Dict[str, Any],
        doc: Dict[str, Any],
    ) -> GraphConflict | None:
        violation = result.get("violation", "")
        if not violation:
            return None
        severity_str = rule_data.get("severity", "medium")
        try:
            severity = VulnerabilitySeverity(severity_str)
        except ValueError:
            severity = VulnerabilitySeverity.MEDIUM

        return GraphConflict(
            document_id=doc.get("document_id", ""),
            constraint_violated=rule_data.get("constraint_type", "UNKNOWN"),
            violation_description=violation,
            affected_coordinates=[
                BoundingBox(x_min=0.0, y_min=0.0, x_max=0.1, y_max=0.05)
            ],
            original_ocr_texts=[violation],
            constraint_severity=severity,
        )
