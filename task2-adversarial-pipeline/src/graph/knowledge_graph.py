"""
Knowledge Graph — Neo4j Interface
===================================
CRUD operations for the insurance claim knowledge graph.

Production: connects to a live Neo4j instance via the official Python driver.
Testing/Scaffold: falls back to an in-memory mock when Neo4j is unavailable.

The graph schema (see neo4j/init_schema.cypher) contains:
  - Core domain nodes: Patient, Policy, Claim, Drug, Procedure, Diagnosis
  - Constraint nodes: ConstraintRule (these grow via the self-healing loop)

This module is the only place in the codebase that speaks Cypher directly.
All other modules interact with the graph through this interface.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional


class GraphNode(dict):
    """A dictionary-backed graph node for mock mode."""
    pass


class KnowledgeGraph:
    """
    Interface to the Neo4j knowledge graph.

    Automatically uses mock mode when neo4j driver is not installed or
    Neo4j is not reachable.

    Parameters
    ----------
    uri      : Neo4j bolt URI (e.g., "bolt://localhost:7687")
    user     : Neo4j username
    password : Neo4j password
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "password",
    ) -> None:
        self._driver = None
        self._mock_db: Dict[str, List[Dict]] = {
            "patients": [],
            "policies": [],
            "claims": [],
            "drugs": [],
            "procedures": [],
            "diagnoses": [],
            "constraints": [],
        }
        self._mock_mode = True

        try:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(uri, auth=(user, password))
            self._driver.verify_connectivity()
            self._mock_mode = False
        except Exception:
            pass  # Fall through to mock mode

    @property
    def is_mock(self) -> bool:
        return self._mock_mode

    def close(self) -> None:
        if self._driver:
            self._driver.close()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def upsert_patient(self, patient: Dict[str, Any]) -> None:
        """Create or update a Patient node."""
        if self._mock_mode:
            self._mock_upsert("patients", "id", patient)
            return
        with self._driver.session() as sess:
            sess.run(
                """
                MERGE (p:Patient {id: $id})
                SET p.name = $name,
                    p.dob = $dob,
                    p.gender = $gender
                """,
                **patient,
            )

    def upsert_policy(self, policy: Dict[str, Any]) -> None:
        """Create or update a Policy node."""
        if self._mock_mode:
            self._mock_upsert("policies", "id", policy)
            return
        with self._driver.session() as sess:
            sess.run(
                """
                MERGE (pol:Policy {id: $id})
                SET pol.version = $version,
                    pol.type = $type,
                    pol.effective_date = $effective_date,
                    pol.expiry_date = $expiry_date,
                    pol.rider_codes = $rider_codes
                """,
                **policy,
            )

    def upsert_claim(self, claim: Dict[str, Any]) -> None:
        """Create or update a Claim node and link it to patient and policy."""
        if self._mock_mode:
            self._mock_upsert("claims", "id", claim)
            return
        with self._driver.session() as sess:
            sess.run(
                """
                MERGE (c:Claim {id: $id})
                SET c.date = $date,
                    c.amount = $amount,
                    c.procedure_codes = $procedure_codes,
                    c.dosage_mg = $dosage_mg,
                    c.extracted_policy_version = $extracted_policy_version
                WITH c
                MATCH (p:Patient {id: $patient_id})
                MERGE (p)-[:FILED_CLAIM]->(c)
                WITH c
                MATCH (pol:Policy {id: $policy_id})
                MERGE (c)-[:REFERENCES_POLICY]->(pol)
                """,
                **claim,
            )

    def upsert_drug(self, drug: Dict[str, Any]) -> None:
        """Create or update a Drug node."""
        if self._mock_mode:
            self._mock_upsert("drugs", "name", drug)
            return
        with self._driver.session() as sess:
            sess.run(
                """
                MERGE (d:Drug {name: $name})
                SET d.max_daily_dose_mg = $max_daily_dose_mg,
                    d.drug_class = $drug_class,
                    d.contraindications = $contraindications
                """,
                **drug,
            )

    def upsert_procedure(self, procedure: Dict[str, Any]) -> None:
        """Create or update a Procedure node with cost range."""
        if self._mock_mode:
            self._mock_upsert("procedures", "code", procedure)
            return
        with self._driver.session() as sess:
            sess.run(
                """
                MERGE (proc:Procedure {code: $code})
                SET proc.name = $name,
                    proc.typical_cost_range_min = $typical_cost_range_min,
                    proc.typical_cost_range_max = $typical_cost_range_max
                """,
                **procedure,
            )

    def add_constraint_rule(self, rule: Dict[str, Any]) -> None:
        """
        Persist a new ConstraintRule node to the graph.

        This is called by the self-healing loop after a Post-Mortem generates
        a new Cypher constraint.  The rule will be run against ALL future claims.
        """
        if self._mock_mode:
            self._mock_upsert("constraints", "id", rule)
            return
        with self._driver.session() as sess:
            sess.run(
                """
                MERGE (r:ConstraintRule {id: $id})
                SET r.cypher_query = $cypher_query,
                    r.description = $description,
                    r.constraint_type = $constraint_type,
                    r.created_by = $created_by,
                    r.created_at = $created_at,
                    r.severity = $severity
                """,
                **rule,
            )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_constraint_rules(self) -> List[Dict[str, Any]]:
        """Return all active constraint rules."""
        if self._mock_mode:
            return list(self._mock_db["constraints"])
        with self._driver.session() as sess:
            result = sess.run("MATCH (r:ConstraintRule) RETURN r")
            return [record["r"] for record in result]

    def get_drug(self, name: str) -> Optional[Dict[str, Any]]:
        """Look up a drug by name."""
        if self._mock_mode:
            return next(
                (d for d in self._mock_db["drugs"]
                 if d["name"].lower() == name.lower()), None
            )
        with self._driver.session() as sess:
            result = sess.run(
                "MATCH (d:Drug {name: $name}) RETURN d LIMIT 1", name=name
            )
            record = result.single()
            return dict(record["d"]) if record else None

    def get_procedure(self, code: str) -> Optional[Dict[str, Any]]:
        """Look up a procedure by code."""
        if self._mock_mode:
            return next(
                (p for p in self._mock_db["procedures"]
                 if p["code"] == code), None
            )
        with self._driver.session() as sess:
            result = sess.run(
                "MATCH (p:Procedure {code: $code}) RETURN p LIMIT 1", code=code
            )
            record = result.single()
            return dict(record["p"]) if record else None

    def get_patient(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """Look up a patient by ID."""
        if self._mock_mode:
            return next(
                (p for p in self._mock_db["patients"] if p["id"] == patient_id), None
            )
        with self._driver.session() as sess:
            result = sess.run(
                "MATCH (p:Patient {id: $id}) RETURN p LIMIT 1", id=patient_id
            )
            record = result.single()
            return dict(record["p"]) if record else None

    def run_constraint(self, cypher_query: str) -> List[Dict[str, Any]]:
        """
        Execute an arbitrary constraint query and return violations.

        This is used by the GraphValidator to run both built-in and
        dynamically-added constraint rules.
        """
        if self._mock_mode:
            return []  # Mock: no violations by default (tests inject data directly)
        with self._driver.session() as sess:
            result = sess.run(cypher_query)
            return [dict(record) for record in result]

    def seed_clinical_data(self) -> None:
        """
        Seed the graph with baseline clinical reference data.
        In production this runs once during initialization.
        """
        drugs = [
            {"name": "Amoxicillin", "max_daily_dose_mg": 3000, "drug_class": "antibiotic", "contraindications": []},
            {"name": "Ibuprofen", "max_daily_dose_mg": 3200, "drug_class": "nsaid", "contraindications": []},
            {"name": "Metformin", "max_daily_dose_mg": 2550, "drug_class": "antidiabetic", "contraindications": []},
            {"name": "Atorvastatin", "max_daily_dose_mg": 80, "drug_class": "statin", "contraindications": []},
            {"name": "Warfarin", "max_daily_dose_mg": 10, "drug_class": "anticoagulant", "contraindications": ["aspirin"]},
        ]
        procedures = [
            {"code": "D2740", "name": "Crown - porcelain/ceramic", "typical_cost_range_min": 800, "typical_cost_range_max": 1800},
            {"code": "D3330", "name": "Root canal - molar", "typical_cost_range_min": 700, "typical_cost_range_max": 1500},
            {"code": "D7210", "name": "Surgical tooth extraction", "typical_cost_range_min": 225, "typical_cost_range_max": 600},
            {"code": "99213", "name": "Office visit - established patient", "typical_cost_range_min": 80, "typical_cost_range_max": 250},
            {"code": "99214", "name": "Office visit - complex", "typical_cost_range_min": 150, "typical_cost_range_max": 400},
        ]
        for drug in drugs:
            self.upsert_drug(drug)
        for proc in procedures:
            self.upsert_procedure(proc)

    # ------------------------------------------------------------------
    # Mock helpers
    # ------------------------------------------------------------------

    def _mock_upsert(self, collection: str, key_field: str, item: Dict) -> None:
        existing = next(
            (i for i in self._mock_db[collection]
             if i.get(key_field) == item.get(key_field)), None
        )
        if existing:
            existing.update(item)
        else:
            self._mock_db[collection].append(dict(item))
