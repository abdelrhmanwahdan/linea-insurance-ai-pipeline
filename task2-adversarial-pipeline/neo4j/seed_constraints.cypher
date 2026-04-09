// Neo4j Seed Constraints
// Initial medical, temporal, and financial constraint rules.
// These are loaded once at startup and supplemented by auto-generated rules over time.

// ─── MEDICAL CONSTRAINTS ────────────────────────────────────────────────────

MERGE (cr1:ConstraintRule {id: 'AGE_IMPOSSIBILITY'})
ON CREATE SET
  cr1.cypher_query    = 'MATCH (p:Patient)-[:FILED_CLAIM]->(c:Claim) WHERE p.dob IS NOT NULL AND c.date IS NOT NULL WITH p, c, duration.between(date(p.dob), date(c.date)).years AS age WHERE age < 0 OR age > 130 RETURN p.id AS patient_id, c.id AS claim_id, age',
  cr1.description     = 'Patient age at time of claim must be between 0 and 130 years. Negative age indicates OCR date transposition.',
  cr1.constraint_type = 'MEDICAL',
  cr1.created_by      = 'seed',
  cr1.created_at      = datetime(),
  cr1.severity        = 'CRITICAL';

MERGE (cr2:ConstraintRule {id: 'DRUG_DOSAGE_EXCEEDS_MAX'})
ON CREATE SET
  cr2.cypher_query    = 'MATCH (c:Claim)-[:INCLUDES_DRUG]->(d:Drug) WHERE c.dosage_mg IS NOT NULL AND d.max_daily_dose_mg IS NOT NULL AND c.dosage_mg > (d.max_daily_dose_mg * 1.5) RETURN c.id AS claim_id, d.name AS drug_name, c.dosage_mg AS claimed_dose, d.max_daily_dose_mg AS max_dose',
  cr2.description     = 'Claimed drug dosage must not exceed 1.5x the drug maximum daily dose. Higher values suggest OCR error or data entry mistake.',
  cr2.constraint_type = 'MEDICAL',
  cr2.created_by      = 'seed',
  cr2.created_at      = datetime(),
  cr2.severity        = 'HIGH';

MERGE (cr3:ConstraintRule {id: 'DRUG_INTERACTION_CONTRAINDICATED'})
ON CREATE SET
  cr3.cypher_query    = 'MATCH (c:Claim)-[:INCLUDES_DRUG]->(d1:Drug)-[:CONTRAINDICATED_WITH]->(d2:Drug)<-[:INCLUDES_DRUG]-(c) RETURN c.id AS claim_id, d1.name AS drug1, d2.name AS drug2',
  cr3.description     = 'A claim must not include two drugs that are contraindicated with each other.',
  cr3.constraint_type = 'MEDICAL',
  cr3.created_by      = 'seed',
  cr3.created_at      = datetime(),
  cr3.severity        = 'HIGH';

// ─── TEMPORAL CONSTRAINTS ───────────────────────────────────────────────────

MERGE (cr4:ConstraintRule {id: 'TEMPORAL_CONFLICT'})
ON CREATE SET
  cr4.cypher_query    = 'MATCH (c:Claim)-[:REFERENCES_POLICY]->(pol:Policy) WHERE c.date IS NOT NULL AND pol.effective_date IS NOT NULL AND pol.expiry_date IS NOT NULL AND (date(c.claim_date) < date(pol.effective_date) OR date(c.claim_date) > date(pol.expiry_date)) RETURN c.id AS claim_id, pol.id AS policy_id, c.claim_date AS claim_date, pol.effective_date AS effective, pol.expiry_date AS expiry',
  cr4.description     = 'Claim date must fall within the referenced policy effective period.',
  cr4.constraint_type = 'TEMPORAL',
  cr4.created_by      = 'seed',
  cr4.created_at      = datetime(),
  cr4.severity        = 'CRITICAL';

MERGE (cr5:ConstraintRule {id: 'POLICY_EXPIRY_BEFORE_EFFECTIVE'})
ON CREATE SET
  cr5.cypher_query    = 'MATCH (pol:Policy) WHERE pol.effective_date IS NOT NULL AND pol.expiry_date IS NOT NULL AND date(pol.expiry_date) <= date(pol.effective_date) RETURN pol.id AS policy_id, pol.effective_date AS effective, pol.expiry_date AS expiry',
  cr5.description     = 'Policy expiry date must be strictly after the effective date.',
  cr5.constraint_type = 'TEMPORAL',
  cr5.created_by      = 'seed',
  cr5.created_at      = datetime(),
  cr5.severity        = 'HIGH';

MERGE (cr6:ConstraintRule {id: 'CLAIM_DATE_IN_FUTURE'})
ON CREATE SET
  cr6.cypher_query    = 'MATCH (c:Claim) WHERE c.date IS NOT NULL AND date(c.date) > date() RETURN c.id AS claim_id, c.date AS claim_date',
  cr6.description     = 'Claim date must not be in the future. Future-dated claims indicate OCR transposition or fraud.',
  cr6.constraint_type = 'TEMPORAL',
  cr6.created_by      = 'seed',
  cr6.created_at      = datetime(),
  cr6.severity        = 'HIGH';

// ─── FINANCIAL CONSTRAINTS ──────────────────────────────────────────────────

MERGE (cr7:ConstraintRule {id: 'PROCEDURE_COST_ANOMALY'})
ON CREATE SET
  cr7.cypher_query    = 'MATCH (c:Claim)-[:FOR_PROCEDURE]->(pr:Procedure) WHERE c.amount IS NOT NULL AND pr.typical_cost_range_max IS NOT NULL AND c.amount > (pr.typical_cost_range_max * 10) RETURN c.id AS claim_id, pr.code AS procedure_code, c.amount AS claimed_amount, pr.typical_cost_range_max AS typical_max',
  cr7.description     = 'Claim amount must not exceed 10x the typical maximum cost for the procedure. Higher values indicate OCR digit duplication or fraud.',
  cr7.constraint_type = 'FINANCIAL',
  cr7.created_by      = 'seed',
  cr7.created_at      = datetime(),
  cr7.severity        = 'HIGH';

MERGE (cr8:ConstraintRule {id: 'ZERO_OR_NEGATIVE_CLAIM_AMOUNT'})
ON CREATE SET
  cr8.cypher_query    = 'MATCH (c:Claim) WHERE c.amount IS NOT NULL AND c.amount <= 0 RETURN c.id AS claim_id, c.amount AS amount',
  cr8.description     = 'Claim amount must be a positive number. Zero or negative values indicate OCR or data entry error.',
  cr8.constraint_type = 'FINANCIAL',
  cr8.created_by      = 'seed',
  cr8.created_at      = datetime(),
  cr8.severity        = 'MEDIUM';

// ─── POLICY VERSION CONSTRAINTS ─────────────────────────────────────────────

MERGE (cr9:ConstraintRule {id: 'POLICY_VERSION_MISMATCH'})
ON CREATE SET
  cr9.cypher_query    = 'MATCH (c:Claim)-[:REFERENCES_POLICY]->(pol:Policy) WHERE c.extracted_policy_version IS NOT NULL AND pol.version IS NOT NULL AND c.extracted_policy_version <> pol.version RETURN c.id AS claim_id, pol.id AS policy_id, c.extracted_policy_version AS doc_version, pol.version AS db_version',
  cr9.description     = 'Policy version extracted from the document must match the version stored in the knowledge graph (RAG source of truth).',
  cr9.constraint_type = 'POLICY_VERSION',
  cr9.created_by      = 'seed',
  cr9.created_at      = datetime(),
  cr9.severity        = 'HIGH';
