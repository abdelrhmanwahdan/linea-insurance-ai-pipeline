// Neo4j Schema Initialization
// Run this once when setting up a fresh Neo4j instance.

// Uniqueness constraints
CREATE CONSTRAINT patient_id_unique IF NOT EXISTS FOR (p:Patient) REQUIRE p.id IS UNIQUE;
CREATE CONSTRAINT policy_id_unique IF NOT EXISTS FOR (pol:Policy) REQUIRE pol.id IS UNIQUE;
CREATE CONSTRAINT claim_id_unique IF NOT EXISTS FOR (c:Claim) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT drug_name_unique IF NOT EXISTS FOR (d:Drug) REQUIRE d.name IS UNIQUE;
CREATE CONSTRAINT procedure_code_unique IF NOT EXISTS FOR (proc:Procedure) REQUIRE proc.code IS UNIQUE;
CREATE CONSTRAINT constraint_rule_id_unique IF NOT EXISTS FOR (cr:ConstraintRule) REQUIRE cr.id IS UNIQUE;

// Indexes for frequent lookups
CREATE INDEX patient_dob_index IF NOT EXISTS FOR (p:Patient) ON (p.dob);
CREATE INDEX claim_date_index IF NOT EXISTS FOR (c:Claim) ON (c.date);
CREATE INDEX policy_version_index IF NOT EXISTS FOR (pol:Policy) ON (pol.version);
CREATE INDEX constraint_type_index IF NOT EXISTS FOR (cr:ConstraintRule) ON (cr.constraint_type);
