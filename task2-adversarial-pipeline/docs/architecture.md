# Architecture — Adversarial Self-Healing Pipeline

## Overview

The pipeline processes insurance claim documents through a four-agent state machine. Every agent
produces a structured Pydantic output — no free text passes between stages. When the Adversary
successfully challenges a decision, a Post-Mortem agent generalizes the failure into a reusable
constraint rule and stores it in Neo4j. Future documents are automatically checked against all
accumulated rules, including auto-generated ones.

---

## Agent State Machine

```
START
  │
  ▼
ADJUSTER ──► (approve/deny/flag) ──────────────────────────── END
  │
  │ decision=ESCALATE or confidence < 0.70 or amount > $50k
  ▼
ADVERSARY ──► (attack_success=False) ──────────────────────── END
  │
  │ attack_success=True
  ▼
ARBITER ──► (post_mortem_required=False) ───────────────────── END
  │
  │ post_mortem_required=True
  ▼
POST-MORTEM
  │
  ├── Writes new ConstraintRule to Neo4j
  ├── Stores FailurePattern in vector store
  └────────────────────────────────────────────────────────── END
```

LangGraph integration: each node maps to a `StateGraph` node; routing is done via
`add_conditional_edges`. In this scaffold, routing is implemented imperatively in
`AgentOrchestrator._run_graph()` for testability without a LangGraph installation.

---

## Agent Responsibilities

### Adjuster Agent (`adjuster_agent.py`)
- Reads the claim document and cited coordinate evidence
- Makes an initial adjudication decision (APPROVE / DENY / FLAG / ESCALATE)
- Every factual claim is backed by a `CoordinateEvidence` entry pointing to the
  specific `BoundingBox` in the scanned document

### Adversary Agent (`adversary_agent.py`)
- Red-teams the Adjuster's decision
- Checks 6 attack vectors: OCR confidence, policy dates, patient age, financial anomaly,
  drug dosage, and Knowledge Graph constraint violations
- Returns an `AdversarialReport` sorted by severity
- Uses the `GraphValidator` to run all built-in and auto-generated Cypher constraints

### Arbiter Agent (`arbiter_agent.py`)
- Acts as a neutral referee between Adjuster and Adversary
- Severity-weighted scoring: CRITICAL violations auto-override with threshold=1
- Returns `ArbitrationResult` with `final_decision` and `post_mortem_required`

### Post-Mortem Agent (`post_mortem_agent.py`)
- Classifies the failure type (LOGICAL_IMPOSSIBILITY, MEDICAL, TEMPORAL, FINANCIAL, OCR_MISREAD)
- Extracts affected coordinates for targeted VLM rescanning
- Generates a generalized `FailurePattern` (not document-specific)
- Produces a `CypherConstraint` (except for OCR_MISREAD, which uses VLM rescan instead)
- Embeds the failure pattern using SHA-256 → 32 floats (deterministic; swap for real embeddings)

---

## Knowledge Graph (Neo4j)

Schema: `neo4j/init_schema.cypher`
Seed constraints: `neo4j/seed_constraints.cypher`

### Node types
| Node           | Key properties                                      |
|----------------|-----------------------------------------------------|
| Patient        | id, name, dob, gender                               |
| Policy         | id, version, effective_date, expiry_date, type      |
| Claim          | id, date, amount, dosage_mg, extracted_policy_version |
| Drug           | name, max_daily_dose_mg, contraindications           |
| Procedure      | code, name, typical_cost_range_min/max              |
| Diagnosis      | icd_code, name, typical_treatments                  |
| ConstraintRule | id, cypher_query, constraint_type, severity, created_by |

### Self-healing mechanism
1. Post-Mortem generates a `CypherConstraint`
2. `RuleUpdater.add_constraint()` writes a new `ConstraintRule` node to Neo4j
3. `GraphValidator.validate_document()` loads ALL `ConstraintRule` nodes dynamically
4. Every subsequent document is checked against the accumulated rule set

---

## Backpropagation / Targeted Rescan

When a `GraphConflict` is detected with `affected_coordinates`, the
`BackpropagationCoordinator` triggers a VLM rescan of **only those specific bounding boxes** —
never the whole document, never the whole batch.

```
GraphConflict.affected_coordinates → [BoundingBox, ...]
                                          │
                                          ▼
                                TargetedRescan.trigger_rescan()
                                   crops image region
                                   sends context-aware prompt to VLM
                                          │
                              ┌───────────┴───────────┐
                              │                       │
                         VLM text ≠ OCR          VLM text = OCR
                              │                       │
                         Patch document          Flag for manual
                         Re-run GraphValidator   review (genuine anomaly)
```

**Critical invariant**: `batch_was_restarted` is always `False`. The 99,999 other documents
in the batch are never paused or affected.

---

## Circuit Breaker

`CircuitBreaker` (sliding deque window) protects the pipeline from systemic failures:

| State      | Behaviour                                           |
|------------|-----------------------------------------------------|
| CLOSED     | Normal operation; counts failures in window         |
| OPEN       | All requests rejected immediately; `on_open` fires  |
| HALF_OPEN  | One probe request allowed; resets to CLOSED on success |

Configure: `failure_threshold`, `window_size`, `recovery_timeout`.

---

## Failure Pattern Vector Store

`FailurePatternStore` stores generalized failure patterns as embeddings.
Before processing each new document, it can be queried for similar past failures —
enabling pre-emptive flagging before full adjudication.

In production: swap the deterministic SHA-256 embedder in `PostMortemAgent` for
real sentence embeddings (e.g., `text-embedding-3-small` or `cohere.embed`).

---

## LLM Integration Points

Each agent has a `llm_client` parameter. When `None`, the agent runs deterministically
using rule-based logic. When provided, it delegates to the LLM using Anthropic's
structured output pattern (tool_use):

```python
# Pattern used in all agents (see adjuster_agent.py for full example)
response = client.messages.create(
    model="claude-opus-4-6",
    tools=[{"name": "adjudicate", "input_schema": AdjudicationResult.model_json_schema()}],
    tool_choice={"type": "tool", "name": "adjudicate"},
    messages=[{"role": "user", "content": prompt}],
)
result = AdjudicationResult(**response.content[0].input)
```

---

## File Structure

```
task2-adversarial-pipeline/
├── src/
│   ├── agents/
│   │   ├── schemas.py            # All Pydantic output schemas
│   │   ├── adjuster_agent.py     # Initial claim adjudication
│   │   ├── adversary_agent.py    # Red-team attack agent
│   │   ├── arbiter_agent.py      # Neutral referee
│   │   ├── post_mortem_agent.py  # Failure analysis + rule generation
│   │   └── agent_orchestrator.py # LangGraph-style state machine
│   ├── graph/
│   │   ├── knowledge_graph.py    # Neo4j CRUD (auto-mocks when unavailable)
│   │   ├── constraint_rules.py   # Built-in rules with Python predicates
│   │   └── graph_validator.py    # Runs all rules against a document
│   ├── healing/
│   │   ├── backpropagation.py    # Targeted VLM rescan coordinator
│   │   ├── failure_pattern_store.py  # Cosine-similarity vector store
│   │   ├── rule_updater.py       # Writes new ConstraintRule nodes to Neo4j
│   │   └── circuit_breaker.py    # Sliding-window circuit breaker
│   ├── validation/
│   │   ├── medical_validator.py  # Standalone medical checks
│   │   ├── temporal_validator.py # Date/policy period checks
│   │   └── financial_validator.py # Amount anomaly checks
│   ├── dashboard/
│   │   └── healing_dashboard.py  # Streamlit monitoring app
│   └── main.py                   # CLI entry point
├── tests/
│   ├── fixtures/
│   │   ├── impossible_claims.json
│   │   └── adversarial_cases.json
│   ├── test_graph_validation.py
│   ├── test_post_mortem.py
│   └── test_backpropagation.py
├── neo4j/
│   ├── init_schema.cypher        # Constraints + indexes
│   ├── seed_constraints.cypher   # Initial 9 constraint rules
│   └── sample_queries.cypher     # Reference validation queries
├── diagrams/
│   ├── multi_agent_flow.mermaid
│   ├── self_healing_loop.mermaid
│   ├── backpropagation_mechanism.mermaid
│   ├── neo4j_schema.mermaid
│   └── graph_ocr_validation.mermaid
├── docker-compose.yml
├── Dockerfile
└── pyproject.toml
```
