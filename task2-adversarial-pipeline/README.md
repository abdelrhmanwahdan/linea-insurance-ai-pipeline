# Task 2 — Adversarial Self-Healing Pipeline

Multi-agent pipeline for insurance claim adjudication with built-in red-teaming and
automatic knowledge graph evolution.

## What it does

Every insurance claim passes through four agents in sequence:

1. **Adjuster** — Makes the initial approval/denial decision, citing every fact with OCR coordinates
2. **Adversary** — Red-teams the decision: checks for age impossibilities, drug overdoses,
   expired policies, financial anomalies, and Knowledge Graph constraint violations
3. **Arbiter** — Neutral referee: confirms or overrules the Adversary
4. **Post-Mortem** — Generalizes confirmed failures into reusable Cypher constraints and
   writes them to Neo4j — future documents are automatically protected

The system never restarts the batch. When a specific claim has a conflict, only the affected
bounding-box coordinates are re-scanned by the VLM. The other 99,999 documents continue.

## Quick start

```bash
# Install
pip install -e ".[dev]"

# Run tests
pytest

# Run all built-in fixtures
python -m src.main --run-all-fixtures --verbose

# Run a specific fixture (age impossibility)
python -m src.main --fixture impossible_age

# List all constraint rules
python -m src.main --list-rules

# Launch the Streamlit dashboard
streamlit run src/dashboard/healing_dashboard.py
```

## With Docker

```bash
# Start Neo4j + App + Dashboard
docker compose up

# Dashboard available at http://localhost:8501
# Neo4j Browser at http://localhost:7474 (neo4j / pipeline_secret)

# Run tests inside the container
docker compose run --rm app pytest
```

## Built-in fixtures

| Fixture           | Scenario                                      |
|-------------------|-----------------------------------------------|
| `clean`           | Valid claim — passes all checks               |
| `impossible_age`  | DOB after claim date (OCR transposition)      |
| `drug_overdose`   | Amoxicillin at 30,000 mg (OCR digit error)    |
| `expired_policy`  | Policy expired 5 years before claim date      |
| `financial_anomaly` | Claim 360x the typical procedure maximum   |

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full design.

## Key invariants

- `batch_was_restarted` is **always** `False`
- Every agent emits a **Pydantic model** — never free text
- Every factual claim cites a **`CoordinateEvidence`** with a `BoundingBox`
- All constraint rules (seed + auto-generated) are stored in Neo4j and run against every future document
- The system works without Neo4j (auto-falls back to in-memory mock)
- The system works without an LLM API key (deterministic mode for all tests)

## Diagrams

| Diagram | Description |
|---------|-------------|
| `diagrams/multi_agent_flow.mermaid` | Full agent state machine |
| `diagrams/self_healing_loop.mermaid` | 5-phase self-healing loop |
| `diagrams/backpropagation_mechanism.mermaid` | Targeted rescan without batch restart |
| `diagrams/neo4j_schema.mermaid` | Knowledge graph schema |
| `diagrams/graph_ocr_validation.mermaid` | Graph-guided OCR validation flow |
