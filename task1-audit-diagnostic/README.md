# Task 1 — Audit Diagnostic Tool: Input Failure vs Intelligence Failure Classifier

Classifies insurance claim documents into four failure types and recommends automated remediation.

## Quick Start

```bash
pip install -e ".[dev]"

# Run the audit on the sample claim
python -m src.main

# Simulate RAG version mismatch
python -m src.main --rag-mismatch

# Simulate compound failure + show anonymized export
python -m src.main --compound --export-anonymized

# Run all tests
pytest tests/ -v

# Launch the dashboard
streamlit run src/dashboard/audit_dashboard.py
```

## Docker

```bash
docker build -t audit-diagnostic .
docker run audit-diagnostic                                   # runs tests
docker run -p 8501:8501 audit-diagnostic streamlit run src/dashboard/audit_dashboard.py --server.address=0.0.0.0
```

## Project Layout

```
src/
├── schema/metadata_schema.py       ← Single source of truth (Pydantic v2 models)
├── spatial/
│   ├── layout_analyzer.py          ← Column + stamp + handwriting detection
│   ├── reading_order.py            ← Reading order validation & gore score
│   └── coordinate_mapper.py        ← Pixel → normalized coords + zone assignment
├── diagnostic/
│   ├── ocr_audit.py                ← Input failure detection
│   ├── rag_audit.py                ← Intelligence failure detection
│   ├── confidence_scorer.py        ← Composite confidence scoring
│   └── failure_classifier.py       ← Decision engine
├── federation/
│   ├── data_sovereignty.py         ← PII stripping, export policy
│   └── sync_protocol.py            ← Regional → central sync
├── dashboard/audit_dashboard.py    ← Streamlit UI
└── main.py                         ← CLI entry point

tests/
├── test_failure_classifier.py      ← Classification correctness tests
├── test_spatial_mapping.py         ← Coordinate and reading order tests
└── fixtures/sample_claim.json      ← Synthetic claim document

diagrams/
├── system_architecture.mermaid
├── failure_classification_flow.mermaid
├── metadata_schema_erd.mermaid
└── federated_architecture.mermaid

docs/architecture.md                ← Full architecture document
```

## Failure Types

| Type | Signal | Action |
|---|---|---|
| `INPUT_FAILURE` | Gore score ≥ 0.2, column mixing, spatial conflicts | `VLM_RESCAN` |
| `INTELLIGENCE_FAILURE` | RAG year delta ≥ 2, rider mismatch, temporal inconsistency | `RAG_REQUERY` |
| `COMPOUND` | Both signals present | `MANUAL_REVIEW` |
| `NONE` | Clean document | `PASS` |

## Key Design Decisions

**Normalized coordinates** — All bounding boxes use [0,1] coordinates relative to page dimensions. DPI-agnostic: a token at position (0.5, 0.3) means the same thing at 150 DPI and 600 DPI.

**Pydantic v2 validation** — The schema enforces invariants at model construction time: `x_max > x_min`, page count matches, compound failures must include both detail reports.

**Federated by design** — Raw pixels and PII never leave the regional node. Only HMAC-hashed metadata syncs to the central coordinator.

**Deterministic** — No LLM calls in the audit pipeline. Every decision is based on spatial coordinates, confidence scores, and regex-extracted policy codes.
