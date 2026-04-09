# Audit Diagnostic Tool — Architecture Document

## Purpose

This system processes 100,000 multilingual (Arabic/English) scanned insurance claims per day and classifies each document as having one of four failure types:

| Failure Type | Root Cause | Auto Remedy |
|---|---|---|
| `INPUT_FAILURE` | OCR serialized tokens incorrectly (column mixing, serialization gore) | VLM rescan |
| `INTELLIGENCE_FAILURE` | RAG retrieved wrong policy version (year mismatch, wrong rider) | RAG requery |
| `COMPOUND` | Both OCR and RAG failed simultaneously | Manual review |
| `NONE` | Document processed correctly | Pass to downstream |

---

## The Two Failure Modes

### Failure Mode 1: Input Failure (Serialization Gore)

A two-column Arabic insurance form has:
- **Right column (RTL):** Patient demographics, policy reference
- **Left column (LTR):** Diagnosis, treatment, cost

When OCR reads the document in naive top-to-bottom, left-to-right raster order, it produces a token sequence that crosses both columns simultaneously. Patient name tokens appear interleaved with diagnosis tokens. Policy references get mixed with cost figures. This is **serialization gore**.

**Concrete example:**
```
Correct order:  [patient_name] [patient_id] [DOB] | [diagnosis] [ICD_code] [treatment]
Gore order:     [patient_name] [diagnosis] [patient_id] [ICD_code] [DOB] [treatment]
```

The result is that downstream NLP/RAG models receive garbled context and produce incorrect coverage decisions.

### Failure Mode 2: Intelligence Failure (RAG Version Mismatch)

The policy database contains multiple versions of the same policy:
- `POL-2018-RIDER-DENTAL` — Dental rider, effective 2018, covers root canals
- `POL-2025-STD-STANDARD` — Standard plan 2025, no dental rider

When a claim references the 2018 Rider but RAG retrieves the 2025 Standard plan (due to vector similarity mismatching on partial policy code), the coverage lookup returns incorrect benefit limits. This is an **intelligence failure** — the OCR was fine, but the retrieval was wrong.

---

## Architecture Overview

```
Scanned Document
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│  Layout Analysis Layer                                       │
│  LayoutAnalyzer → detects columns, stamps, handwriting      │
│  Outputs: List[LayoutZone] with column_index, is_rtl        │
└─────────────────────┬───────────────────────────────────────┘
                      │ zones
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  OCR Layer (parallel)                                        │
│  Tesseract (printed EN) + PaddleOCR (AR) + VLM (stamps/HW) │
│  Outputs: raw token bboxes in pixel coordinates             │
└─────────────────────┬───────────────────────────────────────┘
                      │ raw tokens
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Spatial Mapping Layer                                       │
│  CoordinateMapper → normalize pixels to [0,1]               │
│                   → assign each token to a zone             │
│                   → compute reading_order_index             │
│  Outputs: DocumentRecord (SemanticSpatialRecord equivalent) │
└─────────────────────┬───────────────────────────────────────┘
                      │ DocumentRecord
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Audit Pipeline                                              │
│  OCRAudit   → column mixing, spatial conflicts, gore score  │
│  RAGAudit   → policy extraction, version comparison         │
│  ConfidenceScorer → composite confidence                    │
│  FailureClassifier → FailureDiagnosis                       │
└─────────────────────┬───────────────────────────────────────┘
                      │ FailureDiagnosis
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Federation Layer                                            │
│  DocumentSanitizer → HMAC-hash all PII                      │
│  ExportGateway     → validate, log                          │
│  RegionalSyncClient → mTLS batch upload                     │
│  CentralAggregator → aggregate metrics (no PII)             │
└─────────────────────────────────────────────────────────────┘
```

---

## Metadata Schema (Single Source of Truth)

The `SemanticSpatialRecord` pattern is implemented as a hierarchy of Pydantic v2 models. Every extracted token carries:

1. **Spatial provenance** — normalized bounding box (DPI-agnostic, comparable across scans)
2. **Zone membership** — which logical zone (patient_info, diagnosis, policy_ref, etc.)
3. **Reading order** — corrected linearization index (not naive raster order)
4. **Language** — Arabic, English, or mixed
5. **Extraction method** — which OCR engine produced this token
6. **Confidence** — per-token extraction confidence

### Model Hierarchy

```
DocumentRecord
├── claim_id, processing_region, pipeline_version
└── pages: List[PageRecord]
    ├── width_px, height_px, dpi, has_stamps, has_handwriting
    ├── zones: List[LayoutZone]
    │   ├── zone_id (ZoneType enum)
    │   ├── bbox: BoundingBox (normalized)
    │   ├── column_index
    │   └── is_rtl
    └── tokens: List[SemanticToken]
        ├── token_id (UUID v4)
        ├── raw_text + corrected_text
        ├── language (ar/en/mixed)
        ├── bbox: BoundingBox
        ├── reading_order_index
        ├── zone_id
        ├── extraction_method
        └── confidence
```

### Why normalized coordinates?

A document scanned at 150 DPI vs 300 DPI produces different pixel coordinates for the same physical position. Normalizing to [0, 1] makes all spatial comparisons DPI-agnostic. Two tokens at (0.5, 0.3) are in the same relative position regardless of scan resolution.

### Why reading_order_index?

OCR engines emit tokens in scan order (naïve left-to-right, top-to-bottom). For multi-column or RTL documents this is wrong. The `reading_order_index` field stores the **corrected** position in the linearization sequence, computed by `CoordinateMapper._assign_reading_order()` using column_index and spatial position.

---

## Failure Classification Logic

### Input Failure Detection (OCRAudit)

```python
def has_input_failure(report: InputFailureReport, threshold=0.2) -> bool:
    return (
        report.gore_score >= threshold          # quantitative gore
        or report.column_mixing_detected         # hard signal: interleaved columns
        or report.mixed_patient_data             # hard signal: two patients merged
        or len(report.spatial_conflicts) > 3    # token-level bbox conflicts
    )
```

**Gore score** is a composite severity metric (0–1):
```
gore_score = min(1.0, (violations / total_tokens) * 2.0 + 0.3 * column_mixing)
```

**Column mixing detection** uses a sliding window heuristic: if the column_index sequence of tokens alternates more than 4 times in a 10-token window, the OCR engine was reading across columns.

**Spatial conflict detection** finds pairs of tokens from *different* zones whose bounding boxes overlap (IOU > threshold). This is the literal "serialization gore" at the pixel level.

### Intelligence Failure Detection (RAGAudit)

1. Extract `PolicyReference` from the document's `POLICY_REF` zone tokens using regex patterns for policy codes, years, and rider keywords (both Arabic and English).

2. Parse the RAG system's response into another `PolicyReference`.

3. Compare:
   - **Year delta** ≥ 2 → mismatch (e.g., 2018 vs 2025)
   - **Rider type** differs → mismatch (e.g., DENTAL vs VISION)
   - **Claim date** outside retrieved policy's effective/expiry dates → temporal inconsistency

4. Compute `severity` as a weighted sum of the mismatch signals (0–1).

### Compound Failure

When both `has_input_failure()` and `has_intelligence_failure()` return True, the failure type is `COMPOUND`. The recommended action is always `MANUAL_REVIEW` for compound failures — automatic remediation is unreliable when we can't trust either the OCR output or the RAG retrieval.

---

## Federated Architecture

### Problem

Regulators in Egypt (Law 151/2020), Saudi Arabia (PDPL 2021), and UAE (PDPL 2022) require medical records to be processed and stored within the country of origin. We cannot centralize raw claims.

### Solution: Hub-Spoke with Anonymized Metadata Sync

```
Regional Nodes (spokes)          Central Coordinator (hub)
┌──────────────────┐             ┌──────────────────────────┐
│ Egypt Node       │             │ CentralAggregator        │
│ - Full OCR       │             │ - Failure rate per region│
│ - Layout         │──ANON───▶  │ - Gore score trends      │
│ - Classification │             │ - Pipeline health        │
│ - RAW DATA STAYS │             │ - NO PII                 │
└──────────────────┘             └──────────────────────────┘
┌──────────────────┐
│ Saudi Node       │──ANON───▶  (same central hub)
│ - same pipeline  │
│ - SA key for HMAC│
└──────────────────┘
```

### What syncs

`AnonymizedFailureRecord` contains **only**:
- HMAC-SHA256(document_id) — not reversible without the regional key
- HMAC-SHA256(claim_id)
- processing_region
- failure_type (enum, no text)
- recommended_action (enum)
- gore_score (float)
- retrieval_confidence (float)
- pipeline_version
- timestamp

### What never syncs

- Raw document pixels
- Patient names, IDs, dates of birth
- Diagnosis text or ICD codes
- Handwritten content
- Policy codes (in strict regions like Saudi Arabia and Egypt)

### HMAC Key Management

Each regional node holds its own HMAC key, stored in the regional KMS (AWS KMS, Azure Key Vault, etc.). The central coordinator **cannot** reverse the hashes even if it wants to — the keys never leave the region.

---

## Scalability Notes

For 100,000 documents/day:

- **Per-document latency target:** < 2 seconds (layout + OCR + classification)
- **Batch size for federation sync:** 1,000 records per batch → 100 batches/day/region
- **Central aggregator throughput:** Trivial — receives only metadata, not pixels
- **Horizontal scaling:** Each regional node is stateless; scale by adding worker processes behind a queue (e.g., SQS, RabbitMQ)
- **Cold path:** Documents flagged for VLM_RESCAN are re-queued to a VLM worker pool (lower throughput, higher cost — only activated when needed)

---

## For Junior Engineers: Key Concepts

### What is a BoundingBox?

Think of it as the GPS coordinates of a word on the page. Instead of pixels, we use fractions of the page width and height:
- `x_min=0.1, x_max=0.4` means the word starts 10% from the left edge and ends 40% from the left
- `y_min=0.05, y_max=0.08` means the word is in the top 5–8% of the page

This way, a word in the middle of the page is always at `(0.5, 0.5)` regardless of whether the scan is 150 DPI or 600 DPI.

### What is a Zone?

A zone is a named region of the document with a known purpose:
- `patient_info` = top section with name, DOB, ID
- `diagnosis` = the doctor's assessment
- `policy_ref` = the insurance policy identifier

Every token (word) is assigned to exactly one zone. If OCR puts a patient name token inside the `diagnosis` zone, that's a strong signal something went wrong.

### What is Gore Score?

The gore score (0–1) measures how badly the OCR engine serialized the document. A score of 0 means perfect extraction. A score of 1 means completely garbled. In practice:
- 0.0–0.1: Clean document, no issues
- 0.1–0.3: Minor ordering issues, acceptable
- 0.3–0.6: Significant column mixing, needs rescan
- 0.6–1.0: Severe gore, likely multi-form batch or heavy stamp damage

### What is a RAG Mismatch?

RAG (Retrieval-Augmented Generation) looks up the policy document for a claim. If the document says "2018 Dental Rider" but RAG retrieves the "2025 Standard Plan", all the benefit calculations will be wrong. We detect this by comparing what the document says with what RAG returned — specifically the year and rider type.
