"""
Main Entry Point
================
Runs the full audit pipeline on the sample claim document and prints the
FailureDiagnosis to stdout in structured JSON.

Usage:
    python -m src.main                   # Run with default (correct) RAG response
    python -m src.main --rag-mismatch    # Simulate RAG version mismatch
    python -m src.main --compound        # Simulate both OCR gore and RAG mismatch
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from src.diagnostic.failure_classifier import FailureClassifier
from src.federation.data_sovereignty import DataSovereigntyPolicy, DocumentSanitizer, ExportGateway
from src.schema.metadata_schema import DocumentRecord, ProcessingRegion


def load_sample_document() -> DocumentRecord:
    fixture_path = Path(__file__).parent.parent / "tests" / "fixtures" / "sample_claim.json"
    with open(fixture_path) as f:
        data = json.load(f)

    def strip_comments(obj):
        if isinstance(obj, dict):
            return {k: strip_comments(v) for k, v in obj.items() if not k.startswith("_")}
        if isinstance(obj, list):
            return [strip_comments(i) for i in obj]
        return obj

    return DocumentRecord(**strip_comments(data))


def get_rag_response(mismatch: bool = False) -> dict:
    if mismatch:
        return {
            "policy_code": "POL-2025-STD-VISION",
            "effective_year": 2025,
            "plan_type": "STANDARD",
            "rider_type": "VISION",
            "effective_date": "2025-01-01",
            "expiry_date": "2026-12-31",
            "retrieval_confidence": 0.71,
        }
    return {
        "policy_code": "POL-2018-RIDER-DENTAL",
        "effective_year": 2018,
        "plan_type": "STANDARD",
        "rider_type": "DENTAL",
        "effective_date": "2018-01-01",
        "expiry_date": "2030-12-31",
        "retrieval_confidence": 0.93,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Insurance Claim Audit Diagnostic Tool")
    parser.add_argument("--rag-mismatch", action="store_true",
                        help="Simulate RAG returning wrong policy version")
    parser.add_argument("--compound", action="store_true",
                        help="Simulate compound failure (gore + RAG mismatch)")
    parser.add_argument("--export-anonymized", action="store_true",
                        help="Show anonymized record that would sync to central coordinator")
    args = parser.parse_args(argv)

    print("=" * 60)
    print("  Insurance Claim Audit Diagnostic Tool")
    print("=" * 60)

    # Load document
    print("\n[1/4] Loading sample document...")
    doc = load_sample_document()
    print(f"      Document: {doc.document_id}")
    print(f"      Claim:    {doc.claim_id}")
    print(f"      Region:   {doc.processing_region.value}")
    print(f"      Pages:    {doc.total_pages}")
    print(f"      Tokens:   {sum(len(p.tokens) for p in doc.pages)}")

    # Choose RAG response
    print("\n[2/4] Preparing RAG response...")
    rag_response = get_rag_response(mismatch=args.rag_mismatch or args.compound)
    print(f"      Policy code:    {rag_response['policy_code']}")
    print(f"      Effective year: {rag_response['effective_year']}")
    print(f"      Rider type:     {rag_response['rider_type']}")
    print(f"      Confidence:     {rag_response['retrieval_confidence']:.0%}")

    # Run classifier
    print("\n[3/4] Running failure classifier...")
    classifier = FailureClassifier()
    diagnosis = classifier.classify(
        document=doc,
        rag_response=rag_response,
        claim_date=date(2024, 3, 15),
    )

    print(f"\n{'=' * 60}")
    print(f"  DIAGNOSIS RESULT")
    print(f"{'=' * 60}")
    print(f"  Failure Type:        {diagnosis.failure_type.value.upper()}")
    print(f"  Recommended Action:  {diagnosis.recommended_action.value.upper()}")
    print(f"  Confidence:          {diagnosis.confidence:.1%}")

    if diagnosis.input_failure_details:
        r = diagnosis.input_failure_details
        print(f"\n  Input Failure Details:")
        print(f"    Gore Score:              {r.gore_score:.4f}")
        print(f"    Column Mixing:           {r.column_mixing_detected}")
        print(f"    Spatial Conflicts:       {len(r.spatial_conflicts)}")
        print(f"    Order Violations:        {len(r.reading_order_violations)}")
        print(f"    Stamp Interference:      {r.stamp_interference}")
        print(f"    Mixed Patient Data:      {r.mixed_patient_data}")

    if diagnosis.intelligence_failure_details:
        r = diagnosis.intelligence_failure_details
        print(f"\n  Intelligence Failure Details:")
        print(f"    Temporal Inconsistency:  {r.temporal_inconsistency}")
        print(f"    RAG Confidence:          {r.retrieval_confidence:.1%}")
        if r.policy_version_mismatch:
            m = r.policy_version_mismatch
            print(f"    Year Delta:              {m.year_delta}")
            print(f"    Rider Mismatch:          {m.rider_mismatch}")
            print(f"    Severity:                {m.severity:.1%}")
            print(f"    Correct Policy:          {r.correct_policy_code}")

    # Federated export (optional)
    if args.export_anonymized:
        print(f"\n[4/4] Generating anonymized record for central sync...")
        policy = DataSovereigntyPolicy(region=doc.processing_region)
        sanitizer = DocumentSanitizer(policy=policy, hmac_key="demo-key-replace-in-production")
        gateway = ExportGateway(policy=policy)
        anon_record = sanitizer.sanitize(doc, diagnosis)
        approved = gateway.approve_export(anon_record)

        print(f"\n  Anonymized Record (PII-free):")
        print(f"    Hashed Doc ID: {anon_record.hashed_document_id[:16]}...")
        print(f"    Hashed Claim:  {anon_record.hashed_claim_id[:16]}...")
        print(f"    Region:        {anon_record.processing_region.value}")
        print(f"    Failure Type:  {anon_record.failure_type.value}")
        print(f"    Action:        {anon_record.recommended_action.value}")
        print(f"    Gore Score:    {anon_record.gore_score}")
        print(f"    Export Gate:   {'APPROVED' if approved else 'REJECTED'}")
    else:
        print("\n[4/4] Skipping anonymized export (use --export-anonymized to enable)")

    print("\n" + "=" * 60)
    print("  Audit complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
