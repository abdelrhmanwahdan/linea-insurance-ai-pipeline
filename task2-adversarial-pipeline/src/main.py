"""
Adversarial Self-Healing Pipeline — Entry Point
================================================
CLI for running the multi-agent pipeline against insurance claim documents.

Usage
-----
    # Run a single claim (deterministic mode, no API keys needed)
    python -m src.main --claim-id CLM-001

    # Run with an impossible age fixture
    python -m src.main --fixture impossible_age

    # Run with a drug overdose fixture
    python -m src.main --fixture drug_overdose

    # Run with all adversarial test cases
    python -m src.main --run-all-fixtures

    # Print the current constraint rule registry
    python -m src.main --list-rules

    # Run a specific claim JSON file
    python -m src.main --claim-file path/to/claim.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.agents.agent_orchestrator import AgentOrchestrator, PipelineResult
from src.agents.schemas import ClaimDecision
from src.graph.constraint_rules import BUILTIN_RULES
from src.graph.graph_validator import GraphValidator
from src.graph.knowledge_graph import KnowledgeGraph
from src.healing.circuit_breaker import CircuitBreaker
from src.healing.failure_pattern_store import FailurePatternStore  # noqa: F401
from src.healing.rule_updater import RuleUpdater

# ──────────────────────────────────────────────────────────────────────────────
# Built-in fixture documents
# ──────────────────────────────────────────────────────────────────────────────

FIXTURES: Dict[str, Dict[str, Any]] = {
    "clean": {
        "document_id": "DOC-CLEAN-001",
        "claim": {
            "id": "CLM-CLEAN-001",
            "date": "2024-03-15",
            "amount": 1500.0,
            "procedure_codes": ["99213"],
            "dosage_mg": 500.0,
            "extracted_policy_version": "v3.2",
        },
        "patient": {
            "id": "PAT-CLEAN-001",
            "name": "Ahmed Al-Rashid",
            "dob": "1985-06-20",
            "gender": "M",
        },
        "policy": {
            "id": "POL-CLEAN-001",
            "version": "v3.2",
            "effective_date": "2023-01-01",
            "expiry_date": "2025-12-31",
        },
        "tokens": [
            {"id": "tok-001", "text": "Ahmed Al-Rashid", "confidence": 0.98,
             "bbox": {"x_min": 0.05, "y_min": 0.05, "x_max": 0.35, "y_max": 0.09,
                      "page_number": 1, "confidence": 0.98}},
        ],
    },
    "impossible_age": {
        "document_id": "DOC-IMPOSSIBLE-001",
        "claim": {
            "id": "CLM-IMPOSSIBLE-001",
            "date": "2024-03-15",
            "amount": 2200.0,
            "procedure_codes": ["99213"],
            "dosage_mg": 500.0,
            "extracted_policy_version": "v2.1",
        },
        "patient": {
            "id": "PAT-IMPOSSIBLE-001",
            "name": "Karim Mansour",
            "dob": "2026-03-15",   # Born after claim date — impossible
            "gender": "M",
        },
        "policy": {
            "id": "POL-IMPOSSIBLE-001",
            "version": "v2.1",
            "effective_date": "2023-01-01",
            "expiry_date": "2025-12-31",
        },
        "tokens": [
            {"id": "tok-001", "text": "2026-03-15", "confidence": 0.72,
             "bbox": {"x_min": 0.05, "y_min": 0.09, "x_max": 0.25, "y_max": 0.13,
                      "page_number": 1, "confidence": 0.72},
             "_mock_correction": "1986-03-15"},  # VLM would find this
        ],
    },
    "drug_overdose": {
        "document_id": "DOC-DRUG-001",
        "claim": {
            "id": "CLM-DRUG-001",
            "date": "2024-04-10",
            "amount": 3000.0,
            "procedure_codes": ["99214"],
            "dosage_mg": 30000.0,   # Amoxicillin at 30x max — clearly OCR error
            "extracted_policy_version": "v3.2",
        },
        "patient": {
            "id": "PAT-DRUG-001",
            "name": "Layla Ibrahim",
            "dob": "1990-11-14",
            "gender": "F",
        },
        "policy": {
            "id": "POL-DRUG-001",
            "version": "v3.2",
            "effective_date": "2024-01-01",
            "expiry_date": "2025-12-31",
        },
        "drug_name": "Amoxicillin",
        "tokens": [],
    },
    "expired_policy": {
        "document_id": "DOC-EXPIRED-001",
        "claim": {
            "id": "CLM-EXPIRED-001",
            "date": "2024-06-01",
            "amount": 5500.0,
            "procedure_codes": ["27447"],
            "dosage_mg": None,
            "extracted_policy_version": "v1.0",
        },
        "patient": {
            "id": "PAT-EXPIRED-001",
            "name": "Tariq Al-Hamdan",
            "dob": "1968-03-22",
            "gender": "M",
        },
        "policy": {
            "id": "POL-EXPIRED-001",
            "version": "v1.0",
            "effective_date": "2018-01-01",
            "expiry_date": "2019-12-31",   # Expired 5 years before claim
        },
        "tokens": [],
    },
    "financial_anomaly": {
        "document_id": "DOC-FINANCIAL-001",
        "claim": {
            "id": "CLM-FINANCIAL-001",
            "date": "2024-05-20",
            "amount": 90000.0,   # 360x the typical max for this procedure
            "procedure_codes": ["99213"],
            "dosage_mg": None,
            "extracted_policy_version": "v3.2",
        },
        "patient": {
            "id": "PAT-FINANCIAL-001",
            "name": "Sara Al-Dosari",
            "dob": "1995-08-10",
            "gender": "F",
        },
        "policy": {
            "id": "POL-FINANCIAL-001",
            "version": "v3.2",
            "effective_date": "2023-01-01",
            "expiry_date": "2025-12-31",
        },
        "tokens": [],
    },
}

ALL_FIXTURE_NAMES = list(FIXTURES.keys())


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _print_result(result: PipelineResult, verbose: bool = False) -> None:
    decision_icon = {
        ClaimDecision.APPROVE: "✅",
        ClaimDecision.DENY: "❌",
        ClaimDecision.FLAG: "🚩",
        ClaimDecision.ESCALATE: "⚠️",
    }.get(result.final_decision, "•")

    print(f"\n{'═'*60}")
    print(f"  Claim     : {result.claim_id}")
    print(f"  Document  : {result.document_id}")
    print(f"  Stages    : {' → '.join(result.stages_executed)}")
    print(f"  Decision  : {decision_icon} {result.final_decision.value.upper()}")
    print(f"  Updated   : {'yes' if result.system_was_updated else 'no'}")

    if result.error:
        print(f"  Error     : {result.error}")

    if verbose and result.adjudication:
        print(f"\n  Adjuster reasoning:")
        for step in result.adjudication.reasoning_chain:
            print(f"    • {step}")

    if result.adversarial_report:
        print(f"\n  Adversary found {len(result.adversarial_report.vulnerabilities)} "
              f"vulnerability(ies)")
        for v in result.adversarial_report.vulnerabilities[:3]:
            print(f"    [{v.severity}] {v.attack_vector}: {v.description[:80]}")

    if result.arbitration:
        print(f"\n  Arbiter: {'Adversary upheld' if result.arbitration.adversary_upheld else 'Adjuster upheld'} "
              f"(confidence: {result.arbitration.arbiter_confidence:.2f})")

    if result.post_mortem:
        print(f"\n  Post-Mortem: {result.post_mortem.failure_type.value}")
        if result.post_mortem.new_constraint:
            print(f"    New rule: {result.post_mortem.new_constraint.constraint_id}")
        print(f"    Root cause: {result.post_mortem.root_cause_explanation[:100]}")

    print(f"{'═'*60}\n")


def _run_fixture(name: str, orchestrator: AgentOrchestrator, verbose: bool) -> PipelineResult:
    doc = FIXTURES[name]
    rag_policy = doc.get("policy", {})
    print(f"\n▶ Running fixture: {name!r}")
    result = orchestrator.run(doc, rag_policy)
    _print_result(result, verbose=verbose)
    return result


def _run_file(path: str, orchestrator: AgentOrchestrator, verbose: bool) -> PipelineResult:
    with open(path) as f:
        data = json.load(f)
    rag_policy = data.get("policy", {})
    print(f"\n▶ Running file: {path}")
    result = orchestrator.run(data, rag_policy)
    _print_result(result, verbose=verbose)
    return result


def _list_rules() -> None:
    print(f"\n{'═'*60}")
    print(f"  Built-in Constraint Rules ({len(BUILTIN_RULES)} total)")
    print(f"{'═'*60}")
    for rule in BUILTIN_RULES:
        sev_icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}.get(
            rule.severity, "⚪"
        )
        print(f"  {sev_icon} [{rule.severity:8s}] {rule.rule_id}  ({rule.constraint_type})")
        print(f"           {rule.description[:80]}")
    print(f"{'═'*60}\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Adversarial Self-Healing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--fixture",
        choices=ALL_FIXTURE_NAMES,
        help="Run a built-in fixture document",
    )
    parser.add_argument(
        "--run-all-fixtures",
        action="store_true",
        help="Run all built-in fixtures in sequence",
    )
    parser.add_argument(
        "--claim-file",
        metavar="PATH",
        help="Run a specific claim JSON file",
    )
    parser.add_argument(
        "--list-rules",
        action="store_true",
        help="List all constraint rules and exit",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show full reasoning chain",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write new rules to the graph (test mode)",
    )

    args = parser.parse_args()

    if args.list_rules:
        _list_rules()
        return 0

    # Build the pipeline
    graph = KnowledgeGraph()
    graph.seed_clinical_data()

    validator = GraphValidator(graph)
    pattern_store = FailurePatternStore()
    rule_updater = RuleUpdater(graph, dry_run=args.dry_run)

    circuit_breaker = CircuitBreaker(
        failure_threshold=5,
        window_size=20,
        on_open=lambda: print("⚡ Circuit breaker OPEN — pipeline paused"),
    )

    orchestrator = AgentOrchestrator(graph_validator=validator)

    results = []

    if args.run_all_fixtures:
        print(f"\n{'═'*60}")
        print(f"  Running all {len(ALL_FIXTURE_NAMES)} fixtures")
        print(f"{'═'*60}")
        for name in ALL_FIXTURE_NAMES:
            with circuit_breaker:
                result = _run_fixture(name, orchestrator, verbose=args.verbose)
                results.append(result)
                if result.error:
                    circuit_breaker.record_failure()
                else:
                    circuit_breaker.record_success()

    elif args.fixture:
        result = _run_fixture(args.fixture, orchestrator, verbose=args.verbose)
        results.append(result)

    elif args.claim_file:
        result = _run_file(args.claim_file, orchestrator, verbose=args.verbose)
        results.append(result)

    else:
        # Default: run the clean fixture as a smoke test
        print("No input specified. Running clean fixture as smoke test.")
        result = _run_fixture("clean", orchestrator, verbose=True)
        results.append(result)

    # Summary
    if len(results) > 1:
        updated = sum(1 for r in results if r.system_was_updated)
        errors = sum(1 for r in results if r.error)
        print(f"\nSummary: {len(results)} runs | "
              f"{updated} system updates | "
              f"{errors} errors | "
              f"batch_was_restarted=False\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
