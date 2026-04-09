"""
Medical Validator
=================
Clinical logic checks: drug interactions, dosage limits, diagnosis-treatment consistency.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


class MedicalValidationResult:
    def __init__(self) -> None:
        self.violations: List[str] = []
        self.warnings: List[str] = []

    @property
    def is_valid(self) -> bool:
        return len(self.violations) == 0


# Known contraindicated pairs (drug_a, drug_b)
CONTRAINDICATED_PAIRS: List[Tuple[str, str]] = [
    ("warfarin", "aspirin"),
    ("warfarin", "ibuprofen"),
    ("warfarin", "naproxen"),
    ("methotrexate", "nsaid"),
    ("lithium", "ibuprofen"),
    ("ssri", "maoi"),
]


def validate_medical(doc: Dict[str, Any]) -> MedicalValidationResult:
    """
    Run all medical validation checks on a document.

    Checks:
    1. Drug dosage vs clinical maximum
    2. Drug-drug contraindications
    3. Diagnosis-treatment plausibility
    """
    result = MedicalValidationResult()
    _check_dosages(doc, result)
    _check_interactions(doc, result)
    _check_diagnosis_treatment(doc, result)
    return result


def _check_dosages(doc: Dict[str, Any], result: MedicalValidationResult) -> None:
    for drug in doc.get("drugs", []):
        prescribed = drug.get("prescribed_dose_mg", 0)
        max_dose = drug.get("max_daily_dose_mg")
        if max_dose and prescribed > max_dose * 1.5:
            factor = prescribed / max_dose
            if factor > 10:
                result.violations.append(
                    f"CRITICAL: {drug['name']} prescribed at {prescribed}mg "
                    f"({factor:.1f}x max daily dose of {max_dose}mg)"
                )
            else:
                result.warnings.append(
                    f"WARNING: {drug['name']} prescribed at {prescribed}mg "
                    f"({factor:.1f}x max daily dose of {max_dose}mg)"
                )


def _check_interactions(doc: Dict[str, Any], result: MedicalValidationResult) -> None:
    drug_names = {d.get("name", "").lower() for d in doc.get("drugs", [])}
    for a, b in CONTRAINDICATED_PAIRS:
        if a in drug_names and b in drug_names:
            result.violations.append(
                f"CONTRAINDICATION: {a} and {b} should not be co-prescribed"
            )


def _check_diagnosis_treatment(doc: Dict[str, Any], result: MedicalValidationResult) -> None:
    """Check that prescribed treatments are plausible for the documented diagnosis."""
    diag = (doc.get("diagnosis_icd_code") or "").upper()
    procedures = [p.upper() for p in doc.get("procedure_codes", [])]

    # Example: dental procedures should only appear with dental diagnoses
    dental_procedures = {"D2740", "D3330", "D7210"}
    dental_diagnoses = {"K02", "K03", "K04", "K05", "K08"}

    has_dental_proc = bool(set(procedures) & dental_procedures)
    has_dental_diag = any(diag.startswith(d) for d in dental_diagnoses)

    if has_dental_proc and not has_dental_diag and diag:
        result.warnings.append(
            f"MISMATCH: Dental procedure claimed but diagnosis {diag} "
            f"is not a dental diagnosis"
        )
