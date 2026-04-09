"""
Temporal Validator
==================
Date, age, and policy-period consistency checks.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional


class TemporalValidationResult:
    def __init__(self) -> None:
        self.violations: List[str] = []

    @property
    def is_valid(self) -> bool:
        return len(self.violations) == 0


def validate_temporal(doc: Dict[str, Any]) -> TemporalValidationResult:
    result = TemporalValidationResult()
    _check_patient_age(doc, result)
    _check_policy_period(doc, result)
    _check_future_dates(doc, result)
    return result


def _check_patient_age(doc: Dict[str, Any], result: TemporalValidationResult) -> None:
    dob: Optional[date] = doc.get("patient_dob")
    claim_date: Optional[date] = doc.get("claim_date")
    if dob and claim_date:
        age = (claim_date - dob).days / 365.25
        if age < 0:
            result.violations.append(
                f"IMPOSSIBLE: Patient born {dob} is after claim date {claim_date} "
                f"(age = {age:.1f} years)"
            )
        elif age > 130:
            result.violations.append(
                f"IMPOSSIBLE: Patient age {age:.1f} at claim date exceeds "
                f"biological maximum of 130 years. OCR likely misread the birthdate."
            )


def _check_policy_period(doc: Dict[str, Any], result: TemporalValidationResult) -> None:
    claim_date: Optional[date] = doc.get("claim_date")
    eff: Optional[date] = doc.get("policy_effective_date")
    exp: Optional[date] = doc.get("policy_expiry_date")
    if claim_date and eff and claim_date < eff:
        result.violations.append(
            f"IMPOSSIBLE: Claim date {claim_date} is before policy effective date {eff}"
        )
    if claim_date and exp and claim_date > exp:
        result.violations.append(
            f"IMPOSSIBLE: Claim date {claim_date} is after policy expiry date {exp}"
        )


def _check_future_dates(doc: Dict[str, Any], result: TemporalValidationResult) -> None:
    today = date.today()
    claim_date: Optional[date] = doc.get("claim_date")
    if claim_date and claim_date > today:
        result.violations.append(
            f"IMPOSSIBLE: Claim date {claim_date} is in the future (today={today})"
        )
