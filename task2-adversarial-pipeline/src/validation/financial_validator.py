"""
Financial Validator
===================
Claim amount vs procedure cost range checks.
"""

from __future__ import annotations

from typing import Any, Dict, List


class FinancialValidationResult:
    def __init__(self) -> None:
        self.violations: List[str] = []
        self.warnings: List[str] = []

    @property
    def is_valid(self) -> bool:
        return len(self.violations) == 0


def validate_financial(doc: Dict[str, Any]) -> FinancialValidationResult:
    result = FinancialValidationResult()
    _check_procedure_costs(doc, result)
    _check_negative_amounts(doc, result)
    return result


def _check_procedure_costs(doc: Dict[str, Any], result: FinancialValidationResult) -> None:
    amount = doc.get("claim_amount", 0)
    for code, (min_cost, max_cost) in doc.get("procedure_cost_ranges", {}).items():
        ratio = amount / max_cost if max_cost > 0 else 0
        if ratio > 50:
            result.violations.append(
                f"CRITICAL: Amount {amount} is {ratio:.0f}x the typical max "
                f"({max_cost}) for procedure {code}"
            )
        elif ratio > 10:
            result.warnings.append(
                f"HIGH: Amount {amount} is {ratio:.0f}x the typical max "
                f"({max_cost}) for procedure {code}"
            )


def _check_negative_amounts(doc: Dict[str, Any], result: FinancialValidationResult) -> None:
    amount = doc.get("claim_amount", 0)
    if amount < 0:
        result.violations.append(f"IMPOSSIBLE: Claim amount {amount} is negative")
