"""
Intervention Rules
==================
Defines when the DSPy Supervisor should step in to correct the junior engineer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class InterventionRule:
    rule_id: str
    description: str
    drift_type: str            # matches a key in GRADIENT_EXPLANATIONS
    check_fn_name: str         # method name on DSPySupervisor
    severity: str              # 'advisory' | 'required' | 'stop'


INTERVENTION_RULES: List[InterventionRule] = [
    InterventionRule(
        rule_id="OSC_001",
        description="Loss oscillates for more than 5 consecutive steps",
        drift_type="oscillating",
        check_fn_name="check_oscillation",
        severity="required",
    ),
    InterventionRule(
        rule_id="OVF_001",
        description="Val accuracy diverges from train accuracy by more than 5%",
        drift_type="overfit",
        check_fn_name="check_overfit",
        severity="required",
    ),
    InterventionRule(
        rule_id="CIR_001",
        description="Textual gradient Jaccard similarity > 0.70 for 2 consecutive steps",
        drift_type="circular",
        check_fn_name="check_circular_gradient",
        severity="advisory",
    ),
    InterventionRule(
        rule_id="FAB_001",
        description="Optimized prompt contains fabricated data (hallucinated examples)",
        drift_type="circular",
        check_fn_name="check_fabrication",
        severity="stop",   # Stop the optimization immediately
    ),
    InterventionRule(
        rule_id="STA_001",
        description="Loss has not improved after 8 steps (stagnation)",
        drift_type="oscillating",
        check_fn_name="check_stagnation",
        severity="advisory",
    ),
]

RULE_BY_ID: Dict[str, InterventionRule] = {r.rule_id: r for r in INTERVENTION_RULES}
