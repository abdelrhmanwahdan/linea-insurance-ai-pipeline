"""
Alerting Module
===============
Alert rules and escalation for the accuracy monitoring system.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from src.monitoring.circuit_breaker import CBState


class AlertSeverity(str, Enum):
    OK = "OK"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    EMERGENCY = "EMERGENCY"


class Alert(BaseModel):
    alert_id: str
    severity: AlertSeverity
    title: str
    message: str
    accuracy: float = Field(ge=0.0, le=1.0)
    circuit_breaker_state: str
    recommended_action: str
    timestamp: float = Field(default_factory=time.time)
    acknowledged: bool = False


class AlertRule(BaseModel):
    rule_id: str
    description: str
    severity: AlertSeverity
    condition: str  # Human-readable condition description


ALERT_RULES = [
    AlertRule(
        rule_id="ACC_WARNING",
        description="Accuracy dropped below warning threshold (96%)",
        severity=AlertSeverity.WARNING,
        condition="accuracy < 0.96",
    ),
    AlertRule(
        rule_id="ACC_CRITICAL",
        description="Accuracy dropped below critical threshold (95%)",
        severity=AlertSeverity.CRITICAL,
        condition="accuracy < 0.95",
    ),
    AlertRule(
        rule_id="CB_OPEN",
        description="Circuit breaker opened — all traffic to VLM",
        severity=AlertSeverity.EMERGENCY,
        condition="circuit_breaker_state == OPEN",
    ),
    AlertRule(
        rule_id="VLM_RATIO_HIGH",
        description="VLM ratio exceeded 30% — cost overrun risk",
        severity=AlertSeverity.WARNING,
        condition="vlm_ratio > 0.30",
    ),
]


class AlertManager:
    """
    Evaluates alert rules against current metrics and dispatches alerts.
    """

    def __init__(
        self,
        on_alert: Optional[Callable[[Alert], None]] = None,
    ) -> None:
        self._on_alert = on_alert
        self._alerts: List[Alert] = []
        self._alert_counter = 0

    def evaluate(
        self,
        accuracy: float,
        vlm_ratio: float,
        cb_state: CBState,
    ) -> List[Alert]:
        """Evaluate all rules and return any new alerts."""
        new_alerts = []
        _id = lambda n: f"ALERT-{self._alert_counter + n:05d}"

        if cb_state == CBState.OPEN:
            a = Alert(
                alert_id=_id(1),
                severity=AlertSeverity.EMERGENCY,
                title="Circuit breaker OPEN — emergency mode active",
                message=(
                    f"All {100:.0f}% of documents are now routed through VLM consensus. "
                    "Post-mortem agent has been activated. "
                    "On-call engineer has been notified."
                ),
                accuracy=accuracy,
                circuit_breaker_state=cb_state.value,
                recommended_action="Monitor post-mortem output. Do not lower threshold manually.",
            )
            new_alerts.append(a)

        elif accuracy < 0.95:
            a = Alert(
                alert_id=_id(1),
                severity=AlertSeverity.CRITICAL,
                title=f"Accuracy CRITICAL: {accuracy:.1%}",
                message=(
                    f"Accuracy dropped to {accuracy:.1%}, "
                    f"below critical threshold of 95%. "
                    "Circuit breaker may trip if this persists for one more window."
                ),
                accuracy=accuracy,
                circuit_breaker_state=cb_state.value,
                recommended_action=(
                    "Lower threshold T by 0.05. "
                    "Check for new document formats or OCR service degradation."
                ),
            )
            new_alerts.append(a)

        elif accuracy < 0.96:
            a = Alert(
                alert_id=_id(1),
                severity=AlertSeverity.WARNING,
                title=f"Accuracy WARNING: {accuracy:.1%}",
                message=(
                    f"Accuracy dropped to {accuracy:.1%}, "
                    f"below warning threshold of 96%. "
                    "Monitoring increased. Threshold T will be adjusted."
                ),
                accuracy=accuracy,
                circuit_breaker_state=cb_state.value,
                recommended_action=(
                    "Lower threshold T by 0.03. "
                    "Watch next 2 windows."
                ),
            )
            new_alerts.append(a)

        if vlm_ratio > 0.30:
            a = Alert(
                alert_id=_id(len(new_alerts) + 1),
                severity=AlertSeverity.WARNING,
                title=f"VLM ratio elevated: {vlm_ratio:.1%}",
                message=(
                    f"VLM routing ratio is {vlm_ratio:.1%}, well above the 10% target. "
                    "Daily cost may exceed budget."
                ),
                accuracy=accuracy,
                circuit_breaker_state=cb_state.value,
                recommended_action=(
                    "Review uncertainty scorer calibration. "
                    "Raise threshold T if accuracy permits."
                ),
            )
            new_alerts.append(a)

        for a in new_alerts:
            self._alerts.append(a)
            self._alert_counter += 1
            if self._on_alert:
                self._on_alert(a)

        return new_alerts

    def all_alerts(self) -> List[Alert]:
        return list(self._alerts)

    def unacknowledged(self) -> List[Alert]:
        return [a for a in self._alerts if not a.acknowledged]

    def acknowledge(self, alert_id: str) -> bool:
        for a in self._alerts:
            if a.alert_id == alert_id:
                a.acknowledged = True
                return True
        return False
