"""
DSPy Supervisor
===============
Agentic supervisor that monitors a junior engineer's DSPy optimization run.

What it monitors
----------------
1. Optimization trajectory (loss curve across steps)
2. Textual gradient quality (are the gradients meaningful or recycled?)
3. Overfitting signals (val/train divergence)
4. Stagnation (no improvement after N steps)
5. Fabrication (hallucinated examples in the optimized prompt)

Detection algorithms
--------------------

Oscillation detection:
    Compute the standard deviation of loss over a sliding window of 5 steps.
    If std_dev > threshold AND sign alternates consistently → oscillating.

    More precisely: count sign changes in the loss delta sequence.
    [+, -, +, -, +] = 4 sign changes in 5 deltas → oscillating.
    Threshold: >3 sign changes in 5 consecutive steps.

Overfit detection:
    divergence = train_accuracy - val_accuracy
    If divergence > 0.05 (val is 5%+ below train) → overfitting.

Circular gradient detection:
    Compute Jaccard similarity between consecutive gradient texts:
        J(A, B) = |A ∩ B| / |A ∪ B|  (word set overlap)
    If J > 0.70 for 2 consecutive pairs → circular.

Stagnation detection:
    best_score = max(scores[:t])
    If scores[t] <= best_score for the last 8 steps → stagnated.

How the supervisor intervenes
------------------------------
The supervisor generates an InterventionReport containing:
1. Drift type and rule that triggered
2. Full GradientMathExplanation (the "why" and the math)
3. Checkpoint to revert to (the index with best val score)
4. Concrete code snippet showing the correct approach
5. Severity: advisory → continue but watch; required → must fix; stop → halt now
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.mentorship.gradient_explainer import (
    GradientMathExplanation,
    explain_drift,
    format_explanation,
)
from src.mentorship.intervention_rules import (
    INTERVENTION_RULES,
    InterventionRule,
    RULE_BY_ID,
)


# ──────────────────────────────────────────────────────────────────────────────
# Input schema — the junior engineer feeds this in each step
# ──────────────────────────────────────────────────────────────────────────────


class OptimizationStep(BaseModel):
    """Data from one DSPy optimization step."""
    step: int
    train_accuracy: float = Field(ge=0.0, le=1.0)
    val_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    textual_gradient: Optional[str] = None   # The LLM's critique of the current prompt
    proposed_prompt_snippet: Optional[str] = None  # First 200 chars of the new prompt


class OptimizationTrajectory(BaseModel):
    """Full optimization run data."""
    run_id: str
    metric_name: str
    steps: List[OptimizationStep] = Field(default_factory=list)
    best_step_idx: int = 0
    status: str = "running"  # 'running' | 'completed' | 'halted'


# ──────────────────────────────────────────────────────────────────────────────
# Output schema
# ──────────────────────────────────────────────────────────────────────────────


class InterventionReport(BaseModel):
    """What the supervisor tells the junior engineer."""
    triggered_rules: List[str]  # Rule IDs
    drift_types_detected: List[str]
    severity: str               # 'advisory' | 'required' | 'stop'
    recommended_checkpoint: Optional[int]  # Best step to revert to
    explanation_text: str       # Full gradient math explanation
    action_items: List[str]     # Ordered list of concrete steps to take
    should_halt: bool           # True if severity == 'stop'


# ──────────────────────────────────────────────────────────────────────────────
# Supervisor
# ──────────────────────────────────────────────────────────────────────────────


class DSPySupervisor:
    """
    Monitors a DSPy optimization run and intervenes when drift is detected.

    Parameters
    ----------
    oscillation_window     : Steps to check for oscillation (default 5)
    oscillation_changes    : Min sign changes to flag oscillation (default 3)
    overfit_threshold      : Min train-val gap to flag overfitting (default 0.05)
    circular_threshold     : Min Jaccard similarity to flag circular (default 0.70)
    stagnation_window      : Steps without improvement before flagging (default 8)
    """

    def __init__(
        self,
        oscillation_window: int = 5,
        oscillation_changes: int = 3,
        overfit_threshold: float = 0.05,
        circular_threshold: float = 0.70,
        stagnation_window: int = 8,
    ) -> None:
        self.oscillation_window = oscillation_window
        self.oscillation_changes = oscillation_changes
        self.overfit_threshold = overfit_threshold
        self.circular_threshold = circular_threshold
        self.stagnation_window = stagnation_window
        self._trajectory: Optional[OptimizationTrajectory] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_run(self, run_id: str, metric_name: str) -> OptimizationTrajectory:
        self._trajectory = OptimizationTrajectory(
            run_id=run_id, metric_name=metric_name
        )
        return self._trajectory

    def record_step(self, step: OptimizationStep) -> Optional[InterventionReport]:
        """
        Record one optimization step and check for drift.

        Returns an InterventionReport if intervention is needed, else None.
        """
        if self._trajectory is None:
            raise RuntimeError("Call start_run() before record_step()")

        self._trajectory.steps.append(step)

        # Update best step
        best_val = max(
            (
                (i, s.val_accuracy or s.train_accuracy)
                for i, s in enumerate(self._trajectory.steps)
            ),
            key=lambda x: x[1],
        )
        self._trajectory.best_step_idx = best_val[0]

        return self._check_for_drift()

    def analyze_trajectory(
        self, trajectory: OptimizationTrajectory
    ) -> Optional[InterventionReport]:
        """Analyze a complete trajectory post-hoc."""
        self._trajectory = trajectory
        return self._check_for_drift()

    # ------------------------------------------------------------------
    # Drift detection
    # ------------------------------------------------------------------

    def _check_for_drift(self) -> Optional[InterventionReport]:
        if self._trajectory is None:
            return None

        steps = self._trajectory.steps
        triggered = []

        # Run all checks
        osc = self.check_oscillation(steps)
        if osc:
            triggered.append("OSC_001")

        ovf = self.check_overfit(steps)
        if ovf:
            triggered.append("OVF_001")

        circ = self.check_circular_gradient(steps)
        if circ:
            triggered.append("CIR_001")

        fab = self.check_fabrication(steps)
        if fab:
            triggered.append("FAB_001")

        stag = self.check_stagnation(steps)
        if stag:
            triggered.append("STA_001")

        if not triggered:
            return None

        return self._build_report(triggered, steps)

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def check_oscillation(self, steps: List[OptimizationStep]) -> bool:
        """
        Detect oscillating loss.

        Count sign changes in the sequence of accuracy deltas over the
        last `oscillation_window` steps. >3 sign changes → oscillating.
        """
        if len(steps) < self.oscillation_window + 1:
            return False

        recent = steps[-(self.oscillation_window + 1):]
        scores = [s.train_accuracy for s in recent]
        deltas = [scores[i + 1] - scores[i] for i in range(len(scores) - 1)]

        sign_changes = sum(
            1 for i in range(1, len(deltas))
            if deltas[i] * deltas[i - 1] < 0  # Different sign
        )
        return sign_changes >= self.oscillation_changes

    def check_overfit(self, steps: List[OptimizationStep]) -> bool:
        """
        Detect val/train divergence.

        Returns True if train_accuracy - val_accuracy > overfit_threshold
        on the most recent step that has val_accuracy.
        """
        steps_with_val = [s for s in steps if s.val_accuracy is not None]
        if not steps_with_val:
            return False
        latest = steps_with_val[-1]
        divergence = latest.train_accuracy - latest.val_accuracy
        return divergence > self.overfit_threshold

    def check_circular_gradient(self, steps: List[OptimizationStep]) -> bool:
        """
        Detect circular (recycled) textual gradients.

        Computes Jaccard similarity between the last two gradient texts.
        J(A, B) = |A ∩ B| / |A ∪ B|  where A, B are word sets.
        Returns True if J > circular_threshold for 2 consecutive pairs.
        """
        grad_steps = [s for s in steps if s.textual_gradient]
        if len(grad_steps) < 3:
            return False

        j1 = self._jaccard(grad_steps[-2].textual_gradient, grad_steps[-1].textual_gradient)
        j2 = self._jaccard(grad_steps[-3].textual_gradient, grad_steps[-2].textual_gradient)
        return j1 > self.circular_threshold and j2 > self.circular_threshold

    def check_fabrication(self, steps: List[OptimizationStep]) -> bool:
        """
        Detect hallucinated (fabricated) data in the prompt.

        Heuristic: checks if the proposed prompt contains numeric strings
        that look like real patient IDs or claim amounts (4+ digit sequences),
        which would indicate the LLM copied specific training examples verbatim.
        """
        if not steps:
            return False
        latest = steps[-1]
        if latest.proposed_prompt_snippet is None:
            return False

        snippet = latest.proposed_prompt_snippet
        # Look for suspiciously specific data patterns
        import re
        claim_id_pattern = re.compile(r'CLM-\d{4,}')
        amount_pattern = re.compile(r'\$\d{3,}\.\d{2}')
        patient_id_pattern = re.compile(r'PAT-\d{4,}')

        return bool(
            claim_id_pattern.search(snippet)
            or amount_pattern.search(snippet)
            or patient_id_pattern.search(snippet)
        )

    def check_stagnation(self, steps: List[OptimizationStep]) -> bool:
        """
        Detect stagnation: no improvement for stagnation_window steps.
        """
        if len(steps) < self.stagnation_window:
            return False

        recent = steps[-self.stagnation_window:]
        best_before = max(s.train_accuracy for s in steps[:-self.stagnation_window])
        recent_best = max(s.train_accuracy for s in recent)
        return recent_best <= best_before

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def _build_report(
        self,
        triggered_rule_ids: List[str],
        steps: List[OptimizationStep],
    ) -> InterventionReport:
        rules = [RULE_BY_ID[r] for r in triggered_rule_ids if r in RULE_BY_ID]

        # Severity: take the highest
        sev_order = {"advisory": 0, "required": 1, "stop": 2}
        max_severity = max(rules, key=lambda r: sev_order.get(r.severity, 0)).severity

        drift_types = list({r.drift_type for r in rules})

        # Build explanation (use first drift type)
        explanations = []
        for drift_type in drift_types:
            exp = explain_drift(drift_type)
            if exp:
                explanations.append(format_explanation(exp))
        explanation_text = "\n\n".join(explanations) if explanations else (
            "An optimization drift was detected. Review the trajectory above."
        )

        # Best checkpoint
        best_checkpoint = (
            self._trajectory.best_step_idx if self._trajectory else None
        )

        # Action items
        action_items = self._build_action_items(rules, best_checkpoint)

        return InterventionReport(
            triggered_rules=triggered_rule_ids,
            drift_types_detected=drift_types,
            severity=max_severity,
            recommended_checkpoint=best_checkpoint,
            explanation_text=explanation_text,
            action_items=action_items,
            should_halt=max_severity == "stop",
        )

    def _build_action_items(
        self,
        rules: List[InterventionRule],
        best_checkpoint: Optional[int],
    ) -> List[str]:
        items = []

        if best_checkpoint is not None:
            items.append(
                f"Revert to checkpoint at step {best_checkpoint} "
                f"(highest validation score in this run)."
            )

        for rule in rules:
            if rule.rule_id == "OSC_001":
                items.append("Reduce max_bootstrapped_demos from default to 3.")
                items.append("Diversify training examples — add 3 failing cases to the training set.")
            elif rule.rule_id == "OVF_001":
                items.append("Increase training set diversity (more hospitals, formats).")
                items.append("Reduce few-shot examples from 8 to 3.")
                items.append("Audit the prompt for copied patient IDs or claim amounts.")
            elif rule.rule_id == "CIR_001":
                items.append("Add gradient history to the proposer prompt: 'What was tried: ...'")
                items.append("Replace failing examples with harder examples from the hard_docs fixture.")
            elif rule.rule_id == "FAB_001":
                items.append("STOP optimization immediately. The prompt contains training data.")
                items.append("Remove all specific IDs, amounts, and names from the prompt.")
                items.append("Use only abstract examples (e.g., 'PAT-XXXX', '$1,200.00').")
            elif rule.rule_id == "STA_001":
                items.append("Change the metric to give partial credit (not binary correct/wrong).")
                items.append("Add examples where partial success should score > 0.")

        return items

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _jaccard(text_a: Optional[str], text_b: Optional[str]) -> float:
        """Jaccard similarity between two texts (word-level)."""
        if not text_a or not text_b:
            return 0.0
        set_a = set(text_a.lower().split())
        set_b = set(text_b.lower().split())
        intersection = set_a & set_b
        union = set_a | set_b
        return len(intersection) / len(union) if union else 0.0
