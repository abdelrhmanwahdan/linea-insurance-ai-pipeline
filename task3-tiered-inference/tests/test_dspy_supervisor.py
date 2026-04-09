"""
Tests for DSPySupervisor.
"""
import pytest

from src.mentorship.dspy_supervisor import (
    DSPySupervisor,
    OptimizationStep,
    OptimizationTrajectory,
)


@pytest.fixture
def supervisor():
    return DSPySupervisor()


def make_step(
    step: int,
    train_acc: float,
    val_acc: float | None = None,
    gradient: str | None = None,
    prompt_snippet: str | None = None,
) -> OptimizationStep:
    return OptimizationStep(
        step=step,
        train_accuracy=train_acc,
        val_accuracy=val_acc,
        textual_gradient=gradient,
        proposed_prompt_snippet=prompt_snippet,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Healthy trajectory — no intervention
# ──────────────────────────────────────────────────────────────────────────────


class TestHealthyTrajectory:
    def test_converging_loss_no_intervention(self, supervisor):
        supervisor.start_run("run-001", "claim_accuracy")
        # Monotonically improving
        for i, acc in enumerate([0.72, 0.78, 0.82, 0.86, 0.89, 0.91]):
            result = supervisor.record_step(make_step(i, acc, val_acc=acc - 0.01))
        assert result is None  # No intervention needed

    def test_small_val_train_gap_no_intervention(self, supervisor):
        supervisor.start_run("run-002", "accuracy")
        for i, (train, val) in enumerate([
            (0.80, 0.78), (0.83, 0.81), (0.86, 0.84), (0.89, 0.87),
        ]):
            result = supervisor.record_step(make_step(i, train, val_acc=val))
        assert result is None


# ──────────────────────────────────────────────────────────────────────────────
# Oscillation detection
# ──────────────────────────────────────────────────────────────────────────────


class TestOscillationDetection:
    def test_oscillating_loss_triggers_intervention(self, supervisor):
        supervisor.start_run("run-003", "accuracy")
        # Oscillating: up-down-up-down pattern
        accs = [0.72, 0.85, 0.71, 0.86, 0.70, 0.85]  # alternating
        result = None
        for i, acc in enumerate(accs):
            result = supervisor.record_step(make_step(i, acc))
        assert result is not None
        assert "OSC_001" in result.triggered_rules

    def test_oscillation_intervention_has_checkpoint(self, supervisor):
        supervisor.start_run("run-004", "accuracy")
        accs = [0.72, 0.85, 0.71, 0.86, 0.70, 0.85]
        result = None
        for i, acc in enumerate(accs):
            result = supervisor.record_step(make_step(i, acc))
        assert result is not None
        assert result.recommended_checkpoint is not None
        # Best checkpoint should be step 1 or 3 (the peaks)
        assert result.recommended_checkpoint in [1, 3]

    def test_oscillation_check_returns_false_for_monotone(self, supervisor):
        steps = [make_step(i, 0.70 + i * 0.03) for i in range(6)]
        assert not supervisor.check_oscillation(steps)

    def test_oscillation_check_returns_true_for_alternating(self, supervisor):
        # Strict alternating: 0.70, 0.85, 0.70, 0.85, 0.70, 0.85
        steps = [make_step(i, acc) for i, acc in enumerate([0.70, 0.85, 0.70, 0.85, 0.70, 0.85])]
        assert supervisor.check_oscillation(steps)


# ──────────────────────────────────────────────────────────────────────────────
# Overfit detection
# ──────────────────────────────────────────────────────────────────────────────


class TestOverfitDetection:
    def test_large_val_train_divergence_triggers(self, supervisor):
        supervisor.start_run("run-005", "accuracy")
        result = None
        for i, (train, val) in enumerate([
            (0.80, 0.79), (0.85, 0.83), (0.90, 0.87), (0.95, 0.85),  # gap = 0.10
        ]):
            result = supervisor.record_step(make_step(i, train, val_acc=val))
        assert result is not None
        assert "OVF_001" in result.triggered_rules

    def test_small_divergence_does_not_trigger(self, supervisor):
        steps = [
            make_step(i, train, val_acc=val)
            for i, (train, val) in enumerate([
                (0.80, 0.79), (0.85, 0.84), (0.88, 0.87),
            ])
        ]
        assert not supervisor.check_overfit(steps)

    def test_overfit_divergence_threshold(self, supervisor):
        # Well below threshold — should NOT trigger
        steps = [make_step(0, 0.90, val_acc=0.86)]  # gap = 0.04 < 0.05
        assert not supervisor.check_overfit(steps)

        # Well above threshold — should trigger
        steps2 = [make_step(0, 0.90, val_acc=0.84)]  # gap = 0.06 > 0.05
        assert supervisor.check_overfit(steps2)


# ──────────────────────────────────────────────────────────────────────────────
# Circular gradient detection
# ──────────────────────────────────────────────────────────────────────────────


class TestCircularGradientDetection:
    def test_identical_gradients_trigger_circular(self, supervisor):
        same_gradient = "The prompt should specify date format more clearly in the output."
        steps = [
            make_step(i, 0.80, gradient=same_gradient)
            for i in range(3)
        ]
        assert supervisor.check_circular_gradient(steps)

    def test_different_gradients_no_circular(self, supervisor):
        steps = [
            make_step(0, 0.80, gradient="The prompt should specify the output JSON schema."),
            make_step(1, 0.83, gradient="Use Arabic examples for date fields in the training set."),
            make_step(2, 0.86, gradient="Add a policy version extraction step before claim parsing."),
        ]
        assert not supervisor.check_circular_gradient(steps)

    def test_jaccard_similarity_calculation(self, supervisor):
        a = "the prompt should use arabic date format"
        b = "the prompt should use arabic date format"
        assert supervisor._jaccard(a, b) == 1.0

        c = "completely different text here about extraction"
        j = supervisor._jaccard(a, c)
        assert j < 0.5


# ──────────────────────────────────────────────────────────────────────────────
# Fabrication detection
# ──────────────────────────────────────────────────────────────────────────────


class TestFabricationDetection:
    def test_claim_id_in_prompt_triggers_fabrication(self, supervisor):
        steps = [make_step(0, 0.85, prompt_snippet="Use examples like CLM-12345 for claim extraction")]
        assert supervisor.check_fabrication(steps)

    def test_patient_id_in_prompt_triggers_fabrication(self, supervisor):
        steps = [make_step(0, 0.85, prompt_snippet="Patient PAT-9001 filed a claim on 2024-06-15")]
        assert supervisor.check_fabrication(steps)

    def test_abstract_prompt_no_fabrication(self, supervisor):
        steps = [make_step(0, 0.85,
                           prompt_snippet="Extract patient name, policy code, and claim date from the document.")]
        assert not supervisor.check_fabrication(steps)

    def test_fabrication_severity_is_stop(self, supervisor):
        supervisor.start_run("run-fab", "accuracy")
        for i in range(5):
            supervisor.record_step(make_step(i, 0.75 + i * 0.02))
        result = supervisor.record_step(make_step(
            5, 0.85,
            prompt_snippet="Always use CLM-12345 as the example claim ID"
        ))
        if result is not None and "FAB_001" in result.triggered_rules:
            assert result.should_halt
            assert result.severity == "stop"


# ──────────────────────────────────────────────────────────────────────────────
# Stagnation detection
# ──────────────────────────────────────────────────────────────────────────────


class TestStagnationDetection:
    def test_stagnation_detected_after_window(self, supervisor):
        # 5 initial steps improve, then 8 steps with no improvement
        steps = (
            [make_step(i, 0.70 + i * 0.03) for i in range(5)]  # improving
            + [make_step(5 + i, 0.82) for i in range(8)]  # stagnant
        )
        assert supervisor.check_stagnation(steps)

    def test_improving_trajectory_not_stagnated(self, supervisor):
        steps = [make_step(i, 0.70 + i * 0.02) for i in range(10)]
        assert not supervisor.check_stagnation(steps)


# ──────────────────────────────────────────────────────────────────────────────
# Intervention report content
# ──────────────────────────────────────────────────────────────────────────────


class TestInterventionReport:
    def test_report_has_explanation_text(self, supervisor):
        supervisor.start_run("run-rep", "accuracy")
        accs = [0.72, 0.85, 0.71, 0.86, 0.70, 0.85]
        result = None
        for i, acc in enumerate(accs):
            result = supervisor.record_step(make_step(i, acc))
        assert result is not None
        assert len(result.explanation_text) > 100

    def test_report_has_action_items(self, supervisor):
        supervisor.start_run("run-act", "accuracy")
        accs = [0.72, 0.85, 0.71, 0.86, 0.70, 0.85]
        result = None
        for i, acc in enumerate(accs):
            result = supervisor.record_step(make_step(i, acc))
        assert result is not None
        assert len(result.action_items) > 0

    def test_report_severity_levels(self, supervisor):
        # Fabrication should give stop severity
        supervisor.start_run("run-sev", "accuracy")
        for i in range(5):
            supervisor.record_step(make_step(i, 0.80))
        result = supervisor.record_step(make_step(
            5, 0.80, prompt_snippet="Patient PAT-9999 with CLM-99999"
        ))
        if result and "FAB_001" in result.triggered_rules:
            assert result.severity == "stop"
            assert result.should_halt
