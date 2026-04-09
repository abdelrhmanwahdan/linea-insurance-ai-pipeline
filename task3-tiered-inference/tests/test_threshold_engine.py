"""
Tests for ThresholdEngine.
"""
import pytest

from src.traffic_controller.threshold_engine import (
    CalibrationPoint,
    ThresholdConfig,
    ThresholdEngine,
)


@pytest.fixture
def engine():
    return ThresholdEngine()


@pytest.fixture
def tight_budget_config():
    return ThresholdConfig(
        fast_accuracy=0.93,
        vlm_accuracy=0.995,
        cost_fast=0.001,
        cost_vlm=0.025,
        budget_per_doc=0.003,  # very tight
        accuracy_target=0.98,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Calibration
# ──────────────────────────────────────────────────────────────────────────────


class TestCalibration:
    def test_calibration_routes_approx_10pct_to_vlm(self, engine):
        """With errors concentrated in top 10% by score, T should ≈ 0.70."""
        holdout = []
        for i in range(90):
            holdout.append(CalibrationPoint(
                uncertainty_score=i * 0.007,  # 0.0 to 0.63 — mostly easy
                was_error=False,
            ))
        for i in range(10):
            holdout.append(CalibrationPoint(
                uncertainty_score=0.70 + i * 0.025,  # 0.70 to 0.925 — hard, errored
                was_error=True,
            ))

        t = engine.calibrate(holdout, error_capture_target=0.95)
        # T should be around 0.70 (the start of the error cluster)
        assert 0.40 <= t <= 0.90

    def test_calibration_no_errors_sets_high_threshold(self, engine):
        """No errors → send minimum to VLM → T set high."""
        holdout = [
            CalibrationPoint(uncertainty_score=0.5, was_error=False)
            for _ in range(50)
        ]
        t = engine.calibrate(holdout)
        assert t == engine.config.t_max

    def test_calibration_all_errors_sets_low_threshold(self, engine):
        """All errors → route everything to VLM → T set low."""
        holdout = [
            CalibrationPoint(uncertainty_score=float(i) / 100, was_error=True)
            for i in range(100)
        ]
        t = engine.calibrate(holdout, error_capture_target=0.95)
        assert t <= 0.60  # Must capture 95% of errors early

    def test_calibration_respects_bounds(self, engine):
        holdout = [CalibrationPoint(uncertainty_score=0.5, was_error=True)]
        t = engine.calibrate(holdout)
        assert engine.config.t_min <= t <= engine.config.t_max


# ──────────────────────────────────────────────────────────────────────────────
# Dynamic adjustment
# ──────────────────────────────────────────────────────────────────────────────


class TestDynamicAdjustment:
    def test_accuracy_below_target_lowers_threshold(self, engine):
        old_t = engine.threshold
        record = engine.dynamic_adjust(observed_accuracy=0.94)  # below 0.98 target
        # acc < target → delta > 0 → new_T = old_T - delta < old_T
        assert record.new_threshold < old_t

    def test_accuracy_above_target_raises_threshold(self, engine):
        old_t = engine.threshold
        record = engine.dynamic_adjust(observed_accuracy=0.99)  # above 0.98 target
        assert record.new_threshold > old_t

    def test_threshold_stays_in_bounds_when_low(self, engine):
        # Push threshold very low
        for _ in range(50):
            engine.dynamic_adjust(observed_accuracy=0.50)
        assert engine.threshold >= engine.config.t_min

    def test_threshold_stays_in_bounds_when_high(self, engine):
        for _ in range(50):
            engine.dynamic_adjust(observed_accuracy=0.999)
        assert engine.threshold <= engine.config.t_max

    def test_adjustment_magnitude_scales_with_gap(self, engine):
        """Larger accuracy gap → larger threshold adjustment."""
        engine1 = ThresholdEngine()
        engine2 = ThresholdEngine()
        r1 = engine1.dynamic_adjust(0.97)  # Small gap: 0.98 - 0.97 = 0.01
        r2 = engine2.dynamic_adjust(0.90)  # Large gap: 0.98 - 0.90 = 0.08
        assert abs(r2.delta) > abs(r1.delta)

    def test_adjustment_history_grows(self, engine):
        engine.dynamic_adjust(0.95)
        engine.dynamic_adjust(0.96)
        assert len(engine.adjustment_history()) == 2


# ──────────────────────────────────────────────────────────────────────────────
# Constraint evaluation
# ──────────────────────────────────────────────────────────────────────────────


class TestConstraints:
    def test_expected_accuracy_formula(self, engine):
        """A(f) = fast_acc*(1-f) + vlm_acc*f."""
        f = 0.10
        expected = 0.93 * 0.9 + 0.995 * 0.1
        computed = engine.compute_expected_accuracy(f)
        assert abs(computed - expected) < 1e-9

    def test_expected_cost_formula(self, engine):
        f = 0.10
        expected = 0.001 * 0.9 + 0.025 * 0.1
        computed = engine.compute_expected_cost(f)
        assert abs(computed - expected) < 1e-9

    def test_feasibility_report_generous_budget_is_feasible(self):
        # With budget_per_doc=0.025 (allows up to 100% VLM), constraints are compatible
        config = ThresholdConfig(
            fast_accuracy=0.93, vlm_accuracy=0.995,
            cost_fast=0.001, cost_vlm=0.025,
            budget_per_doc=0.025,  # Enough room for the required ~77% VLM
            accuracy_target=0.98,
        )
        engine = ThresholdEngine(config)
        report = engine.feasibility_report()
        assert report["feasible"] is True

    def test_feasibility_report_tight_budget_is_infeasible(self, engine):
        # Default budget ($0.005) only allows ~17% VLM, but 98% target needs ~77% VLM
        report = engine.feasibility_report()
        assert report["feasible"] is False
        assert report["min_vlm_for_accuracy"] > report["max_vlm_for_budget"]

    def test_minimum_vlm_fraction_for_accuracy(self, engine):
        """f* = (0.98 - 0.93) / (0.995 - 0.93) ≈ 0.769"""
        f_star = engine.minimum_vlm_fraction_for_accuracy()
        expected = (0.98 - 0.93) / (0.995 - 0.93)
        assert abs(f_star - expected) < 1e-6

    def test_get_state_returns_correct_vlm_fraction(self, engine):
        engine._threshold = 0.70
        # 3 out of 10 scores are >= 0.70
        scores = [0.20, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
        state = engine.get_state(scores)
        assert abs(state.vlm_fraction - 0.50) < 1e-9

    def test_accuracy_constraint_met_with_high_vlm(self, engine):
        engine._threshold = 0.20
        # ~80% ≥ 0.20 → A(0.80) = 0.93*0.20 + 0.995*0.80 ≈ 0.982 ≥ 0.98
        scores = [0.75] * 80 + [0.10] * 20
        state = engine.get_state(scores)
        assert state.accuracy_constraint_met

    def test_accuracy_constraint_not_met_with_low_vlm(self, engine):
        engine._threshold = 0.70
        # 10% VLM → A(0.10) = 0.93*0.9 + 0.995*0.1 ≈ 0.9365 < 0.98
        scores = [0.75] * 10 + [0.30] * 90
        state = engine.get_state(scores)
        assert not state.accuracy_constraint_met
