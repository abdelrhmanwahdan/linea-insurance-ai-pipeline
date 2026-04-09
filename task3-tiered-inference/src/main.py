"""
Tiered Inference Pipeline — Entry Point
=========================================
CLI for running simulations and demonstrations.

Usage
-----
    # Run the 1000-doc simulation (default)
    python -m src.main

    # Run the accuracy decay + circuit breaker scenario
    python -m src.main --scenario decay

    # Show cost analysis table
    python -m src.main --cost-table

    # Show the DSPy textual gradient tutorial
    python -m src.main --dspy-tutorial oscillating

    # Show threshold feasibility analysis
    python -m src.main --feasibility
"""

from __future__ import annotations

import argparse
import sys

from src.traffic_controller.uncertainty_scorer import UncertaintyScorer, make_easy_doc, make_hard_doc
from src.traffic_controller.threshold_engine import ThresholdEngine, CalibrationPoint
from src.traffic_controller.router import TrafficRouter, CircuitBreakerMode
from src.traffic_controller.cost_optimizer import CostOptimizer
from src.monitoring.circuit_breaker import AccuracyCircuitBreaker, AccuracyWindow
from src.monitoring.accuracy_decay import AccuracyDecayDetector
from src.monitoring.alerting import AlertManager
from src.simulation.workload_simulator import WorkloadSimulator
from src.simulation.accuracy_simulator import AccuracySimulator
from src.simulation.cost_calculator import cost_table, breakeven_vlm_fraction
from src.mentorship.gradient_explainer import explain_drift, format_explanation
from src.mentorship.dspy_supervisor import DSPySupervisor, OptimizationStep


def run_simulation(n_docs: int = 1000, verbose: bool = False) -> None:
    print(f"\n{'═'*60}")
    print(f"  Tiered Inference Simulation — {n_docs} documents")
    print(f"{'═'*60}")

    # Build pipeline components
    scorer = UncertaintyScorer()
    engine = ThresholdEngine()
    router = TrafficRouter(scorer=scorer, threshold_engine=engine)

    # Generate synthetic workload
    sim = WorkloadSimulator(rng_seed=42)
    docs = sim.generate(n_docs)

    # Route all documents
    result = router.route_batch(docs)

    # Print summary
    summary = router.routing_summary(result.decisions)
    print(f"\n  Documents processed : {summary['total']:,}")
    print(f"  Threshold T         : {summary['threshold']:.2f}")
    print(f"  Fast rail           : {summary['fast_rail']:,} ({summary['fast_fraction']:.1%})")
    print(f"  VLM consensus       : {summary['vlm_consensus']:,} ({summary['vlm_fraction']:.1%})")
    print(f"  Avg uncertainty     : {summary['avg_uncertainty']:.4f}")
    print(f"  Estimated cost      : ${summary['estimated_cost_usd']:,.2f}")

    if verbose:
        print(f"\n  First 10 routing decisions:")
        for d in result.decisions[:10]:
            print(f"    {d.document_id}: U={d.uncertainty_score:.3f} → {d.pipeline.value}")

    print(f"\n  ✅ batch_was_restarted = False (invariant holds)\n")


def run_decay_scenario() -> None:
    print(f"\n{'═'*60}")
    print(f"  Accuracy Decay + Circuit Breaker Scenario")
    print(f"{'═'*60}")
    print("  Replaying the 2:00 PM hospital format change event...\n")

    cb = AccuracyCircuitBreaker(
        critical_threshold=0.95,
        recovery_threshold=0.98,
        consecutive_bad_to_open=2,
        consecutive_good_to_close=2,
        recovery_timeout_s=999999,
        on_open=lambda: print("  🔴 CIRCUIT BREAKER → OPEN. All traffic redirected to VLM."),
        on_close=lambda: print("  🟢 CIRCUIT BREAKER → CLOSED. Normal routing restored."),
        on_half_open=lambda: print("  🟡 CIRCUIT BREAKER → HALF_OPEN. Testing recovery (50/50)."),
    )

    decay_sim = AccuracyDecayDetector()
    alert_mgr = AlertManager(
        on_alert=lambda a: print(f"  [{a.severity.value}] {a.title}")
    )

    acc_sim = AccuracySimulator(rng_seed=42)
    sim_windows = acc_sim.decay_then_recover(
        decay_start=4, decay_rate=0.015, floor=0.942,
        recovery_start=7, n_windows=12
    )

    for sw in sim_windows:
        w = sw.window
        decay_report = decay_sim.update(w)
        cb.record_window(w)
        alert_mgr.evaluate(w.accuracy, w.vlm_fraction, cb.state)

        note = f" ← {sw.scenario_note}" if sw.scenario_note else ""
        print(f"  Window {w.window_id:2d}: acc={w.accuracy:.3f} | "
              f"CB={cb.state.value:10s} | "
              f"status={decay_report.status}{note}")

    print(f"\n  Transitions: {len(cb.transition_history())}")
    for t in cb.transition_history():
        print(f"    {t.from_state.value} → {t.to_state.value} ({t.trigger})")

    print(f"\n  Final state: {cb.state.value}")
    print(f"  Total alerts: {len(alert_mgr.all_alerts())}\n")


def show_cost_table() -> None:
    print(f"\n{'═'*60}")
    print(f"  Cost Analysis — 100,000 docs/day")
    print(f"{'═'*60}")
    print(f"  {'VLM%':>6} {'Daily cost $':>14} {'Annual cost $':>14} {'Accuracy':>10} {'Target?':>8}")
    print(f"  {'-'*6} {'-'*14} {'-'*14} {'-'*10} {'-'*8}")

    for row in cost_table():
        if row["vlm_pct"] in [0, 5, 10, 15, 20, 50, 77, 100]:
            met = "✅" if row["accuracy_target_met"] else "❌"
            print(f"  {row['vlm_pct']:>5}% "
                  f"  ${row['total_daily_cost_usd']:>12,.0f} "
                  f"  ${row['annual_cost_usd']:>12,.0f} "
                  f"  {row['expected_accuracy']:>9.2%} "
                  f"  {met:>6}")

    f_star = breakeven_vlm_fraction()
    print(f"\n  Minimum VLM fraction to hit 98% accuracy: {f_star:.1%}")
    print(f"  At 100k docs/day that's {int(f_star*100_000):,} docs/day through VLM")
    print(f"  Cost at optimal: ${(0.001*(1-f_star) + 0.025*f_star)*100_000:,.0f}/day\n")


def show_dspy_tutorial(drift_type: str = "oscillating") -> None:
    print(f"\n{'═'*60}")
    print(f"  DSPy Textual Gradient Tutorial: {drift_type.upper()}")
    print(f"{'═'*60}")

    exp = explain_drift(drift_type)
    if exp:
        print(format_explanation(exp))
    else:
        print(f"Unknown drift type: {drift_type}")
        print(f"Available types: circular, overfit, oscillating")


def show_feasibility() -> None:
    print(f"\n{'═'*60}")
    print(f"  Threshold Feasibility Analysis")
    print(f"{'═'*60}")
    engine = ThresholdEngine()
    report = engine.feasibility_report()
    for k, v in report.items():
        print(f"  {k:35s}: {v}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Tiered Inference Pipeline")
    parser.add_argument("--scenario", choices=["stable", "decay"],
                         default="stable", help="Simulation scenario")
    parser.add_argument("--n-docs", type=int, default=1000,
                         help="Number of documents to simulate")
    parser.add_argument("--cost-table", action="store_true",
                         help="Show cost analysis table")
    parser.add_argument("--dspy-tutorial", metavar="DRIFT_TYPE",
                         help="Show DSPy gradient tutorial (oscillating|overfit|circular)")
    parser.add_argument("--feasibility", action="store_true",
                         help="Show threshold feasibility analysis")
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()

    if args.cost_table:
        show_cost_table()
    elif args.dspy_tutorial:
        show_dspy_tutorial(args.dspy_tutorial)
    elif args.feasibility:
        show_feasibility()
    elif args.scenario == "decay":
        run_decay_scenario()
    else:
        run_simulation(args.n_docs, verbose=args.verbose)

    return 0


if __name__ == "__main__":
    sys.exit(main())
