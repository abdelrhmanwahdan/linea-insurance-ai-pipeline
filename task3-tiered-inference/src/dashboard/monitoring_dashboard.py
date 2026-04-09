"""
Real-time Accuracy & Cost Monitoring Dashboard
===============================================
Streamlit app with:
  Tab 1 — Live Metrics       : accuracy gauge, cost, routing ratio
  Tab 2 — Circuit Breaker    : current state, transition history
  Tab 3 — Simulation Controls: inject decay, change threshold
  Tab 4 — Cost Analysis      : 100k docs/day cost table at different VLM ratios
  Tab 5 — DSPy Mentor        : replay an optimization trajectory and see interventions

Run with:
    streamlit run src/dashboard/monitoring_dashboard.py
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Tiered Inference Monitor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Synthetic data
# ──────────────────────────────────────────────────────────────────────────────

_FIXTURE_DIR = Path(__file__).parent.parent.parent / "tests" / "fixtures"

_DECAY_SCENARIO = None
_decay_path = _FIXTURE_DIR / "decay_scenario.json"
if _decay_path.exists():
    with open(_decay_path) as f:
        _DECAY_SCENARIO = json.load(f)


def _load_metric_series(scenario: str = "stable") -> List[Dict[str, Any]]:
    random.seed(42)
    if scenario == "decay" and _DECAY_SCENARIO:
        return _DECAY_SCENARIO["windows"]

    base_acc = 0.987 if scenario == "stable" else 0.960
    series = []
    for i in range(20):
        if scenario == "decay" and i >= 10:
            acc = max(0.930, base_acc - (i - 10) * 0.010)
        else:
            acc = base_acc + random.gauss(0, 0.003)
            acc = max(0.90, min(0.999, acc))
        series.append({
            "window_id": i + 1,
            "timestamp_label": f"{13 + i // 4}:{(i % 4) * 15:02d}",
            "accuracy": round(acc, 4),
            "vlm_ratio": round(0.10 + abs(random.gauss(0, 0.02)), 4),
            "avg_uncertainty": round(0.38 + random.gauss(0, 0.03), 4),
            "doc_count": 1250 + random.randint(-50, 50),
            "alert_level": "CRITICAL" if acc < 0.95 else "WARNING" if acc < 0.96 else "OK",
        })
    return series


def _make_transitions():
    return [
        {"from": "CLOSED", "to": "OPEN", "trigger": "accuracy_below_critical × 2",
         "time": "14:15", "accuracy": 0.942},
        {"from": "OPEN", "to": "HALF_OPEN", "trigger": "post_mortem_complete",
         "time": "14:45", "accuracy": None},
        {"from": "HALF_OPEN", "to": "CLOSED", "trigger": "recovery_confirmed × 2",
         "time": "15:15", "accuracy": 0.985},
    ]


def _cost_table():
    rows = []
    for pct in range(0, 105, 5):
        f = pct / 100
        acc = 0.93 * (1 - f) + 0.995 * f
        cost = 0.001 * (1 - f) * 100_000 + 0.025 * f * 100_000
        rows.append({
            "VLM %": pct,
            "Fast Rail docs": int(100_000 * (1 - f)),
            "VLM docs": int(100_000 * f),
            "Daily cost $": round(cost, 0),
            "Annual cost $": round(cost * 365, 0),
            "Expected accuracy": round(acc, 4),
            "Meets 98% target": "✅" if acc >= 0.98 else "❌",
        })
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📊 Tiered Inference")
    st.caption("Accuracy · Cost · Routing · Circuit Breaker")
    st.divider()

    scenario = st.selectbox(
        "Data scenario",
        ["stable", "decay", "decay_scenario_file"],
        index=0,
    )
    threshold_t = st.slider("Routing threshold T", 0.40, 0.90, 0.70, step=0.01)
    docs_per_day = st.number_input("Docs/day", min_value=1000, max_value=500_000,
                                    value=100_000, step=5000)

    st.divider()
    st.subheader("Cost Preview")
    vlm_f = threshold_t  # Approximation: fraction near T
    daily = (1 - 0.10) * 0.001 * docs_per_day + 0.10 * 0.025 * docs_per_day
    all_vlm = 0.025 * docs_per_day
    st.metric("Daily cost (10% VLM)", f"${daily:,.0f}")
    st.metric("vs. 100% VLM baseline", f"${all_vlm:,.0f}", delta=f"-${all_vlm-daily:,.0f}")

# ──────────────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Live Metrics",
    "⚡ Circuit Breaker",
    "🧪 Simulation",
    "💰 Cost Analysis",
    "🎓 DSPy Mentor",
])

# ─── TAB 1: LIVE METRICS ─────────────────────────────────────────────────────

with tab1:
    st.header("Accuracy & Routing Metrics")

    sc = "decay" if scenario == "decay_scenario_file" else scenario
    windows = _load_metric_series(sc)
    latest = windows[-1]

    acc_val = latest["accuracy"]
    vlm_val = latest["vlm_ratio"]
    u_val = latest["avg_uncertainty"]

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    delta_acc = round(acc_val - windows[-2]["accuracy"], 4) if len(windows) > 1 else 0.0
    c1.metric("Latest accuracy", f"{acc_val:.2%}",
              delta=f"{delta_acc:+.2%}", delta_color="normal")
    c2.metric("VLM ratio", f"{vlm_val:.1%}", delta=f"target: 10%")
    c3.metric("Avg uncertainty", f"{u_val:.3f}", delta=None)
    c4.metric("Docs processed (latest window)", f"{latest['doc_count']:,}")

    st.divider()

    # Accuracy chart
    st.subheader("Accuracy over time")
    acc_data = {w["timestamp_label"]: w["accuracy"] for w in windows}
    st.line_chart(acc_data)

    # Alert annotations
    alerts = [w for w in windows if w["alert_level"] != "OK"]
    if alerts:
        st.warning(f"⚠️ {len(alerts)} alert window(s) detected")
        for a in alerts:
            sev_icon = "🔴" if a["alert_level"] == "CRITICAL" else "🟡"
            st.write(f"{sev_icon} Window {a['window_id']} @ {a['timestamp_label']}: "
                     f"acc={a['accuracy']:.2%} ({a['alert_level']})")
    else:
        st.success("✅ All accuracy windows are within target")

    st.divider()

    # VLM routing chart
    st.subheader("VLM routing ratio")
    vlm_data = {w["timestamp_label"]: w["vlm_ratio"] for w in windows}
    st.area_chart(vlm_data)
    st.caption("Target: ~10% (±5%). Spikes indicate high-uncertainty batches or CB overrides.")


# ─── TAB 2: CIRCUIT BREAKER ──────────────────────────────────────────────────

with tab2:
    st.header("Circuit Breaker")

    # Determine CB state from scenario
    crit_windows = sum(1 for w in windows if w["accuracy"] < 0.95)
    if crit_windows >= 2:
        cb_state = "OPEN"
        cb_color = "🔴"
    elif crit_windows == 1:
        cb_state = "CLOSED (warning)"
        cb_color = "🟡"
    else:
        cb_state = "CLOSED"
        cb_color = "🟢"

    c1, c2, c3 = st.columns(3)
    c1.metric("Current state", f"{cb_color} {cb_state}")
    c2.metric("Critical windows", crit_windows, delta=f"threshold: 2")
    c3.metric("Recovery threshold", "98%")

    st.divider()
    st.subheader("State transition diagram")
    st.info(
        "```\n"
        "CLOSED ──(acc < 95% × 2)──► OPEN ──(30min / manual)──► HALF_OPEN\n"
        "  ▲                                                          │\n"
        "  └────────────(acc ≥ 98% × 2)─────────────────────────────┘\n"
        "```"
    )

    if scenario == "decay" or scenario == "decay_scenario_file":
        st.subheader("2:00 PM Scenario Replay")
        transitions = _make_transitions()
        for t in transitions:
            icon = {"OPEN": "🔴", "HALF_OPEN": "🟡", "CLOSED": "🟢"}.get(t["to"], "⚪")
            st.write(
                f"**{t['time']}**: {t['from']} → {icon} {t['to']} "
                f"| trigger: `{t['trigger']}`"
                + (f" | acc: {t['accuracy']:.2%}" if t["accuracy"] else "")
            )

        if _DECAY_SCENARIO:
            st.divider()
            resolution = _DECAY_SCENARIO.get("resolution", {})
            st.success(
                f"**Resolution**: {resolution.get('root_cause', '')}\n\n"
                f"New rule generated: `{resolution.get('new_rule_generated', '')}`\n\n"
                f"New threshold: **T = {resolution.get('new_threshold', '')}**\n\n"
                f"`batch_was_restarted: {resolution.get('batch_was_restarted', False)}`"
            )


# ─── TAB 3: SIMULATION CONTROLS ──────────────────────────────────────────────

with tab3:
    st.header("Simulation Controls")
    st.caption("Inject accuracy events and observe pipeline response")

    col1, col2 = st.columns(2)
    with col1:
        inject_type = st.selectbox(
            "Inject event",
            ["None", "Accuracy decay (gradual)", "Sudden drop at window 5",
             "Hospital format change (spec scenario)"],
        )
        inject_btn = st.button("Run simulation")

    with col2:
        n_docs = st.slider("Simulated docs", 100, 5000, 1000, step=100)
        noise_level = st.slider("OCR noise level", 0.0, 1.0, 0.3)

    if inject_btn:
        st.subheader("Simulation output")

        # Import and run simulator
        try:
            from src.simulation.workload_simulator import WorkloadSimulator
            from src.traffic_controller.uncertainty_scorer import UncertaintyScorer
            from src.traffic_controller.threshold_engine import ThresholdEngine
            from src.traffic_controller.router import TrafficRouter

            sim = WorkloadSimulator(rng_seed=42)
            docs = sim.generate(n_docs)
            scorer = UncertaintyScorer()
            engine = ThresholdEngine()
            engine._threshold = threshold_t
            router = TrafficRouter(scorer=scorer, threshold_engine=engine)
            batch = router.route_batch(docs)

            c1, c2, c3 = st.columns(3)
            c1.metric("Fast rail", batch.fast_rail_count,
                       delta=f"{batch.fast_rail_fraction:.0%}")
            c2.metric("VLM consensus", batch.vlm_consensus_count,
                       delta=f"{batch.vlm_fraction:.0%}")
            c3.metric("Est. cost", f"${batch.estimated_cost:,.2f}")

            u_scores = [d.uncertainty_score for d in batch.decisions]
            st.line_chart({"Uncertainty score": {str(i): u for i, u in enumerate(u_scores[:100])}})
        except Exception as e:
            st.error(f"Simulation error: {e}")


# ─── TAB 4: COST ANALYSIS ────────────────────────────────────────────────────

with tab4:
    st.header("Cost Analysis — 100k docs/day")
    st.caption("Cost and accuracy at different VLM routing ratios")

    table = _cost_table()
    st.dataframe(table, use_container_width=True)

    st.divider()

    # Highlight key rows
    st.subheader("Key comparison points")
    key = [r for r in table if r["VLM %"] in (0, 10, 20, 77, 100)]
    for r in key:
        st.metric(
            label=f"{r['VLM %']}% VLM",
            value=f"${r['Daily cost $']:,.0f}/day",
            delta=f"acc: {r['Expected accuracy']:.1%} {r['Meets 98% target']}",
        )

    st.divider()
    st.subheader("Insight")
    st.info(
        "**Routing just 10% to VLM costs $340/day** vs $2,500/day for 100% VLM — "
        "a 7.4× saving. But 10% VLM only achieves 93.65% accuracy (target: 98%). "
        "The threshold must be calibrated so the 10% captures the error-prone docs."
    )


# ─── TAB 5: DSPy MENTOR ──────────────────────────────────────────────────────

with tab5:
    st.header("DSPy Optimization Mentor")
    st.caption("Replay a DSPy optimization run and see where the supervisor intervenes")

    col1, col2 = st.columns(2)
    with col1:
        scenario_type = st.selectbox(
            "Optimization scenario",
            ["healthy_converging", "oscillating_loss", "overfitting",
             "circular_gradients", "stagnation"],
        )
    with col2:
        n_steps = st.slider("Optimization steps", 4, 15, 8)

    if st.button("Analyze trajectory"):
        try:
            from src.mentorship.dspy_supervisor import DSPySupervisor, OptimizationStep

            sup = DSPySupervisor()
            sup.start_run("demo-run", "claim_accuracy")

            # Generate scenario trajectory
            steps_data = []
            if scenario_type == "healthy_converging":
                for i in range(n_steps):
                    steps_data.append((0.70 + i * 0.025, 0.70 + i * 0.022, None))
            elif scenario_type == "oscillating_loss":
                accs = [0.72, 0.85, 0.71, 0.86, 0.70, 0.85, 0.69, 0.87][:n_steps]
                for acc in accs:
                    steps_data.append((acc, acc - 0.01, None))
            elif scenario_type == "overfitting":
                for i in range(n_steps):
                    train = 0.75 + i * 0.025
                    val = 0.75 + i * 0.010  # val improves slower → diverges
                    steps_data.append((train, val, None))
            elif scenario_type == "circular_gradients":
                grad = "The prompt should specify date format more clearly in the output fields."
                for i in range(n_steps):
                    steps_data.append((0.78 + i * 0.002, 0.77 + i * 0.002, grad))
            elif scenario_type == "stagnation":
                for i in range(4):
                    steps_data.append((0.70 + i * 0.04, None, None))
                for i in range(n_steps - 4):
                    steps_data.append((0.86 + random.gauss(0, 0.005), None, None))

            last_report = None
            for i, (train, val, grad) in enumerate(steps_data):
                s = OptimizationStep(
                    step=i,
                    train_accuracy=min(1.0, max(0.0, train)),
                    val_accuracy=min(1.0, max(0.0, val)) if val is not None else None,
                    textual_gradient=grad,
                )
                report = sup.record_step(s)
                if report:
                    last_report = report

            # Display trajectory
            st.subheader("Optimization trajectory")
            chart_data = {
                "train": {str(i): d[0] for i, d in enumerate(steps_data)},
                "val": {str(i): d[1] for i, d in enumerate(steps_data) if d[1]},
            }
            st.line_chart(chart_data)

            if last_report:
                sev_color = {"advisory": "🟡", "required": "🟠", "stop": "🔴"}.get(
                    last_report.severity, "⚪"
                )
                st.warning(
                    f"{sev_color} **Intervention required** "
                    f"(severity: {last_report.severity.upper()})"
                )
                st.write(f"**Rules triggered**: {', '.join(last_report.triggered_rules)}")
                if last_report.recommended_checkpoint is not None:
                    st.write(f"**Revert to**: step {last_report.recommended_checkpoint}")

                st.subheader("Action items")
                for j, item in enumerate(last_report.action_items):
                    st.write(f"{j+1}. {item}")

                with st.expander("Full gradient math explanation"):
                    st.code(last_report.explanation_text, language=None)
            else:
                st.success("✅ Trajectory is healthy — no intervention needed.")

        except Exception as e:
            st.error(f"Error: {e}")
