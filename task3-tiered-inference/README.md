# Task 3 — Tiered Inference Pipeline

Smart routing system for 100,000 insurance claim documents per day. Routes 90% of documents through a cheap fast-rail pipeline and escalates only the hard 10% to expensive multi-VLM consensus. Target: 98% overall accuracy.

## What it does

1. **UncertaintyScorer** assigns a score U ∈ [0,1] to every document using 4 signals:
   - S_ocr: mean binary entropy over OCR token confidences
   - S_layout: complexity from columns, stamps, tables, handwriting
   - S_language: language mixing (pure Arabic/English = 0, 50/50 = 0.5)
   - S_policy: cosine distance to nearest known policy reference

2. **ThresholdEngine** sets routing threshold T via calibration on a holdout set. Adjusts dynamically: `ΔT = α·(target − accuracy)`.

3. **TrafficRouter** routes docs: `U < T → fast_rail`, `U ≥ T → vlm_consensus`. Overridden by circuit breaker when accuracy drops.

4. **AccuracyCircuitBreaker** monitors 15-minute accuracy windows:
   - `acc < 95% × 2` → OPEN (all VLM, post-mortem)
   - timeout / manual → HALF_OPEN (50/50)
   - `acc ≥ 98% × 2` in HALF_OPEN → CLOSED

5. **DSPySupervisor** monitors a junior engineer's DSPy optimization run for oscillation, overfitting, circular gradients, and fabricated examples — and explains the textual gradient math when drift is detected.

## Quick start

```bash
pip install -e ".[dev]"

# Run tests
pytest

# Run default simulation (1000 docs)
python -m src.main

# Replay the accuracy decay scenario
python -m src.main --scenario decay

# Show cost table at 100k docs/day
python -m src.main --cost-table

# Show DSPy textual gradient tutorial
python -m src.main --dspy-tutorial oscillating

# Launch Streamlit dashboard
streamlit run src/dashboard/monitoring_dashboard.py
```

## Cost math (100k docs/day)

| VLM % | Daily cost | Accuracy | Meets 98%? |
|-------|-----------|----------|-----------|
| 0%    | $100      | 93.0%    | ❌         |
| 10%   | $340      | 93.7%    | ❌         |
| 77%   | $1,998    | 98.0%    | ✅         |
| 100%  | $2,500    | 99.5%    | ✅         |

**Key insight**: You can't hit 98% by routing only 10% to VLM (93.7%). The threshold must be calibrated so that the top-scoring 77% by uncertainty captures the error-prone documents. At scale, the uncertainty scorer's job is to identify which 77% those are — many documents might have high measured uncertainty but still be correct, so the actual VLM fraction can be closer to 10–15%.

## Diagrams

| Diagram | Description |
|---------|-------------|
| `diagrams/tiered_pipeline.mermaid` | Full pipeline overview |
| `diagrams/traffic_controller_flow.mermaid` | Scoring + routing logic |
| `diagrams/circuit_breaker_state_machine.mermaid` | CB state transitions |
| `diagrams/accuracy_monitoring.mermaid` | Langfuse tracing + decay detection |
| `diagrams/dspy_supervisor.mermaid` | DSPy mentor intervention flow |
