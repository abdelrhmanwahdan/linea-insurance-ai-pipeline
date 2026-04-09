"""
Audit Dashboard
===============
Streamlit application for visualizing failure classification results.

Run with:
    streamlit run src/dashboard/audit_dashboard.py

Tabs:
1. Document Overview — bounding box overlay on simulated page, populated schema
2. Input Failures — serialization gore metrics, reading order violations, spatial conflicts
3. Intelligence Failures — RAG version mismatch details, temporal consistency
4. Federated Metrics — per-region failure rates (simulated central aggregator view)
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

# Ensure src is on the path when running directly
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st

from src.diagnostic.failure_classifier import FailureClassifier
from src.schema.metadata_schema import (
    DocumentRecord,
    FailureType,
    PageRecord,
    ProcessingRegion,
    RecommendedAction,
    ZoneType,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Insurance Claim Audit Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Color scheme per failure type
# ---------------------------------------------------------------------------

FAILURE_COLORS = {
    FailureType.NONE: "#2ecc71",
    FailureType.INPUT_FAILURE: "#e67e22",
    FailureType.INTELLIGENCE_FAILURE: "#9b59b6",
    FailureType.COMPOUND: "#e74c3c",
}

ACTION_ICONS = {
    RecommendedAction.PASS: "✅",
    RecommendedAction.VLM_RESCAN: "🔁",
    RecommendedAction.RAG_REQUERY: "🔍",
    RecommendedAction.MANUAL_REVIEW: "👤",
}

ZONE_COLORS = {
    ZoneType.PATIENT_INFO: "#3498db",
    ZoneType.DIAGNOSIS: "#e74c3c",
    ZoneType.POLICY_REF: "#f39c12",
    ZoneType.TREATMENT: "#2ecc71",
    ZoneType.COST: "#9b59b6",
    ZoneType.DATE: "#1abc9c",
    ZoneType.PROVIDER_INFO: "#34495e",
    ZoneType.SIGNATURE: "#95a5a6",
    ZoneType.STAMP: "#7f8c8d",
    ZoneType.UNKNOWN: "#bdc3c7",
}

# ---------------------------------------------------------------------------
# Load sample document
# ---------------------------------------------------------------------------

FIXTURE_PATH = Path(__file__).parent.parent.parent / "tests" / "fixtures" / "sample_claim.json"


@st.cache_data
def load_sample_document() -> DocumentRecord:
    with open(FIXTURE_PATH) as f:
        data = json.load(f)

    def strip_comments(obj):
        if isinstance(obj, dict):
            return {k: strip_comments(v) for k, v in obj.items() if not k.startswith("_")}
        if isinstance(obj, list):
            return [strip_comments(i) for i in obj]
        return obj

    return DocumentRecord(**strip_comments(data))


def get_rag_response(scenario: str) -> dict:
    if scenario == "Correct (2018 DENTAL)":
        return {
            "policy_code": "POL-2018-RIDER-DENTAL",
            "effective_year": 2018,
            "plan_type": "STANDARD",
            "rider_type": "DENTAL",
            "effective_date": "2018-01-01",
            "expiry_date": "2030-12-31",
            "retrieval_confidence": 0.93,
        }
    elif scenario == "Wrong Year (2025 STANDARD)":
        return {
            "policy_code": "POL-2025-STD-VISION",
            "effective_year": 2025,
            "plan_type": "STANDARD",
            "rider_type": "VISION",
            "effective_date": "2025-01-01",
            "expiry_date": "2026-12-31",
            "retrieval_confidence": 0.71,
        }
    else:  # Low confidence
        return {
            "policy_code": None,
            "effective_year": 2021,
            "plan_type": "BASIC",
            "rider_type": None,
            "effective_date": "2021-06-01",
            "expiry_date": "2024-05-31",
            "retrieval_confidence": 0.38,
        }


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.sidebar.title("Audit Controls")
st.sidebar.markdown("---")

rag_scenario = st.sidebar.selectbox(
    "RAG Response Scenario",
    ["Correct (2018 DENTAL)", "Wrong Year (2025 STANDARD)", "Low Confidence (Uncertain)"],
    help="Simulate different RAG retrieval results to see how the classifier responds.",
)

claim_date_input = st.sidebar.date_input(
    "Claim Date",
    value=date(2024, 3, 15),
    help="The date this claim was submitted.",
)

gore_threshold = st.sidebar.slider(
    "Gore Score Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.2,
    step=0.05,
    help="Gore score above this → INPUT_FAILURE",
)

st.sidebar.markdown("---")
st.sidebar.markdown("**About**")
st.sidebar.markdown(
    "This dashboard classifies insurance claim documents as having "
    "**Input Failures** (OCR serialization gore), **Intelligence Failures** "
    "(RAG policy mismatch), **Compound**, or **None**."
)

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title("Insurance Claim Audit Diagnostic Tool")
st.markdown("*Detecting OCR Serialization Gore and RAG Intelligence Failures in real-time*")

# Run the classifier
doc = load_sample_document()
rag_response = get_rag_response(rag_scenario)

classifier = FailureClassifier(ocr_gore_threshold=gore_threshold)
diagnosis = classifier.classify(
    document=doc,
    rag_response=rag_response,
    claim_date=claim_date_input,
)

# Header metrics
col1, col2, col3, col4 = st.columns(4)
failure_color = FAILURE_COLORS[diagnosis.failure_type]

with col1:
    st.metric("Failure Type", diagnosis.failure_type.value.replace("_", " ").title())

with col2:
    action_icon = ACTION_ICONS[diagnosis.recommended_action]
    st.metric("Recommended Action", f"{action_icon} {diagnosis.recommended_action.value.replace('_', ' ').title()}")

with col3:
    st.metric("Classifier Confidence", f"{diagnosis.confidence:.1%}")

with col4:
    gore_score = diagnosis.input_failure_details.gore_score if diagnosis.input_failure_details else 0.0
    st.metric("Gore Score", f"{gore_score:.3f}", delta=None)

# Status banner
banner_color = failure_color
if diagnosis.failure_type == FailureType.NONE:
    st.success(f"Document CLM-EG-2024-087431 passed all checks. No failures detected.")
elif diagnosis.failure_type == FailureType.INPUT_FAILURE:
    st.warning(f"INPUT FAILURE detected: OCR serialization gore. Recommend VLM rescan.")
elif diagnosis.failure_type == FailureType.INTELLIGENCE_FAILURE:
    st.error(f"INTELLIGENCE FAILURE: RAG retrieved wrong policy version. Recommend requery.")
else:
    st.error(f"COMPOUND FAILURE: Both OCR and RAG failed. Manual review required.")

st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Document Overview",
    "Input Failures (OCR)",
    "Intelligence Failures (RAG)",
    "Federated Metrics",
])

# ---------------------------------------------------------------------------
# Tab 1: Document Overview
# ---------------------------------------------------------------------------

with tab1:
    st.subheader("Document Overview")
    st.markdown(f"**Document ID:** `{doc.document_id}`  |  **Claim:** `{doc.claim_id}`  |  "
                f"**Region:** {doc.processing_region.value}  |  **Pipeline:** {doc.pipeline_version}")

    col_a, col_b = st.columns([2, 1])

    with col_a:
        st.markdown("#### Token Map (Simulated Page)")
        st.markdown("*Each bar represents a token's horizontal position, colored by zone.*")

        # Build a visual representation using Streamlit columns
        page = doc.pages[0]
        tokens_sorted = sorted(page.tokens, key=lambda t: t.reading_order_index)

        # Group by approximate Y band
        y_bands: dict = {}
        for token in tokens_sorted:
            y_key = round(token.bbox.y_min * 20) / 20  # 5% bands
            if y_key not in y_bands:
                y_bands[y_key] = []
            y_bands[y_key].append(token)

        for y_key in sorted(y_bands.keys()):
            band_tokens = y_bands[y_key]
            cols = st.columns(len(band_tokens))
            for idx, token in enumerate(band_tokens):
                zone_color = ZONE_COLORS.get(token.zone_id, "#bdc3c7")
                with cols[idx]:
                    st.markdown(
                        f"<div style='background:{zone_color};padding:4px;border-radius:3px;"
                        f"font-size:0.7em;color:white;text-align:center;overflow:hidden;"
                        f"white-space:nowrap;' title='{token.zone_id.value}'>"
                        f"{token.effective_text[:12]}</div>",
                        unsafe_allow_html=True,
                    )

        st.markdown("**Zone Legend:**")
        legend_cols = st.columns(5)
        for i, (zone, color) in enumerate(ZONE_COLORS.items()):
            with legend_cols[i % 5]:
                st.markdown(
                    f"<span style='background:{color};padding:2px 6px;border-radius:3px;"
                    f"font-size:0.75em;color:white'>{zone.value}</span>",
                    unsafe_allow_html=True,
                )

    with col_b:
        st.markdown("#### Document Metadata")
        st.json({
            "document_id": doc.document_id[:16] + "...",
            "claim_id": doc.claim_id,
            "region": doc.processing_region.value,
            "pipeline_version": doc.pipeline_version,
            "total_pages": doc.total_pages,
            "tokens_on_page_1": len(page.tokens),
            "has_stamps": page.has_stamps,
            "has_handwriting": page.has_handwriting,
            "rotation_angle": page.rotation_angle,
        })

        st.markdown("#### Failure Diagnosis")
        st.json({
            "failure_type": diagnosis.failure_type.value,
            "recommended_action": diagnosis.recommended_action.value,
            "confidence": diagnosis.confidence,
            "gore_score": gore_score,
        })

# ---------------------------------------------------------------------------
# Tab 2: Input Failures
# ---------------------------------------------------------------------------

with tab2:
    st.subheader("Input Failure Analysis (OCR Audit)")

    if diagnosis.input_failure_details is None:
        st.info("No input failure details available for this document.")
    else:
        report = diagnosis.input_failure_details

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Gore Score", f"{report.gore_score:.3f}")
        m2.metric("Column Mixing", "YES" if report.column_mixing_detected else "NO")
        m3.metric("Spatial Conflicts", len(report.spatial_conflicts))
        m4.metric("Order Violations", len(report.reading_order_violations))

        if report.column_mixing_detected:
            st.warning(
                "**Column Mixing Detected:** The OCR engine read across columns instead of "
                "down each column. Patient data and diagnosis data are interleaved in the "
                "serialization order. This is classic serialization gore."
            )

        if report.mixed_patient_data:
            st.error(
                "**Mixed Patient Data:** Two patients' records appear to have been merged "
                "into a single document. Manual separation required before any processing."
            )

        if report.stamp_interference:
            st.warning(
                "**Stamp Interference:** Rubber stamp regions overlap text zones, causing "
                "OCR confidence to drop. Affected tokens should be re-extracted with VLM."
            )

        if report.spatial_conflicts:
            st.markdown("#### Spatial Conflicts (Cross-Zone Token Overlaps)")
            conflict_data = []
            for c in report.spatial_conflicts:
                conflict_data.append({
                    "Token A": c.token_id_a[:8] + "...",
                    "Zone A": c.zone_a.value,
                    "Token B": c.token_id_b[:8] + "...",
                    "Zone B": c.zone_b.value,
                    "IOU": f"{c.iou_score:.3f}",
                    "Description": c.description[:60] + "...",
                })
            st.dataframe(conflict_data, use_container_width=True)

        if report.reading_order_violations:
            st.markdown("#### Reading Order Violations")
            viol_data = []
            for v in report.reading_order_violations[:20]:  # Show first 20
                viol_data.append({
                    "Token ID": v.token_id[:8] + "...",
                    "Zone": v.affected_zone.value,
                    "Expected Range": f"[{v.expected_index_range[0]}, {v.expected_index_range[1]}]",
                    "Actual Index": v.actual_index,
                    "Deviation": abs(v.actual_index - v.expected_index_range[0]),
                })
            st.dataframe(viol_data, use_container_width=True)
            if len(report.reading_order_violations) > 20:
                st.caption(f"... and {len(report.reading_order_violations) - 20} more violations")

# ---------------------------------------------------------------------------
# Tab 3: Intelligence Failures
# ---------------------------------------------------------------------------

with tab3:
    st.subheader("Intelligence Failure Analysis (RAG Audit)")

    if diagnosis.intelligence_failure_details is None:
        st.info("No intelligence failure details available for this document.")
    else:
        intel = diagnosis.intelligence_failure_details

        m1, m2, m3 = st.columns(3)
        has_mismatch = intel.policy_version_mismatch is not None
        m1.metric("Version Mismatch", "YES" if has_mismatch else "NO")
        m2.metric("Temporal Inconsistency", "YES" if intel.temporal_inconsistency else "NO")
        m3.metric("RAG Confidence", f"{intel.retrieval_confidence:.1%}")

        if intel.temporal_inconsistency:
            st.error(
                "**Temporal Inconsistency:** The claim date falls outside the coverage period "
                "of the policy retrieved by RAG.  The retrieved policy is either expired or "
                "has not yet started."
            )

        if has_mismatch:
            mismatch = intel.policy_version_mismatch
            st.markdown("#### Policy Version Mismatch Details")

            col_doc, col_rag = st.columns(2)

            with col_doc:
                st.markdown("**Document's Policy Reference**")
                doc_ref = mismatch.document_policy_ref
                st.json({
                    "policy_code": doc_ref.policy_code,
                    "effective_year": doc_ref.effective_year,
                    "plan_type": doc_ref.plan_type,
                    "rider_type": doc_ref.rider_type,
                    "extraction_confidence": f"{doc_ref.extraction_confidence:.1%}",
                })

            with col_rag:
                st.markdown("**RAG Retrieved Policy**")
                rag_ref = mismatch.rag_retrieved_ref
                st.json({
                    "policy_code": rag_ref.policy_code,
                    "effective_year": rag_ref.effective_year,
                    "plan_type": rag_ref.plan_type,
                    "rider_type": rag_ref.rider_type,
                    "retrieval_confidence": f"{rag_ref.extraction_confidence:.1%}",
                })

            st.metric("Year Delta", mismatch.year_delta,
                      help="Positive = RAG retrieved a newer policy than referenced")
            st.metric("Rider Mismatch", "YES" if mismatch.rider_mismatch else "NO")
            st.metric("Mismatch Severity", f"{mismatch.severity:.1%}")

            if intel.correct_policy_code:
                st.success(f"Suggested correct policy code: `{intel.correct_policy_code}`")

# ---------------------------------------------------------------------------
# Tab 4: Federated Metrics (simulated)
# ---------------------------------------------------------------------------

with tab4:
    st.subheader("Federated Audit Metrics — Central Coordinator View")
    st.markdown(
        "*The following metrics represent simulated aggregate data from all regional nodes. "
        "No raw document data or PII is present — only anonymized failure statistics.*"
    )

    # Simulated regional stats
    simulated_stats = {
        "EG": {"total": 34521, "input_failure": 4231, "intelligence_failure": 1823,
               "compound": 612, "none": 27855, "avg_gore": 0.18},
        "SA": {"total": 28904, "input_failure": 2190, "intelligence_failure": 3241,
               "compound": 891, "none": 22582, "avg_gore": 0.14},
        "AE": {"total": 19233, "input_failure": 1442, "intelligence_failure": 2108,
               "compound": 334, "none": 15349, "avg_gore": 0.11},
        "KW": {"total": 8731, "input_failure": 921, "intelligence_failure": 743,
               "compound": 201, "none": 6866, "avg_gore": 0.21},
    }

    for region, stats in simulated_stats.items():
        with st.expander(f"Region: {region} — {stats['total']:,} documents processed"):
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total", f"{stats['total']:,}")
            c2.metric("Input Failures", f"{stats['input_failure']:,}",
                      delta=f"{stats['input_failure']/stats['total']:.1%}")
            c3.metric("Intel Failures", f"{stats['intelligence_failure']:,}",
                      delta=f"{stats['intelligence_failure']/stats['total']:.1%}")
            c4.metric("Compound", f"{stats['compound']:,}",
                      delta=f"{stats['compound']/stats['total']:.1%}")
            c5.metric("Avg Gore Score", f"{stats['avg_gore']:.3f}")

    st.markdown("---")
    st.markdown("#### Cross-Region Failure Rate Comparison")

    comparison_data = []
    for region, stats in simulated_stats.items():
        total = stats["total"]
        comparison_data.append({
            "Region": region,
            "Input Failure Rate": f"{stats['input_failure']/total:.1%}",
            "Intelligence Failure Rate": f"{stats['intelligence_failure']/total:.1%}",
            "Compound Rate": f"{stats['compound']/total:.1%}",
            "Pass Rate": f"{stats['none']/total:.1%}",
            "Avg Gore Score": f"{stats['avg_gore']:.3f}",
        })

    st.dataframe(comparison_data, use_container_width=True)
