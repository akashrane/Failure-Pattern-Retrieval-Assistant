"""
Streamlit demo UI for the Fleet-Wide Root-Cause / Failure-Pattern
Retrieval Assistant.

Run with:  streamlit run app.py
Requires:  data/incidents.json ingested via src/ingest.py first.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st

from taxonomy import EQUIPMENT_CLASSES, COMPONENTS, SYMPTOM_KEYWORDS
from query_builder import build_query
from retrieval import hybrid_retrieve, get_reports_by_ids
from clustering import analyze_pattern
from generate_briefing import generate_briefing

st.set_page_config(page_title="Fleet RCA Assistant", layout="wide")
st.title("Fleet-Wide Root-Cause / Failure-Pattern Retrieval Assistant")
st.caption(
    "Portfolio project — runs against a synthetic, LLM-generated incident corpus. "
    "Not real fleet data. See README for details."
)

with st.sidebar:
    st.header("New anomaly")
    equipment_class = st.selectbox("Equipment class", EQUIPMENT_CLASSES)
    component = st.selectbox("Component", COMPONENTS[equipment_class])
    symptoms = st.multiselect("Observed symptoms", SYMPTOM_KEYWORDS)
    engineer_note = st.text_area(
        "Engineer note (free text)",
        placeholder="e.g. Vibration trending up over past 2 weeks, mild audible knock during startup.",
    )
    filter_by_equipment = st.checkbox("Restrict search to this equipment class", value=True)
    run = st.button("Find similar cases", type="primary")

if run:
    if not engineer_note.strip():
        st.warning("Add an engineer note before searching.")
        st.stop()

    query = build_query(equipment_class, component, engineer_note, symptoms)
    st.subheader("Query sent to retrieval")
    st.code(query, language="text")

    with st.spinner("Retrieving similar historical cases..."):
        eq_filter = equipment_class if filter_by_equipment else None
        top_matches = hybrid_retrieve(query, equipment_class=eq_filter, top_n=6)
        ids = [doc_id for doc_id, _ in top_matches]
        reports = get_reports_by_ids(ids)

    if not reports:
        st.error("No similar cases found — this may be a genuinely novel failure pattern.")
        st.stop()

    pattern = analyze_pattern(reports)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Retrieved similar cases")
        for r in reports:
            with st.expander(f"[case_{r['id'][:8]}] {r['equipment_class']} / {r['component']} / {r['failure_mode']}"):
                st.markdown(f"**Symptoms:** {r['symptom_narrative']}")
                st.markdown(f"**Root cause:** {r['root_cause_narrative']}")
                st.markdown(f"**Resolution:** {r['resolution_narrative']}")
                st.markdown(f"**Severity:** {r['severity']} | **Downtime:** {r.get('downtime_hours','?')}h")

    with col2:
        st.subheader("Pattern analysis")
        st.json(pattern)
        if pattern.get("is_systemic_signal"):
            st.warning(
                f"Multiple retrieved cases converge on **{pattern['consensus_failure_mode']}** "
                f"({pattern['support']}/{pattern['total']}) — possible systemic pattern, not just "
                f"an isolated incident."
            )

    st.subheader("Generated briefing")
    with st.spinner("Generating briefing..."):
        briefing = generate_briefing(query, reports, pattern)
    st.markdown(briefing)
    st.info(
        "This briefing is a draft for engineer review — approve, edit, or reject it. "
        "It is not an autonomous recommendation."
    )
else:
    st.info("Fill in the anomaly details in the sidebar and click **Find similar cases**.")
