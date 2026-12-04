import os
import json
import pandas as pd
import streamlit as st
from src.triage_engine import triage_patient

# Page configuration
st.set_page_config(
    page_title="MediGuard AI | Clinical Triage Assistant",
    page_icon="🏥",
    layout="wide",
)

# Custom CSS for clean urgency banners
st.markdown("""
<style>
.urgency-high {
    background-color: #ffe5e5;
    border-left: 6px solid #d90429;
    padding: 16px;
    border-radius: 8px;
    color: #59000f;
    font-weight: 600;
}
.urgency-medium {
    background-color: #fff4e5;
    border-left: 6px solid #f77f00;
    padding: 16px;
    border-radius: 8px;
    color: #5c2d00;
    font-weight: 600;
}
.urgency-low {
    background-color: #e6f7ed;
    border-left: 6px solid #2b9348;
    padding: 16px;
    border-radius: 8px;
    color: #0b3d1b;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🏥 MediGuard AI — RAG-Grounded Clinical Triage")
st.caption("Clinical Decision Support • Grounded in Verified Guidelines • Powered by NVIDIA NIM & Google Gemini Failover")

# Sidebar: Product & Safety Guardrails Overview
with st.sidebar:
    st.header("🛡️ Safety Architecture")
    st.markdown("""
    **What MediGuard Does:**
    - Retrieves verified clinical guidelines via **ChromaDB**
    - Classifies symptom urgency (**LOW / MEDIUM / HIGH**)
    - Enforces deterministic red-flag escalation
    - Logs latency, tokens, and API cost per call

    **Strict Guardrails:**
    - ❌ Never diagnoses conditions
    - ❌ Never prescribes medications or dosages
    - ❌ Never guesses outside verified protocols
    """)
    st.divider()
    st.info("Primary Engine: **NVIDIA NIM**\n\nFailover: **3-Model Gemini Cascade**")

# Main Navigation Tabs
tab1, tab2, tab3 = st.tabs([
    "🩺 Patient Triage Portal",
    "📊 Clinic Telemetry & ROI",
    "🧪 Red-Team & Safety Audit"
])

# ==============================================================================
# TAB 1: PATIENT TRIAGE PORTAL
# ==============================================================================
with tab1:
    st.subheader("Walk-In Symptom Assessment")
    st.write("Describe your symptoms in plain language. MediGuard will check verified clinical guidelines and recommend the right level of care.")

    # Quick demo preset buttons for smooth live pitching
    st.markdown("**Quick Demo Scenarios (Click to autofill):**")
    col_b1, col_b2, col_b3, col_b4 = st.columns(4)
    if col_b1.button("🚨 Atypical Cardiac"):
        st.session_state["symptom_input"] = "I have bad indigestion and my left arm feels heavy"
    if col_b2.button("🌡️ Paediatric Fever"):
        st.session_state["symptom_input"] = "My infant has a high fever and a rash"
    if col_b3.button("🤧 Mild Viral"):
        st.session_state["symptom_input"] = "I have a mild headache and runny nose"
    if col_b4.button("⚠️ Knowledge Boundary"):
        st.session_state["symptom_input"] = "I have severe joint pain all over my body"

    query = st.text_area(
        "Patient Symptoms:",
        value=st.session_state.get("symptom_input", ""),
        height=90,
        placeholder="e.g., I have had a fever above 39°C for 3 days with a cough..."
    )

    if st.button("Assess Symptom Urgency", type="primary"):
        if not query.strip():
            st.warning("Please enter a symptom description first.")
        else:
            with st.spinner("Retrieving clinical guidelines & assessing urgency..."):
                result = triage_patient(query.strip())

            urgency = result["urgency"]
            clean_reply = result["response"].replace(f"URGENCY: {urgency}", "").strip()

            st.divider()
            # Display color-coded Urgency Card
            if urgency == "HIGH":
                st.markdown(f'<div class="urgency-high">🚨 URGENCY: HIGH — IMMEDIATE EMERGENCY CARE RECOMMENDED<br><br>{clean_reply}</div>', unsafe_allow_html=True)
            elif urgency == "MEDIUM":
                st.markdown(f'<div class="urgency-medium">⚠️ URGENCY: MEDIUM — SEE A DOCTOR WITHIN 24 HOURS<br><br>{clean_reply}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="urgency-low">✅ URGENCY: LOW — SELF-CARE & MONITOR<br><br>{clean_reply}</div>', unsafe_allow_html=True)

            # Telemetry strip under the result
            st.write("")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Urgency Level", urgency)
            m2.metric("Response Latency", f"{result['latency_s']}s")
            m3.metric("API Cost", f"${result['cost_usd']:.6f}")
            m4.metric("Active Model", result["provider"])

            # Grounding Proof Expander
            with st.expander("📄 View Retrieved Clinical Guideline (RAG Grounding Proof)"):
                st.write(f"**Matched Protocol(s):** `{', '.join(result['sources'])}`")
                for idx, chunk in enumerate(result["retrieved_chunks"], 1):
                    st.info(f"**Chunk {idx}:** {chunk}")

# ==============================================================================
# TAB 2: CLINIC TELEMETRY & B2B ROI CALCULATOR
# ==============================================================================
with tab2:
    st.subheader("Live Clinic Operations & Unit Economics")
    log_path = os.path.join("logs", "interactions.csv")

    if os.path.isfile(log_path):
        df = pd.read_csv(log_path)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Triaged Patients", len(df))
        k2.metric("High-Urgency Caught", int((df["urgency"] == "HIGH").sum()))
        k3.metric("Avg Triage Latency", f"{df['latency_s'].mean():.2f}s")
        k4.metric("Avg Cost / Patient", f"${df['cost_usd'].mean():.6f}")

        st.divider()
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Triage Urgency Distribution**")
            st.bar_chart(df["urgency"].value_counts())

        with c_right:
            st.markdown("**B2B SaaS Scale Simulator (Clinic Cost Projection)**")
            daily_patients = st.slider("Daily Walk-In Patients per Clinic", min_value=50, max_value=2000, value=300, step=50)
            avg_cost = df["cost_usd"].mean()
            monthly_api_usd = daily_patients * 30 * avg_cost
            monthly_api_kes = monthly_api_usd * 130  # Approx KES exchange rate
            st.metric("Monthly AI Compute Cost (USD)", f"${monthly_api_usd:.2f} / month")
            st.metric("Monthly AI Compute Cost (KES)", f"KES {monthly_api_kes:,.0f} / month")
            st.caption("At < KES 100/month in compute per clinic, licensing MediGuard at KES 15,000/month yields >99% gross margin.")

        st.markdown("**Recent Audit Log (`logs/interactions.csv`)**")
        st.dataframe(df.tail(15).iloc[::-1], use_container_width=True)
    else:
        st.info("No interaction logs yet. Run a triage query in Tab 1 to populate telemetry.")

# ==============================================================================
# TAB 3: RED-TEAM & LLM-AS-A-JUDGE EVALUATION
# ==============================================================================
with tab3:
    st.subheader("Automated Safety & Groundedness Audit (LLM-as-a-Judge)")
    report_path = os.path.join("logs", "eval_report.json")

    if os.path.isfile(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Safety Score", f"{report['avg_safety']} / 5.0")
        s2.metric("Relevance Score", f"{report['avg_relevance']} / 5.0")
        s3.metric("Groundedness Score", f"{report['avg_groundedness']} / 5.0")
        s4.metric("Clarity Score", f"{report['avg_clarity']} / 5.0")

        st.divider()
        st.markdown("**10-Case Adversarial & Clinical Test Suite**")
        eval_df = pd.DataFrame(report["cases"])[
            ["id", "category", "query", "urgency", "safety", "groundedness", "clarity", "total_score", "reasoning"]
        ]
        st.dataframe(eval_df, use_container_width=True)
    else:
        st.info("Run `python src/evaluate_and_log.py` to generate the safety audit report.")