import streamlit as st
import pandas as pd

# ================================
# PAGE CONFIG
# ================================
st.set_page_config(
    page_title="Job Acceptance KPI Dashboard",
    layout="wide"
)

st.title("📊 Job Acceptance – Key KPIs & Results")

# ================================
# LOAD DATA
# ================================
df = pd.read_csv("cleaned_job_acceptance_dataset.csv")

# ================================
# KPI CALCULATIONS
# ================================
total_candidates = len(df)

placement_rate = df["status"].mean() * 100

job_acceptance_rate = (
    df[df["status"] == 1].shape[0] / total_candidates * 100
)

avg_interview_score = df["interview_score"].mean()

avg_skills_match = df["skills_match_percent"].mean()

offer_dropout_rate = 100 - job_acceptance_rate

high_risk_candidates = df[
    (df["skills_match_percent"] < 50) &
    (df["interview_score"] < 50)
].shape[0]

high_risk_percentage = (
    high_risk_candidates / total_candidates * 100
)

# ================================
# KPI DISPLAY – ROW 1
# ================================
st.subheader("📌 Key KPIs")

c1, c2, c3 = st.columns(3)
c1.metric("👥 Total Candidates", total_candidates)
c2.metric("📈 Placement Rate (%)", f"{placement_rate:.2f}")
c3.metric("✅ Job Acceptance Rate (%)", f"{job_acceptance_rate:.2f}")

# ================================
# KPI DISPLAY – ROW 2
# ================================
c4, c5, c6, c7 = st.columns(4)
c4.metric("🎤 Avg Interview Score", f"{avg_interview_score:.2f}")
c5.metric("🛠 Avg Skills Match (%)", f"{avg_skills_match:.2f}")
c6.metric("❌ Offer Dropout Rate (%)", f"{offer_dropout_rate:.2f}")
c7.metric("⚠ High-Risk Candidate (%)", f"{high_risk_percentage:.2f}")

st.divider()

# ================================
# RESULTS SECTION
# ================================
st.subheader("✅ Results & Outcomes")

st.markdown("""
✔ **Cleaned and normalized job placement dataset** with missing values handled and inconsistencies corrected.  

✔ **Structured analytical dataset** containing academic, skill-based, experiential, and interview-related features.  

✔ **Machine learning models** capable of predicting job acceptance with strong accuracy and explainability.  

✔ **Actionable insights** highlighting the key drivers of placement success, such as skills match and interview performance.  

✔ **Comprehensive documentation** covering preprocessing, modeling, insights, and recommendations.
""")

st.success("🎯 KPI Dashboard & Results Loaded Successfully")
