"""
MindHeart — Combined Mental Health + Cardiovascular Risk Screener
for Medical Students

Built for Hack for Humanity: AI for Physical and Mental Health (2026)
by Parham Panahi, Kazan Federal University

DISCLAIMER: This is a screening / awareness tool for a hackathon
demonstration. It is NOT a diagnostic device and does not replace
professional medical or psychological evaluation. The underlying
model is trained on synthetic data for this MVP (see generate_data.py
for full methodology and rationale).
"""

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="MindHeart", page_icon="🫀", layout="centered")

# ---------- Load model ----------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

RISK_LABELS = {0: "Low", 1: "Moderate", 2: "High"}
RISK_COLORS = {0: "#2e7d32", 1: "#f9a825", 2: "#c62828"}
RISK_ADVICE = {
    0: "Your combined screening result is in the **Low** range. Keep up "
       "healthy habits — regular exercise, sleep hygiene, and checking in "
       "with yourself during high-stress exam periods.",
    1: "Your combined screening result is in the **Moderate** range. "
       "Consider talking to a counselor about stress management, and "
       "mention your cardiovascular risk factors at your next check-up.",
    2: "Your combined screening result is in the **High** range. We "
       "recommend speaking with a physician about your cardiovascular "
       "risk factors **and** reaching out to a mental health professional "
       "or your university's student wellbeing service soon.",
}

# ---------- Header ----------
st.title("🫀 MindHeart")
st.caption(
    "A combined mental-health & cardiovascular-risk screening tool, "
    "built for medical students by a medical student."
)

with st.expander("ℹ️ About this tool / limitations (please read)"):
    st.markdown(
        """
        - This is a **hackathon MVP**, not a certified medical device.
        - The AI model is trained on **synthetic data** that encodes
          well-documented clinical relationships (e.g. chronic anxiety
          amplifying cardiovascular risk). It has **not** been validated
          on real patient data.
        - It is intended purely as an **awareness / screening prototype**
          — always consult a real doctor or mental health professional
          for an actual evaluation.
        - Built with scikit-learn (Random Forest), the same model family
          used in the author's published cardiac ML research.
        """
    )

st.divider()

# ---------- Input form ----------
st.subheader("1. Basic information")
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 18, 70, 24)
    sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
with col2:
    bmi = st.number_input("BMI", min_value=15.0, max_value=45.0, value=22.5, step=0.1)
    exercise_hours_week = st.slider("Exercise (hours/week)", 0.0, 15.0, 3.0, step=0.5)

st.subheader("2. Cardiovascular factors")
col3, col4 = st.columns(2)
with col3:
    resting_bp = st.slider("Resting systolic BP (mmHg)", 80, 200, 120)
    cholesterol = st.slider("Total cholesterol (mg/dL)", 100, 400, 190)
with col4:
    smoker = st.radio("Do you currently smoke?", ["No", "Yes"], horizontal=True)
    family_history = st.radio(
        "Family history of heart disease?", ["No", "Yes"], horizontal=True
    )

st.subheader("3. Mental wellbeing (last 2 weeks)")
st.caption("Based on validated screening concepts (GAD-7 / PSS-10 style)")

q1 = st.select_slider(
    "How often have you felt nervous, anxious, or on edge?",
    options=["Not at all", "Several days", "More than half the days", "Nearly every day"],
)
q2 = st.select_slider(
    "How often have you been unable to stop or control worrying?",
    options=["Not at all", "Several days", "More than half the days", "Nearly every day"],
)
q3 = st.select_slider(
    "How would you rate your overall stress level as a medical student?",
    options=["Very low", "Low", "Moderate", "High", "Very high"],
)
q4 = st.select_slider(
    "How would you rate your sleep quality?",
    options=["Very good", "Good", "Fair", "Poor", "Very poor"],
)

# ---------- Map qualitative answers to numeric scores ----------
freq_map = {"Not at all": 0, "Several days": 1, "More than half the days": 2, "Nearly every day": 3}
stress_map = {"Very low": 4, "Low": 12, "Moderate": 20, "High": 28, "Very high": 36}
sleep_map = {"Very good": 1, "Good": 3, "Fair": 5, "Poor": 7.5, "Very poor": 9.5}

anxiety_score = (freq_map[q1] + freq_map[q2]) / 6 * 21  # scale to 0-21 GAD-7-like range
stress_score = stress_map[q3]
poor_sleep = sleep_map[q4]

st.divider()

if st.button("🔍 Get my combined risk screening", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [
            {
                "age": age,
                "sex": 1 if sex == "Male" else 0,
                "bmi": bmi,
                "resting_bp": resting_bp,
                "cholesterol": cholesterol,
                "smoker": 1 if smoker == "Yes" else 0,
                "family_history": 1 if family_history == "Yes" else 0,
                "exercise_hours_week": exercise_hours_week,
                "anxiety_score": anxiety_score,
                "stress_score": stress_score,
                "poor_sleep": poor_sleep,
            }
        ]
    )

    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    st.markdown(f"## Result: :{'green' if pred==0 else ('orange' if pred==1 else 'red')}[{RISK_LABELS[pred]} combined risk]")
    st.progress(float(proba[pred]))
    st.caption(f"Model confidence: {proba[pred]*100:.0f}%")

    st.info(RISK_ADVICE[pred])

    with st.expander("See probability breakdown"):
        proba_df = pd.DataFrame(
            {"Risk level": ["Low", "Moderate", "High"], "Probability": proba}
        )
        st.bar_chart(proba_df.set_index("Risk level"))

    with st.expander("See what the model looked at"):
        st.dataframe(input_df.T.rename(columns={0: "Your value"}))

    st.warning(
        "⚠️ This result is from a hackathon prototype trained on synthetic "
        "data. It is **not** a medical diagnosis. If you're concerned about "
        "your physical or mental health, please speak with a real "
        "healthcare professional."
    )

st.divider()
st.caption("Built for Hack for Humanity 2026 · Model: Random Forest (scikit-learn) · Not for clinical use")
