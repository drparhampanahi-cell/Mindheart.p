"""
generate_data.py
-----------------
Generates a SYNTHETIC training dataset for the MindHeart combined
mental-health + cardiovascular-risk screening tool.

WHY SYNTHETIC?
This hackathon environment has no internet access to download the real
UCI Heart Disease dataset or a real anxiety/stress survey dataset.
Instead, we generate realistic synthetic data using well-established
clinical relationships:
  - Higher GAD-7-style anxiety score correlates with higher self-reported
    stress and mildly elevated resting heart rate / blood pressure
    (documented in the psychosomatic medicine literature).
  - Classic Framingham-style cardiac risk factors (age, sex, BP,
    cholesterol, smoking, BMI, family history, exercise) combine to
    produce a cardiac risk probability.
  - We combine both into a single "combined_risk" label (0=Low,
    1=Moderate, 2=High) using a documented, transparent formula so the
    model's behaviour is explainable.

IMPORTANT FOR THE HACKATHON SUBMISSION:
Be transparent in your write-up that this MVP uses synthetic training
data to demonstrate the *pipeline* and *concept*. The natural next step
(mentioned in your future work) is to retrain on real, IRB-approved
data such as the UCI Heart Disease dataset combined with a validated
anxiety/stress screening dataset.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 3000

rng = np.random.default_rng(RANDOM_SEED)


def generate_dataset(n=N_SAMPLES):
    age = rng.integers(18, 70, size=n)
    sex = rng.integers(0, 2, size=n)  # 0 = female, 1 = male
    bmi = np.clip(rng.normal(24, 4.5, size=n), 15, 45)
    resting_bp = np.clip(rng.normal(120, 15, size=n) + (age - 40) * 0.3, 80, 200)
    cholesterol = np.clip(rng.normal(200, 35, size=n) + (age - 40) * 0.5, 100, 400)
    smoker = rng.integers(0, 2, size=n)
    family_history = rng.integers(0, 2, size=n)
    exercise_hours_week = np.clip(rng.normal(3, 2.5, size=n), 0, 15)

    # GAD-7-style anxiety score (0-21), influenced loosely by age, exercise,
    # and a random personal component (life stress is not purely biological)
    anxiety_score = np.clip(
        rng.normal(8, 4.5, size=n)
        - exercise_hours_week * 0.3
        + (40 - age) * 0.02,
        0,
        21,
    )

    # PSS-10-style perceived stress (0-40), correlated with anxiety
    stress_score = np.clip(anxiety_score * 1.6 + rng.normal(0, 4, size=n), 0, 40)

    # sleep quality (0-10, higher = worse sleep problems), correlated with anxiety
    poor_sleep = np.clip(anxiety_score * 0.3 + rng.normal(0, 1.5, size=n), 0, 10)

    # --- Cardiac risk sub-score (Framingham-inspired, simplified & transparent) ---
    cardiac_risk = (
        (age > 45).astype(int) * 1.5
        + sex * 1.0
        + (resting_bp > 130).astype(int) * 1.5
        + (cholesterol > 240).astype(int) * 1.5
        + smoker * 2.0
        + family_history * 1.5
        + (bmi > 30).astype(int) * 1.0
        - (exercise_hours_week > 5).astype(int) * 1.0
    )

    # --- Mental-health sub-score ---
    mental_risk = (
        (anxiety_score > 10).astype(int) * 2.0
        + (stress_score > 20).astype(int) * 1.5
        + (poor_sleep > 6).astype(int) * 1.0
    )

    # --- Combined risk: this is the core "novel" contribution of the app -
    # it does NOT just add the two scores; chronic stress/anxiety is known
    # to *amplify* cardiovascular risk (documented psychosomatic pathway),
    # so we add a small interaction term.
    interaction = ((anxiety_score > 10) & (cardiac_risk >= 3)).astype(int) * 1.5

    combined_score = cardiac_risk + mental_risk + interaction

    combined_risk = pd.cut(
        combined_score,
        bins=[-np.inf, 3, 6, np.inf],
        labels=[0, 1, 2],  # 0=Low, 1=Moderate, 2=High
    ).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "bmi": np.round(bmi, 1),
            "resting_bp": np.round(resting_bp, 0),
            "cholesterol": np.round(cholesterol, 0),
            "smoker": smoker,
            "family_history": family_history,
            "exercise_hours_week": np.round(exercise_hours_week, 1),
            "anxiety_score": np.round(anxiety_score, 1),
            "stress_score": np.round(stress_score, 1),
            "poor_sleep": np.round(poor_sleep, 1),
            "combined_risk": combined_risk,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("synthetic_training_data.csv", index=False)
    print(f"Generated {len(df)} rows -> synthetic_training_data.csv")
    print(df["combined_risk"].value_counts(normalize=True).sort_index())
