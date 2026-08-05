"""
train_model.py
---------------
Trains a Random Forest classifier (same algorithm family used in
Parham's published cardiac ML research) on the MindHeart synthetic
dataset and saves it as model.pkl for the Streamlit app to load.
"""

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score

FEATURES = [
    "age",
    "sex",
    "bmi",
    "resting_bp",
    "cholesterol",
    "smoker",
    "family_history",
    "exercise_hours_week",
    "anxiety_score",
    "stress_score",
    "poor_sleep",
]
TARGET = "combined_risk"

df = pd.read_csv("synthetic_training_data.csv")

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
    class_weight="balanced",
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cv_scores = cross_val_score(model, X, y, cv=5)

print(f"Test accuracy: {acc:.3f}")
print(f"5-fold CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
print()
print(classification_report(y_test, y_pred, target_names=["Low", "Moderate", "High"]))

# Feature importance (useful for your project write-up / demo video)
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("Feature importances:")
print(importances)

joblib.dump(model, "model.pkl")
print("\nSaved trained model -> model.pkl")
