import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib
import os

# ---------- CREATE MODELS FOLDER ----------
os.makedirs("models", exist_ok=True)

# ---------- LOAD DATA ----------
df = pd.read_csv("datasets/merged/final_dataset.csv")

print("\nColumns:")
print(df.columns)

# ---------- REMOVE NULLS ----------
df = df.dropna()

# ---------- TARGET ----------
target_col = "label"

# ---------- FEATURES ----------
feature_cols = [
    "score",
    "aspect",
    "center_y"
]

X = df[feature_cols].copy()
y = df[target_col].copy()

# ---------- LABEL DISTRIBUTION ----------
print("\nLabel Distribution:")
print(y.value_counts())

# ---------- TRAIN TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y if len(y.unique()) > 1 else None
)

# ---------- FEATURE SCALING ----------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------- MODEL ----------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# ---------- TRAIN ----------
model.fit(X_train, y_train)

# ---------- PREDICT ----------
y_pred = model.predict(X_test)

# ---------- PROBABILITY ----------
y_prob = model.predict_proba(X_test)

# ---------- EVALUATION ----------
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ---------- CROSS VALIDATION ----------
cv_scores = cross_val_score(
    model,
    scaler.transform(X),
    y,
    cv=5
)

print("\nCross Validation Scores:")
print(cv_scores)

print("\nAverage CV Score:")
print(cv_scores.mean())

# ---------- FEATURE IMPORTANCE ----------
print("\nFeature Importance:")

for feature, importance in zip(feature_cols, model.feature_importances_):
    print(f"{feature}: {importance:.4f}")

# ---------- SAVE ----------
joblib.dump(model, "models/anomaly_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel saved → models/anomaly_model.pkl")
print("Scaler saved → models/scaler.pkl")