import joblib
import numpy as np

# ---------- LOAD ----------
model = joblib.load("models/anomaly_model.pkl")

scaler = joblib.load("models/scaler.pkl")


def predict_anomaly(features):

    data = np.array([[
        features["score"],
        features["aspect"],
        features["center_y"]
    ]])

    # scale
    data = scaler.transform(data)

    # prediction
    prediction = model.predict(data)[0]

    # ---------- SAFE PROBABILITY ----------
    probabilities = model.predict_proba(data)[0]

    if len(probabilities) > 1:
        probability = probabilities[1]
    else:
        probability = probabilities[0]

    return prediction, probability