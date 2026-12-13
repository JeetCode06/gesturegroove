from pathlib import Path

import joblib

model = joblib.load(Path(__file__).resolve().parent.parent / "ml" / "model.joblib")


def classify(features):
    probs = model.predict_proba([features])[0]
    best = probs.argmax()
    probabilities = {str(label): round(float(p), 3) for label, p in zip(model.classes_, probs)}
    return str(model.classes_[best]), float(probs[best]), probabilities
