import csv
import joblib
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

ML = Path(__file__).resolve().parent.parent / "ml"
DATA = ML / "data" / "landmarks.csv"
HEADER = ["label"] + [f"{axis}{i}" for i in range(21) for axis in "xy"]

Label = Literal["open_palm", "thumbs_up", "two_fingers", "pinch", "none"]
Row = Annotated[list[float], Field(min_length=42, max_length=42)]


class Samples(BaseModel):
    label: Label
    rows: Annotated[list[Row], Field(min_length=1, max_length=2000)]


class Landmarks(BaseModel):
    landmarks: Row


model = joblib.load(ML / "model.joblib")
app = FastAPI()


@app.post("/api/predict")
def predict(body: Landmarks):
    probs = model.predict_proba([body.landmarks])[0]
    best = probs.argmax()
    return {"gesture": str(model.classes_[best]), "confidence": round(float(probs[best]), 3)}


@app.get("/api/samples")
def count_samples():
    if not DATA.exists():
        return {}
    with DATA.open(newline="") as f:
        return Counter(row["label"] for row in csv.DictReader(f))


@app.post("/api/samples")
def add_samples(body: Samples):
    new_file = not DATA.exists()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(HEADER)
        writer.writerows([body.label, *row] for row in body.rows)
    return {"saved": len(body.rows)}