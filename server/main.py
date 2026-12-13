import csv
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field
from spotipy.exceptions import SpotifyException

from ml.features import normalize
from server import spotify
from server.classifier import classify
from server.engine import Engine
from server.gestures import ACTIONS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data" / "landmarks.csv"
HEADER = ["label"] + [f"{axis}{i}" for i in range(21) for axis in "xy"]
FRONTEND = "http://localhost:5173"
GESTURE_ACTIONS = {**ACTIONS, "swipe_left": "previous"}

Label = Literal["open_palm", "thumbs_up", "two_fingers", "pinch", "none"]
Action = Literal["play_pause", "next", "previous", "mute", "like"]
Point = Annotated[list[float], Field(min_length=2, max_length=3)]


class PredictRequest(BaseModel):
    landmarks: Annotated[list[Point], Field(min_length=21, max_length=21)]
    handedness: Literal["Left", "Right"] = "Right"
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)


class ControlRequest(BaseModel):
    gesture: str | None = None
    action: Action | None = None


class RecordRequest(BaseModel):
    label: Label


def run_action(action):
    return spotify.control(action)["message"]


engine = Engine(run_action)


@asynccontextmanager
async def lifespan(app):
    engine.start()
    yield
    engine.stop()


app = FastAPI(lifespan=lifespan)


@app.exception_handler(spotify.ControlError)
async def control_error(request, exc: spotify.ControlError):
    return JSONResponse({"detail": exc.message}, status_code=exc.status)


@app.exception_handler(SpotifyException)
async def spotify_error(request, exc: SpotifyException):
    return JSONResponse({"detail": f"Spotify: {exc.msg}"}, status_code=502)


@app.get("/login")
def login():
    return RedirectResponse(spotify.auth.get_authorize_url())


@app.get("/callback")
def callback(code: str | None = None, state: str | None = None):
    if not code or state != spotify.auth.state:
        raise HTTPException(400, "Spotify login failed or was cancelled")
    spotify.auth.get_access_token(code, as_dict=False, check_cache=False)
    return RedirectResponse(FRONTEND)


@app.post("/predict")
def predict(body: PredictRequest):
    features = normalize([(p[0], p[1]) for p in body.landmarks], body.handedness, body.width, body.height)
    gesture, confidence, probabilities = classify(features)
    return {
        "gesture": gesture,
        "confidence": round(confidence, 3),
        "metadata": {"action": ACTIONS.get(gesture), "probabilities": probabilities, "handedness": body.handedness},
    }


@app.post("/control")
def control(body: ControlRequest):
    action = body.action or GESTURE_ACTIONS.get(body.gesture)
    if action is None:
        raise HTTPException(400, "Give an action, or a gesture that maps to one")
    result = spotify.control(action)
    return {"status": "ok", "action": action, "message": result["message"], "current_track": result["track"]}


@app.get("/api/status")
def status():
    return {"logged_in": spotify.logged_in(), "track": spotify.current_track()}


@app.get("/api/state")
def state():
    return engine.snapshot()


@app.get("/api/frame")
def frame():
    jpeg = engine.frame()
    if jpeg is None:
        raise HTTPException(503, "No camera frame yet")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/samples")
def count_samples():
    if not DATA.exists():
        return {}
    with DATA.open(newline="") as f:
        return Counter(row["label"] for row in csv.DictReader(f))


@app.post("/api/record/start")
def start_recording(body: RecordRequest):
    engine.start_recording(body.label)
    return {"recording": body.label}


@app.post("/api/record/stop")
def stop_recording(save: bool = True):
    label, rows = engine.stop_recording()
    if not save or not rows:
        return {"saved": 0}
    new_file = not DATA.exists()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(HEADER)
        writer.writerows([label, *row] for row in rows)
    return {"saved": len(rows)}
