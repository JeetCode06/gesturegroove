import csv
import secrets
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

import joblib
import spotipy
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyOAuth

ROOT = Path(__file__).resolve().parent.parent
ML = ROOT / "ml"
DATA = ML / "data" / "landmarks.csv"
HEADER = ["label"] + [f"{axis}{i}" for i in range(21) for axis in "xy"]
FRONTEND = "http://localhost:5173"
SCOPE = "user-read-playback-state user-modify-playback-state user-read-currently-playing user-library-modify"

Label = Literal["open_palm", "thumbs_up", "two_fingers", "pinch", "none"]
Action = Literal["play_pause", "next", "previous", "mute", "like"]
Row = Annotated[list[float], Field(min_length=42, max_length=42)]


class Samples(BaseModel):
    label: Label
    rows: Annotated[list[Row], Field(min_length=1, max_length=2000)]


class Landmarks(BaseModel):
    landmarks: Row


class Control(BaseModel):
    action: Action


load_dotenv(ROOT / "server" / ".env")
auth = SpotifyOAuth(scope=SCOPE, cache_path=str(ROOT / ".cache"), state=secrets.token_urlsafe(16), open_browser=False)
sp = spotipy.Spotify(auth_manager=auth)
saved_volume = 50

model = joblib.load(ML / "model.joblib")
app = FastAPI()


def logged_in():
    return auth.validate_token(auth.cache_handler.get_cached_token()) is not None


def track_info(playback):
    if not playback or not playback.get("item"):
        return None
    item = playback["item"]
    images = item.get("album", {}).get("images", [])
    return {
        "name": item["name"],
        "artist": ", ".join(a["name"] for a in item.get("artists", [])),
        "image": images[0]["url"] if images else None,
        "playing": playback["is_playing"],
    }


@app.get("/login")
def login():
    return RedirectResponse(auth.get_authorize_url())


@app.get("/callback")
def callback(code: str | None = None, state: str | None = None):
    if not code or state != auth.state:
        raise HTTPException(400, "Spotify login failed or was cancelled")
    auth.get_access_token(code, as_dict=False, check_cache=False)
    return RedirectResponse(FRONTEND)


@app.get("/api/status")
def status():
    if not logged_in():
        return {"logged_in": False, "track": None}
    return {"logged_in": True, "track": track_info(sp.current_playback())}


@app.post("/api/control")
def control(body: Control):
    global saved_volume
    if not logged_in():
        raise HTTPException(401, "Log in with Spotify first")
    playback = sp.current_playback()
    if not playback:
        raise HTTPException(409, "No active device: start playing something in Spotify first")
    try:
        match body.action:
            case "play_pause":
                if playback["is_playing"]:
                    sp.pause_playback()
                else:
                    sp.start_playback()
            case "next":
                sp.next_track()
            case "previous":
                sp.previous_track()
            case "mute":
                device = playback["device"]
                if not device["supports_volume"]:
                    raise HTTPException(409, f"{device['name']} doesn't allow volume control")
                if device["volume_percent"] > 0:
                    saved_volume = device["volume_percent"]
                    sp.volume(0)
                else:
                    sp.volume(saved_volume)
            case "like":
                if not playback.get("item"):
                    raise HTTPException(409, "Nothing is playing")
                sp.current_user_saved_tracks_add([playback["item"]["uri"]])
    except SpotifyException as e:
        raise HTTPException(502, f"Spotify: {e.msg}")
    return {"action": body.action, "track": track_info(sp.current_playback())}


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