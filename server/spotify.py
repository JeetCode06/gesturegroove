import secrets
import time
from pathlib import Path

import spotipy
from dotenv import load_dotenv
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyOAuth

ROOT = Path(__file__).resolve().parent.parent
SCOPE = "user-read-playback-state user-modify-playback-state user-read-currently-playing user-library-modify"
STATE_LAG_S = 3

load_dotenv(ROOT / "server" / ".env")
auth = SpotifyOAuth(scope=SCOPE, cache_path=str(ROOT / ".cache"), state=secrets.token_urlsafe(16), open_browser=False)
sp = spotipy.Spotify(auth_manager=auth, requests_timeout=5)

saved_volume = 50
last_toggle = (None, 0.0)


class ControlError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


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


def current_track():
    return track_info(sp.current_playback()) if logged_in() else None


def control(action):
    global saved_volume, last_toggle
    if not logged_in():
        raise ControlError(401, "Connect Spotify first")
    playback = sp.current_playback()
    if not playback:
        raise ControlError(409, "No active device: start playing something in Spotify first")

    message = None
    match action:
        case "play_pause":
            playing = playback["is_playing"]
            state, when = last_toggle
            if state is not None and time.monotonic() - when < STATE_LAG_S:
                playing = state
            if playing:
                sp.pause_playback()
            else:
                sp.start_playback()
            last_toggle = (not playing, time.monotonic())
        case "next":
            sp.next_track()
        case "previous":
            try:
                sp.previous_track()
            except SpotifyException:
                sp.seek_track(0)
                message = "Spotify won't go back from here, so the song restarted"
        case "mute":
            device = playback["device"]
            if not device["supports_volume"]:
                raise ControlError(409, f"{device['name']} doesn't allow volume control")
            if device["volume_percent"] > 0:
                saved_volume = device["volume_percent"]
                sp.volume(0)
            else:
                sp.volume(saved_volume)
        case "like":
            if not playback.get("item"):
                raise ControlError(409, "Nothing is playing")
            sp.current_user_saved_tracks_add([playback["item"]["uri"]])
    return {"message": message, "track": track_info(sp.current_playback())}
