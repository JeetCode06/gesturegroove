import time
from dotenv import load_dotenv
import spotipy
from spotipy.oauth2 import SpotifyOAuth

load_dotenv()
sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
    scope="user-read-playback-state user-modify-playback-state user-read-currently-playing user-library-modify"
))

now = sp.current_playback()
if not now:
    raise SystemExit("No active device: open Spotify on your phone or PC and play something first.")
item = now["item"]
print("Playing:", item["name"], "by", item["artists"][0]["name"], "on", now["device"]["name"])

sp.pause_playback()
print("Paused, resuming in 3 seconds...")
time.sleep(3)
sp.start_playback()
print("Resumed. Spotify control works.")