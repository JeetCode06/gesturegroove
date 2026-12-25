# GestureGroove

[![tests](https://github.com/JeetCode06/gesturegroove/actions/workflows/test.yml/badge.svg)](https://github.com/JeetCode06/gesturegroove/actions/workflows/test.yml)

Control Spotify with hand gestures through your webcam. MediaPipe finds your hand, a classifier trained on my own dataset recognises the gesture, and the backend turns it into a Spotify command. Everything runs in a background process, so gestures keep working while the browser tab is hidden or closed.

| Gesture | How to make it | Action |
|---|---|---|
| ✋ Open palm | Fingers spread, palm facing the camera | Play / pause |
| ✌️ Two fingers | Index and middle up in a V | Next track |
| 👍 Thumbs up | Fist with the thumb pointing up | Like the song |
| 👌 Pinch | Thumb tip on index tip, other fingers relaxed | Mute / unmute |
| 👋 Swipe left | Open hand, quick level sweep to your left | Previous track |

Hold a gesture still for about a second. Relax your hand before repeating it.

## How it works

```mermaid
flowchart LR
    A[Webcam] -->|OpenCV| B[MediaPipe Hand Landmarker<br/>21 landmarks]
    B --> C[features.py<br/>42 normalised numbers]
    C --> D[Classifier<br/>calibrated SVM]
    D --> E[Gesture state machine]
    E -->|action| F[Spotify Web API]
    B -.annotated frame.-> G[Dashboard]
    E -.state.-> G
```

One background thread in the FastAPI server (`server/engine.py`) runs the whole pipeline for every camera frame:

1. **Capture.** OpenCV reads the webcam. On Windows it tries Media Foundation and DirectShow capture modes and keeps the first one that gives a bright picture at a real frame rate.
2. **Landmarks.** MediaPipe's Hand Landmarker (video mode, one hand) returns 21 points and whether it is a left or right hand.
3. **Features** (`ml/features.py`). The landmarks are made independent of where the hand is, how big it looks, which hand it is and how it is tilted:
   - subtract the wrist, so position doesn't matter
   - convert to pixels, so x and y use the same units
   - mirror left hands, so both hands give the same shape
   - rotate so the wrist-to-middle-knuckle line points straight up, so tilt doesn't matter
   - divide by the largest distance from the wrist, so size and distance don't matter
4. **Classify** (`server/classifier.py`). The model returns a probability for each of the five classes (four gestures and `none`).
5. **Decide** (`server/gestures.py`). A small state machine turns noisy per-frame predictions into deliberate actions:
   - predictions under 0.8 confidence, hands too far away and moving hands count as `none`
   - a gesture fires when it makes up at least 75% of the last 0.8 s
   - after firing, it re-arms only once `none` has made up 75% of 0.6 s (hysteresis), so one long hold never fires twice
   - a 1.5 s cooldown sits between actions
   - swipe left is detected from palm movement (more than 2 hand-lengths, mostly horizontal, in under 0.7 s), not by the classifier
6. **Act** (`server/spotify.py`). The action is sent to Spotify on its own thread, so network delay never stalls the camera.

The dashboard (`client/`) only displays what the server is doing: the annotated video, the current gesture, the playing track, fallback buttons, a gesture guide and the data recorder.

## Dataset

I recorded my own dataset with the recorder built into the dashboard. Press `1`–`5` to start a take for a label, press the same key to save it, or press Esc to discard it.

- Each take ignores the first 2 seconds (getting into position) and drops the last second (reaching for the keyboard).
- Every third frame is kept, about 10 samples a second, so consecutive samples aren't near-duplicates.
- Takes vary position, distance, tilt and hand (left and right), and were recorded under different lighting.
- `none` includes hard negatives: typing, reaching for the mouse, drinking water, touching my face, and moving between gestures.

| Class | Samples |
|---|---|
| none | 1,137 |
| two_fingers | 556 |
| thumbs_up | 492 |
| open_palm | 488 |
| pinch | 479 |

`ml/data/landmarks_v1.csv` is the first dataset, kept for comparison (see below).

## Training and evaluation

```bash
python ml/train.py
```

Recordings are continuous, so neighbouring rows are near-identical frames. A random train/test split would put near-copies of training rows in the test set and inflate the score (data leakage). Instead:

- **The test set is the last 20% of each class**, the most recent takes, which the model never sees during training.
- **Cross-validation uses `cv=5` without shuffling**, so every fold is tested on a stretch of recordings it hasn't seen.

| Model | 5-fold CV accuracy |
|---|---|
| **SVM (RBF, calibrated)** | **0.964 ± 0.029** |
| Random forest (200 trees) | 0.962 ± 0.026 |
| SVM + StandardScaler | 0.954 ± 0.029 |
| MLP (64, 32) + StandardScaler | 0.946 ± 0.038 |

The best model by cross-validation is scored on the held-out recordings, then retrained on all the data and saved to `ml/model.joblib`.

| Class | Precision | Recall |
|---|---|---|
| none | 0.90 | 0.92 |
| open_palm | 0.81 | 0.98 |
| pinch | 0.99 | 0.92 |
| thumbs_up | 0.93 | 0.97 |
| two_fingers | 1.00 | 0.82 |

**Held-out accuracy: 0.918.** The test part of `none` is mostly the hard negatives, the hardest movements in the dataset. Gesture precision matters most for this app: a false "next track" is worse than a missed one, because a miss just means you repeat the gesture.

The SVM is wrapped in `CalibratedClassifierCV` because a plain SVM gives distances, not probabilities, and the state machine needs a confidence to compare with 0.8.

![Confusion matrix](ml/confusion_matrix.png)

## API

**`POST /predict`**: hand landmarks → gesture.

```jsonc
// request
{ "landmarks": [[0.51, 0.80], [0.46, 0.75], "... 21 points of [x, y] or [x, y, z]"], "handedness": "Right", "width": 1280, "height": 720 }
// response
{ "gesture": "open_palm", "confidence": 0.97,
  "metadata": { "action": "play_pause", "probabilities": { "none": 0.01, "open_palm": 0.97, "...": 0.0 }, "handedness": "Right" } }
```

**`POST /control`**: gesture or action → Spotify.

```jsonc
// request: give an action, or a gesture that maps to one ("swipe_left" maps to "previous")
{ "gesture": "two_fingers" }
// response
{ "status": "ok", "action": "next", "message": null, "current_track": { "name": "...", "artist": "...", "image": "...", "playing": true } }
```

Errors: `401` if Spotify isn't connected, `409` if Spotify can't do it right now (no active device, a device without volume control), `502` if Spotify fails.

Other routes used by the dashboard:

| Route | Purpose |
|---|---|
| `GET /login`, `GET /callback` | Spotify OAuth (Authorization Code flow with a random `state` check) |
| `GET /api/state` | Current hand, gesture, confidence, state machine status, fps and timings |
| `GET /api/frame` | Latest annotated camera frame as a JPEG |
| `GET /api/status` | Spotify login state and the current track |
| `GET /api/samples` | Sample counts per label |
| `POST /api/record/start`, `POST /api/record/stop` | Recorder |

## Setup

You need Python 3.12+ (developed on 3.14), Node 22+, a webcam and a Spotify Premium account. Spotify requires Premium for apps in development mode.

1. **Spotify app.** In the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard), create an app with the redirect URI `http://127.0.0.1:8000/callback` and select **Web API**. Spotify doesn't accept `localhost` here.
2. **Configuration.** Copy `server/.env.example` to `server/.env` and fill in your client ID and secret. If you have more than one camera, set `CAMERA_INDEX`.
3. **Server**, from the project root:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   python -m uvicorn server.main:app --reload
   ```
   On the first start, the server downloads MediaPipe's hand model (about 8 MB) into `ml/`.
4. **Dashboard**, in a second terminal:
   ```bash
   cd client
   npm install
   npm run dev
   ```
   Open http://localhost:5173, click **Connect Spotify**, and start playing something in any Spotify app.
5. **Tests:** `python -m pytest`. 21 tests cover the feature normalisation and the gesture state machine.

To add data: open **Record training data** on the dashboard, record takes, run `python ml/train.py`, then restart the server so it loads the new model.

## Project structure

```
server/
  main.py         FastAPI routes and the server lifecycle
  engine.py       camera thread: OpenCV → MediaPipe → features → classifier → state machine
  gestures.py     gesture state machine (no camera or web code, so it is unit-tested)
  classifier.py   loads the model and returns probabilities
  spotify.py      OAuth and playback control
ml/
  features.py     landmark normalisation, shared by training, recording and live use
  train.py        compares models, evaluates them and saves the best
  data/           landmarks.csv (current dataset), landmarks_v1.csv (first attempt)
client/           Vite dashboard (plain JavaScript)
tests/            pytest suite
```

## Limitations

- Local and single-user. The server reads the webcam of the machine it runs on, so it can't be hosted online.
- About 15 fps on my laptop, because MediaPipe's Python version can't use the GPU on Windows. The decisions are time-based, so this doesn't affect gesture behaviour.
- Spotify development mode needs Premium and allows up to 5 test users.
- Mute needs a device that allows volume control through the API (desktop or web player; most phones don't).
- "Previous" falls back to restarting the song where Spotify refuses it, such as the first song of a playlist or radio.
- The dataset is one person's hands under a few lighting conditions. Other people's hands may need more data.
