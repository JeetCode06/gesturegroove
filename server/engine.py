import math
import os
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from ml.features import is_open, normalize
from server.classifier import classify
from server.gestures import GestureMachine, Hand

ML = Path(__file__).resolve().parent.parent / "ml"
LANDMARKER = ML / "hand_landmarker.task"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
PALM = (0, 5, 9, 13, 17)
CAMERA_MODES = [("Media Foundation MJPG", cv2.CAP_MSMF, "MJPG"), ("Media Foundation", cv2.CAP_MSMF, None), ("DirectShow MJPG", cv2.CAP_DSHOW, "MJPG"), ("DirectShow", cv2.CAP_DSHOW, None)]
WARMUP_MS = 2000
WIDTH = 640
TRIM = 10


def now_ms():
    return time.monotonic() * 1000


class Engine:
    def __init__(self, on_action):
        self.on_action = on_action
        self.machine = GestureMachine()
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.view = None
        self.view_no = 0
        self.encoded = (0, None)
        self.recording = None
        self.frame_no = 0
        self.fps = 0.0
        self.camera_ms = 0.0
        self.process_ms = 0.0
        self.last_frame_at = None
        self.state = {"error": None, "camera": None, "hand": None, "gesture": None, "confidence": 0.0, "last_action": None}

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopping.set()
        self.thread.join(timeout=3)

    def frame(self):
        with self.lock:
            view, number = self.view, self.view_no
        if view is None:
            return None
        encoded_no, jpeg = self.encoded
        if number != encoded_no:
            _, buffer = cv2.imencode(".jpg", cv2.flip(view, 1), [cv2.IMWRITE_JPEG_QUALITY, 75])
            jpeg = buffer.tobytes()
            self.encoded = (number, jpeg)
        return jpeg

    def snapshot(self):
        with self.lock:
            recording = self.recording
            return {
                **self.state,
                "stable": self.machine.stable,
                "armed": self.machine.armed,
                "note": self.machine.note,
                "fps": round(self.fps),
                "camera_ms": round(self.camera_ms),
                "process_ms": round(self.process_ms),
                "recording": recording and {
                    "label": recording["label"],
                    "count": len(recording["rows"]),
                    "ready_in": max(0, math.ceil((recording["from"] - now_ms()) / 1000)),
                },
            }

    def start_recording(self, label):
        with self.lock:
            self.recording = {"label": label, "from": now_ms() + WARMUP_MS, "rows": []}

    def stop_recording(self):
        with self.lock:
            recording, self.recording = self.recording, None
        if recording is None:
            return None, []
        return recording["label"], recording["rows"][:-TRIM]

    def _run(self):
        try:
            landmarker = self._landmarker()
            camera = self._camera()
        except Exception as e:
            self._set(error=str(e))
            return
        try:
            while not self.stopping.is_set():
                started = now_ms()
                ok, frame = camera.read()
                self.camera_ms = 0.9 * self.camera_ms + 0.1 * (now_ms() - started)
                if not ok:
                    self._set(error="The camera stopped sending frames")
                    time.sleep(0.5)
                    continue
                started = now_ms()
                self.process(landmarker, frame, started)
                self.process_ms = 0.9 * self.process_ms + 0.1 * (now_ms() - started)
        finally:
            camera.release()
            landmarker.close()

    def _landmarker(self):
        if not LANDMARKER.exists():
            partial = LANDMARKER.with_suffix(".part")
            urllib.request.urlretrieve(LANDMARKER_URL, partial)
            partial.replace(LANDMARKER)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        return vision.HandLandmarker.create_from_options(options)

    def _camera(self):
        index = int(os.getenv("CAMERA_INDEX", "0"))
        modes = CAMERA_MODES if os.name == "nt" else [("Default", cv2.CAP_ANY, None)]
        for name, backend, fourcc in modes:
            camera = cv2.VideoCapture(index, backend)
            if fourcc:
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if camera.isOpened() and self._camera_works(camera):
                self._set(camera=name)
                return camera
            camera.release()
        raise RuntimeError(f"Camera {index} gives no usable picture. Close other apps or tabs using it, or set CAMERA_INDEX in server/.env")

    @staticmethod
    def _camera_works(camera):
        start = time.monotonic()
        frames = 0
        while time.monotonic() - start < 3:
            ok, frame = camera.read()
            if ok:
                frames += 1
                if frames >= 10 and frame.mean() > 10:
                    return True
        return False

    def process(self, landmarker, frame, t):
        self.frame_no += 1
        height, width = frame.shape[:2]
        view = cv2.resize(frame, (WIDTH, round(height * WIDTH / width)), interpolation=cv2.INTER_AREA)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = landmarker.detect_for_video(image, int(t))

        hand, side, gesture, confidence = None, None, None, 0.0
        if result.hand_landmarks:
            points = [(p.x, p.y) for p in result.hand_landmarks[0]]
            side = result.handedness[0][0].category_name
            features = normalize(points, side, width, height)
            gesture, confidence, _ = classify(features)
            x = sum(points[i][0] for i in PALM) / len(PALM) * width
            y = sum(points[i][1] for i in PALM) / len(PALM) * height
            size = math.hypot((points[9][0] - points[0][0]) * width, (points[9][1] - points[0][1]) * height)
            hand = Hand(gesture, confidence, x, y, size, width, is_open(features))
            self._record(t, features)
            self._draw(view, points)

        action = self.machine.update(t, hand)
        if action and self.recording is None:
            threading.Thread(target=self._act, args=(action,), daemon=True).start()

        if self.last_frame_at is not None and t > self.last_frame_at:
            self.fps = 0.9 * self.fps + 0.1 * (1000 / (t - self.last_frame_at))
        self.last_frame_at = t

        with self.lock:
            self.view = view
            self.view_no += 1
            self.state.update(error=None, hand=side, gesture=gesture, confidence=round(confidence, 3))

    def _record(self, t, features):
        recording = self.recording
        if recording and t >= recording["from"] and self.frame_no % 3 == 0:
            recording["rows"].append(features)

    def _draw(self, frame, points):
        height, width = frame.shape[:2]
        pixels = [(round(x * width), round(y * height)) for x, y in points]
        for start, end in CONNECTIONS:
            cv2.line(frame, pixels[start], pixels[end], (94, 197, 34), 2, cv2.LINE_AA)
        for pixel in pixels:
            cv2.circle(frame, pixel, 3, (68, 68, 239), -1, cv2.LINE_AA)

    def _act(self, action):
        try:
            message = self.on_action(action)
        except Exception as e:
            message = getattr(e, "message", None) or str(e)
        self._set(last_action={"action": action, "message": message, "at": time.time()})

    def _set(self, **changes):
        with self.lock:
            self.state.update(changes)
