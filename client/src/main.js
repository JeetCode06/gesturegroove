import "./style.css";
import { FilesetResolver, HandLandmarker, DrawingUtils } from "@mediapipe/tasks-vision";
import { normalize } from "./features.js";
import { control, refreshStatus } from "./spotify.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const KEYS = { 1: "open_palm", 2: "thumbs_up", 3: "two_fingers", 4: "pinch", 5: "none" };
const WARMUP_MS = 2000;
const TRIM = 10;
const WINDOW = 10;
const MIN_CONFIDENCE = 0.8;
const MIN_VOTES = 8;
const MAX_MOTION = 0.15;
const MIN_HAND = 0.04;
const SWIPE_SAMPLES = 5;
const SWIPE_DISTANCE = 2.5;
const COOLDOWN_MS = 1500;
const ACTIONS = { open_palm: "play_pause", two_fingers: "next", thumbs_up: "like", pinch: "mute" };

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const statusText = document.getElementById("status");
const countsText = document.getElementById("counts");
const gestureText = document.getElementById("gesture");
const rawText = document.getElementById("raw");
const actionText = document.getElementById("action");
const ctx = canvas.getContext("2d");
const draw = new DrawingUtils(ctx);

let recording = null;
let rows = [];
let recordFrom = 0;
let frame = 0;
const recent = [];
let busy = false;
let lastStable = "none";
let lastActionAt = 0;
let lastWrist = null;
let note = "";

const vision = await FilesetResolver.forVisionTasks(WASM);
const landmarker = await HandLandmarker.createFromOptions(vision, {
  baseOptions: { modelAssetPath: MODEL, delegate: "GPU" },
  runningMode: "VIDEO",
  numHands: 1,
  minHandDetectionConfidence: 0.7,
  minHandPresenceConfidence: 0.7,
  minTrackingConfidence: 0.7,
});

video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
await video.play();
canvas.width = video.videoWidth;
canvas.height = video.videoHeight;

async function showCounts() {
  const res = await fetch("/api/samples");
  const counts = await res.json();
  countsText.textContent = Object.values(KEYS).map((label) => `${label}: ${counts[label] ?? 0}`).join(" · ");
}

async function save(label, data) {
  const res = await fetch("/api/samples", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label, rows: data }),
  });
  if (!res.ok) throw new Error(`Save failed: ${res.status}`);
  await showCounts();
}

function vote(label) {
  recent.push(label);
  if (recent.length > WINDOW) recent.shift();
  const counts = {};
  for (const g of recent) counts[g] = (counts[g] ?? 0) + 1;
  const [top, votes] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  const stable = votes >= MIN_VOTES ? top : "none";
  gestureText.textContent = stable;
  if (stable !== lastStable && ACTIONS[stable] && !recording && performance.now() - lastActionAt > COOLDOWN_MS) {
    trigger(ACTIONS[stable]);
  }
  lastStable = stable;
}

const pollStatus = () => refreshStatus().catch(() => {});

function trigger(action) {
  lastActionAt = performance.now();
  actionText.textContent = `${action}...`;
  control(action)
    .then(() => {
      actionText.textContent = `${action} ✓`;
      setTimeout(pollStatus, 800);
    })
    .catch((err) => {
      actionText.textContent = err.message;
    });
}

async function predict(features) {
  busy = true;
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ landmarks: features }),
    });
    if (!res.ok) throw new Error(`Predict failed: ${res.status}`);
    const { gesture, confidence } = await res.json();
    rawText.textContent = `raw: ${gesture} ${confidence.toFixed(2)}`;
    vote(confidence >= MIN_CONFIDENCE ? gesture : "none");
  } catch {
    rawText.textContent = "Prediction server offline";
  } finally {
    busy = false;
  }
}

addEventListener("keydown", (e) => {
  if (e.repeat) return;
  if (e.key === "Escape") {
    recording = null;
    rows = [];
  } else if (KEYS[e.key] && !recording) {
    recording = KEYS[e.key];
    rows = [];
    recordFrom = performance.now() + WARMUP_MS;
  } else if (KEYS[e.key] === recording) {
    const kept = rows.slice(0, -TRIM);
    if (kept.length > 0) save(recording, kept).catch((err) => alert(err.message));
    recording = null;
  }
});

let lastTime = -1;

function loop() {
  if (video.currentTime !== lastTime) {
    lastTime = video.currentTime;
    frame++;
    const result = landmarker.detectForVideo(video, performance.now());
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (result.landmarks.length > 0) {
      const points = result.landmarks[0];
      const hand = result.handedness[0][0].categoryName;
      draw.drawConnectors(points, HandLandmarker.HAND_CONNECTIONS, { color: "#22c55e", lineWidth: 3 });
      draw.drawLandmarks(points, { color: "#ef4444", radius: 3 });
            if (frame % 3 === 0) {
        const wrist = [points[0].x * canvas.width, points[0].y * canvas.height];
        const handSize = Math.hypot(points[9].x * canvas.width - wrist[0], points[9].y * canvas.height - wrist[1]);
        const motion = lastWrist ? Math.hypot(wrist[0] - lastWrist[0], wrist[1] - lastWrist[1]) / handSize : 0;
        lastWrist = wrist;
        const features = normalize(points, hand, canvas.width, canvas.height);
        if (recording && performance.now() >= recordFrom) rows.push(features);
        if (handSize < MIN_HAND * canvas.width) {
          note = " · too far, move closer";
          vote("none");
        } else if (motion > MAX_MOTION) {
          note = " · moving";
          vote("none");
        } else {
          note = "";
          if (!busy) predict(features);
        }
      }
      statusText.textContent = `${hand} hand${note}`;
    } else {
      lastWrist = null;
      if (frame % 3 === 0) vote("none");
      statusText.textContent = "No hand";
    }
    if (recording) {
      const wait = recordFrom - performance.now();
      statusText.textContent += wait > 0 ? ` · get ready: ${recording} in ${Math.ceil(wait / 1000)}` : ` · REC ${recording}: ${rows.length}`;
    }
  }
  requestAnimationFrame(loop);
}

showCounts();
pollStatus();
setInterval(pollStatus, 5000);
loop();