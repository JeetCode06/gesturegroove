import "./style.css";
import { FilesetResolver, HandLandmarker, DrawingUtils } from "@mediapipe/tasks-vision";
import { normalize } from "./features.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const KEYS = { 1: "open_palm", 2: "thumbs_up", 3: "two_fingers", 4: "pinch", 5: "none" };
const WARMUP_MS = 2000;
const TRIM = 10;
const WINDOW = 10;
const MIN_CONFIDENCE = 0.8;
const MIN_VOTES = 6;

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const statusText = document.getElementById("status");
const countsText = document.getElementById("counts");
const gestureText = document.getElementById("gesture");
const rawText = document.getElementById("raw");
const ctx = canvas.getContext("2d");
const draw = new DrawingUtils(ctx);

let recording = null;
let rows = [];
let recordFrom = 0;
let frame = 0;
const recent = [];
let busy = false;

const vision = await FilesetResolver.forVisionTasks(WASM);
const landmarker = await HandLandmarker.createFromOptions(vision, {
  baseOptions: { modelAssetPath: MODEL, delegate: "GPU" },
  runningMode: "VIDEO",
  numHands: 1,
});

video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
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
  gestureText.textContent = votes >= MIN_VOTES ? top : "none";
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
        const features = normalize(points, hand, canvas.width, canvas.height);
        if (recording && performance.now() >= recordFrom) rows.push(features);
        if (!busy) predict(features);
      }
      statusText.textContent = `${hand} hand`;
    } else {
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
loop();