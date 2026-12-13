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
const SWIPE_MS = 700;
const SWIPE_DISTANCE = 2;
const SWIPE_GAP_MS = 250;
const COOLDOWN_MS = 1500;
const ACTIONS = { open_palm: "play_pause", two_fingers: "next", thumbs_up: "like", pinch: "mute" };
const GESTURE_NAMES = { none: "No gesture", open_palm: "Open palm", two_fingers: "Two fingers", thumbs_up: "Thumbs up", pinch: "Pinch" };
const ACTION_NAMES = { play_pause: "Play / pause", next: "Next", previous: "Previous", mute: "Mute", like: "Like" };

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const statusText = document.getElementById("status");
const countsText = document.getElementById("counts");
const gestureText = document.getElementById("gesture");
const rawText = document.getElementById("raw");
const actionText = document.getElementById("action");
const ctx = canvas.getContext("2d");
const draw = new DrawingUtils(ctx);
const live = document.getElementById("live");
const home = document.getElementById("home");
const popout = document.getElementById("popout");
const away = document.getElementById("away");
const restore = document.getElementById("restore");
const guideRows = document.querySelectorAll("[data-gesture]");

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
const trail = [];
let swipePeak = { dx: 0, at: 0 };
let lastAction = "";
let pip = null;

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
  gestureText.textContent = GESTURE_NAMES[stable];
  gestureText.classList.toggle("active", stable !== "none");
  for (const row of guideRows) row.classList.toggle("active", row.dataset.gesture === stable);
  if (stable !== lastStable && ACTIONS[stable] && canAct()) {
    trigger(ACTIONS[stable]);
  }
  lastStable = stable;
}

const canAct = () => !recording && performance.now() - lastActionAt > COOLDOWN_MS;

const isOpen = (f) => [8, 12, 16].every((i) => Math.hypot(f[2 * i], f[2 * i + 1]) > 0.8);

// Wrist travel over the last SWIPE_MS, in hand sizes. Positive x in the raw frame is
// the user's left (the preview is mirrored). Runs every frame so fast swipes get enough samples.
function swiped(points, hand) {
  const now = performance.now();
  const x = points[0].x * canvas.width;
  const y = points[0].y * canvas.height;
  const size = Math.hypot(points[9].x * canvas.width - x, points[9].y * canvas.height - y);
  const open = isOpen(normalize(points, hand, canvas.width, canvas.height));
  if (trail.length > 0 && now - trail.at(-1).t > SWIPE_GAP_MS) trail.length = 0;
  trail.push({ x, y, size, open, t: now });
  while (now - trail[0].t > SWIPE_MS) trail.shift();
  const start = trail[0];
  const dx = (x - start.x) / start.size;
  const dy = (y - start.y) / start.size;
  if (dx > swipePeak.dx || now - swipePeak.at > 1500) swipePeak = { dx, at: now };
  const openEnough = trail.filter((s) => s.open).length * 3 >= trail.length;
  return dx > SWIPE_DISTANCE && Math.abs(dy) < dx && openEnough;
}

function swipeNote() {
  if (swipePeak.dx < 1) return "";
  const blocked = performance.now() - lastActionAt < COOLDOWN_MS && lastAction !== "previous" ? ` (cooldown after ${lastAction})` : "";
  return ` · swipe ${swipePeak.dx.toFixed(1)}/${SWIPE_DISTANCE}${blocked}`;
}

const pollStatus = () => refreshStatus().catch(() => {});

function trigger(action) {
  lastActionAt = performance.now();
  lastAction = action;
  actionText.textContent = `${ACTION_NAMES[action]}...`;
  control(action)
    .then((data) => {
      actionText.textContent = data.note ?? `${ACTION_NAMES[action]} ✓`;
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

function classify(points, hand) {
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
    if (!busy) void predict(features);
  }
}

function showHand(points, hand) {
  draw.drawConnectors(points, HandLandmarker.HAND_CONNECTIONS, { color: "#22c55e", lineWidth: 3 });
  draw.drawLandmarks(points, { color: "#ef4444", radius: 3 });
  if (swiped(points, hand) && canAct()) {
    trail.length = 0;
    trigger("previous");
  }
  if (frame % 3 === 0) classify(points, hand);
  statusText.textContent = `${hand} hand${note}${swipeNote()}`;
}

function showNoHand() {
  lastWrist = null;
  if (frame % 3 === 0) vote("none");
  statusText.textContent = "No hand";
}

function recordingNote() {
  const wait = recordFrom - performance.now();
  return wait > 0 ? ` · get ready: ${recording} in ${Math.ceil(wait / 1000)}` : ` · REC ${recording}: ${rows.length}`;
}

function loop() {
  if (video.currentTime !== lastTime) {
    lastTime = video.currentTime;
    frame++;
    const result = landmarker.detectForVideo(video, performance.now());
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (result.landmarks.length > 0) {
      showHand(result.landmarks[0], result.handedness[0][0].categoryName);
    } else {
      showNoHand();
    }
    if (recording) statusText.textContent += recordingNote();
  }
  (pip ?? window).requestAnimationFrame(loop);
}

async function openPip() {
  pip = await documentPictureInPicture.requestWindow({ width: 360, height: 150 });
  for (const node of document.head.querySelectorAll("style, link[rel=stylesheet]")) {
    pip.document.head.append(node.cloneNode(true));
  }
  pip.document.body.className = "pip";
  pip.document.body.append(live);
  away.hidden = false;
  popout.disabled = true;
  await video.play();
  pip.addEventListener("pagehide", () => {
    home.append(live);
    away.hidden = true;
    popout.disabled = false;
    pip = null;
    video.play();
    requestAnimationFrame(loop);
  });
}

if ("documentPictureInPicture" in window) {
  popout.addEventListener("click", () => openPip().catch((err) => alert(err.message)));
  restore.addEventListener("click", () => pip?.close());
} else {
  popout.disabled = true;
  popout.title = "Needs Chrome or Edge. Keep this tab visible instead.";
}

for (const button of document.querySelectorAll("[data-action]")) {
  button.addEventListener("click", () => trigger(button.dataset.action));
}

try {
  await showCounts();
} catch {
  countsText.textContent = "Sample counts unavailable (server offline?)";
}
await pollStatus();
setInterval(pollStatus, 5000);
loop();