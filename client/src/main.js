import "./style.css";
import { control, refreshStatus } from "./spotify.js";

const KEYS = { 1: "open_palm", 2: "thumbs_up", 3: "two_fingers", 4: "pinch", 5: "none" };
const GESTURE_NAMES = { none: "No gesture", open_palm: "Open palm", two_fingers: "Two fingers", thumbs_up: "Thumbs up", pinch: "Pinch" };
const ACTION_NAMES = { play_pause: "Play / pause", next: "Next", previous: "Previous", mute: "Mute", like: "Like" };

const feed = document.getElementById("feed");
const gestureText = document.getElementById("gesture");
const actionText = document.getElementById("action");
const statusText = document.getElementById("status");
const rawText = document.getElementById("raw");
const countsText = document.getElementById("counts");
const guideRows = document.querySelectorAll("[data-gesture]");

let recording = null;
let lastActionAt = null;

const pollStatus = () => refreshStatus().catch(() => {});

async function post(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail);
  return data;
}

function showAction(action, message) {
  actionText.textContent = message ?? `${ACTION_NAMES[action]} ✓`;
  setTimeout(pollStatus, 800);
}

function recordingText(rec) {
  if (!rec) return "";
  return rec.ready_in > 0 ? `get ready: ${rec.label} in ${rec.ready_in}` : `REC ${rec.label}: ${rec.count}`;
}

function showState(state) {
  gestureText.textContent = GESTURE_NAMES[state.stable];
  gestureText.classList.toggle("active", state.stable !== "none");
  for (const row of guideRows) row.classList.toggle("active", row.dataset.gesture === state.stable);
  rawText.textContent = state.gesture ? `· raw: ${state.gesture} ${state.confidence.toFixed(2)}` : "";
  const hand = state.hand ? `${state.hand} hand` : "No hand";
  const parts = state.error ? [state.error] : [hand, state.note, `${state.fps} fps`, state.camera, recordingText(state.recording)];
  statusText.textContent = parts.filter(Boolean).join(" · ");
  const last = state.last_action;
  if (last && last.at !== lastActionAt) {
    if (lastActionAt !== null) showAction(last.action, last.message);
    lastActionAt = last.at;
  }
}

async function pollState() {
  try {
    const res = await fetch("/api/state");
    showState(await res.json());
  } catch {
    statusText.textContent = "Server offline";
  }
  setTimeout(pollState, 150);
}

async function showCounts() {
  const res = await fetch("/api/samples");
  const counts = await res.json();
  countsText.textContent = Object.values(KEYS).map((label) => `${label}: ${counts[label] ?? 0}`).join(" · ");
}

addEventListener("keydown", (e) => {
  if (e.repeat) return;
  if (e.key === "Escape" && recording) {
    recording = null;
    post("/api/record/stop?save=false").catch((err) => alert(err.message));
  } else if (KEYS[e.key] && !recording) {
    recording = KEYS[e.key];
    post("/api/record/start", { label: recording }).catch((err) => alert(err.message));
  } else if (KEYS[e.key] === recording) {
    recording = null;
    post("/api/record/stop").then(showCounts).catch((err) => alert(err.message));
  }
});

for (const button of document.querySelectorAll("[data-action]")) {
  const action = button.dataset.action;
  button.addEventListener("click", () => {
    control(action)
      .then((data) => showAction(action, data.message))
      .catch((err) => {
        actionText.textContent = err.message;
      });
  });
}

async function pollFeed() {
  try {
    const res = await fetch("/api/frame");
    if (res.ok) {
      const url = URL.createObjectURL(await res.blob());
      feed.addEventListener("load", () => URL.revokeObjectURL(url), { once: true });
      feed.src = url;
    }
  } catch {}
  setTimeout(pollFeed, 30);
}

showCounts().catch(() => {
  countsText.textContent = "Sample counts unavailable (server offline?)";
});
pollStatus();
setInterval(pollStatus, 5000);
pollState();
pollFeed();
