const loginLink = document.getElementById("login");
const connected = document.getElementById("connected");
const trackBox = document.getElementById("track");
const cover = document.getElementById("cover");
const title = document.getElementById("title");
const artist = document.getElementById("artist");

function showTrack(track) {
  trackBox.hidden = !track;
  if (!track) return;
  cover.src = track.image ?? "";
  title.textContent = track.name;
  artist.textContent = track.playing ? track.artist : `${track.artist} · paused`;
}

export async function refreshStatus() {
  const res = await fetch("/api/status");
  if (!res.ok) return;
  const { logged_in, track } = await res.json();
  loginLink.hidden = logged_in;
  connected.hidden = !logged_in;
  showTrack(track);
}

export async function control(action) {
  const res = await fetch("/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail);
  showTrack(data.current_track);
  return data;
}
