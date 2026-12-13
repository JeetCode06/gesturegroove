export function normalize(points, handedness, width, height) {
  const wrist = points[0];
  const mirror = handedness === "Left" ? -1 : 1;
  const rel = points.map((p) => [(p.x - wrist.x) * width * mirror, (p.y - wrist.y) * height]);
  const scale = Math.max(...rel.map(([x, y]) => Math.hypot(x, y)));
  return rel.flatMap(([x, y]) => [x / scale, y / scale]);
}