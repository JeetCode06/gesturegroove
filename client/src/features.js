export function normalize(points, handedness, width, height) {
  const wrist = points[0];
  const mirror = handedness === "Left" ? -1 : 1;
  const rel = points.map((p) => [(p.x - wrist.x) * width * mirror, (p.y - wrist.y) * height]);
  const angle = Math.atan2(rel[9][0], -rel[9][1]);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const upright = rel.map(([x, y]) => [x * cos + y * sin, -x * sin + y * cos]);
  const scale = Math.max(...upright.map(([x, y]) => Math.hypot(x, y)));
  return upright.flatMap(([x, y]) => [x / scale, y / scale]);
}