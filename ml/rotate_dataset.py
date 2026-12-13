import csv
from pathlib import Path

import numpy as np

path = Path(__file__).resolve().parent / "data" / "landmarks.csv"
with path.open(newline="") as f:
    header, *rows = list(csv.reader(f))

labels = [row[0] for row in rows]
points = np.array([row[1:] for row in rows], dtype=float).reshape(-1, 21, 2)
x, y = points[..., 0], points[..., 1]
angle = np.arctan2(x[:, 9], -y[:, 9])[:, None]
cos, sin = np.cos(angle), np.sin(angle)
upright = np.stack([x * cos + y * sin, -x * sin + y * cos], axis=-1).reshape(len(rows), -1)

with path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows([label, *values] for label, values in zip(labels, upright.round(6).tolist()))
print(f"Rotated {len(rows)} rows upright")