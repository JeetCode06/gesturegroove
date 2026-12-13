import math

TIPS = (8, 12, 16)


def normalize(points, handedness, width, height):
    wrist_x, wrist_y = points[0]
    mirror = -1 if handedness == "Left" else 1
    rel = [((x - wrist_x) * width * mirror, (y - wrist_y) * height) for x, y in points]
    angle = math.atan2(rel[9][0], -rel[9][1])
    cos, sin = math.cos(angle), math.sin(angle)
    upright = [(x * cos + y * sin, -x * sin + y * cos) for x, y in rel]
    scale = max(math.hypot(x, y) for x, y in upright)
    return [value / scale for x, y in upright for value in (x, y)]


def is_open(features):
    return all(math.hypot(features[2 * i], features[2 * i + 1]) > 0.8 for i in TIPS)
