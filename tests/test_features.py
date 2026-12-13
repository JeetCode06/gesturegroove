import math

from ml.features import is_open, normalize

HAND = [(0.5, 0.8), (0.45, 0.75), (0.42, 0.7), (0.4, 0.65), (0.38, 0.6),
        (0.47, 0.6), (0.47, 0.5), (0.47, 0.44), (0.47, 0.39),
        (0.5, 0.59), (0.5, 0.48), (0.5, 0.41), (0.5, 0.36),
        (0.53, 0.6), (0.53, 0.5), (0.53, 0.44), (0.53, 0.4),
        (0.56, 0.62), (0.56, 0.55), (0.56, 0.5), (0.56, 0.46)]


def close(a, b):
    return all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip(a, b))


def test_wrist_is_origin_and_middle_knuckle_points_up():
    f = normalize(HAND, "Right", 1280, 720)
    assert f[0] == 0 and f[1] == 0
    assert math.isclose(f[18], 0, abs_tol=1e-9) and f[19] < 0
    assert math.isclose(max(math.hypot(f[2 * i], f[2 * i + 1]) for i in range(21)), 1)


def test_position_and_size_do_not_matter():
    moved = [(x * 0.5 + 0.1, y * 0.5 + 0.2) for x, y in HAND]
    assert close(normalize(HAND, "Right", 1280, 720), normalize(moved, "Right", 1280, 720))


def test_rotation_does_not_matter():
    angle = math.radians(30)
    cx, cy = HAND[0]
    rotated = []
    for x, y in HAND:
        px, py = (x - cx) * 1280, (y - cy) * 720
        rx, ry = px * math.cos(angle) - py * math.sin(angle), px * math.sin(angle) + py * math.cos(angle)
        rotated.append((cx + rx / 1280, cy + ry / 720))
    assert close(normalize(HAND, "Right", 1280, 720), normalize(rotated, "Right", 1280, 720))


def test_left_hand_is_mirrored_to_match_right():
    mirrored = [(1 - x, y) for x, y in HAND]
    assert close(normalize(HAND, "Right", 1280, 720), normalize(mirrored, "Left", 1280, 720))


def test_open_hand_check():
    assert is_open(normalize(HAND, "Right", 1280, 720))
