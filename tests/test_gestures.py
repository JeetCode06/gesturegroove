from server.gestures import GestureMachine, Hand

FPS = 30


def hand(gesture="open_palm", confidence=0.95, x=640, y=360, size=100, open_=True):
    return Hand(gesture, confidence, x, y, size, 1280, open_)


def hold(gesture, seconds, **kwargs):
    return [hand(gesture, **kwargs)] * round(seconds * FPS)


def nothing(seconds):
    return [None] * round(seconds * FPS)


def sweep(dx_per_frame, dy_per_frame, seconds, gesture="none"):
    frames = round(seconds * FPS)
    return [hand(gesture, x=400 + i * dx_per_frame, y=360 + i * dy_per_frame) for i in range(frames)]


def run(*parts):
    machine = GestureMachine()
    fired = []
    t = 0.0
    for part in parts:
        for h in part:
            action = machine.update(t, h)
            if action:
                fired.append((round(t), action))
            t += 1000 / FPS
    return fired


def actions(*parts):
    return [action for _, action in run(*parts)]


def test_held_gesture_fires_once():
    assert actions(hold("open_palm", 3)) == ["play_pause"]


def test_each_gesture_maps_to_its_action():
    for gesture, action in [("two_fingers", "next"), ("thumbs_up", "like"), ("pinch", "mute")]:
        assert actions(hold(gesture, 2)) == [action]


def test_short_pose_does_not_fire():
    assert actions(hold("open_palm", 0.5)) == []


def test_flicker_while_holding_does_not_fire_twice():
    flicker = []
    for _ in range(6):
        flicker += hold("open_palm", 0.4) + hold("open_palm", 0.1, confidence=0.5)
    assert actions(flicker) == ["play_pause"]


def test_release_rearms():
    assert actions(hold("open_palm", 1.5), nothing(1), hold("open_palm", 1.5)) == ["play_pause", "play_pause"]


def test_brief_dropout_does_not_rearm():
    assert actions(hold("open_palm", 1.5), nothing(0.2), hold("open_palm", 1.5)) == ["play_pause"]


def test_low_confidence_is_ignored():
    assert actions(hold("open_palm", 2, confidence=0.6)) == []


def test_hand_too_far_is_ignored():
    assert actions(hold("open_palm", 2, size=30)) == []


def test_moving_hand_is_ignored():
    assert actions(sweep(0, 10, 2, gesture="open_palm")) == []


def test_swipe_left_fires_previous():
    assert actions(sweep(25, 0, 0.6)) == ["previous"]


def test_swipe_right_is_ignored():
    assert actions(sweep(-25, 0, 0.6)) == []


def test_slow_drift_is_not_a_swipe():
    assert actions(sweep(2, 0, 3)) == []


def test_diagonal_move_is_not_a_swipe():
    assert actions(sweep(25, 30, 0.6)) == []


def test_swipe_survives_short_tracking_loss():
    path = sweep(25, 0, 0.6)
    assert actions(path[:4] + nothing(0.1) + path[7:]) == ["previous"]


def test_open_palm_after_swipe_does_not_play():
    assert actions(sweep(25, 0, 0.6), hold("open_palm", 2, x=800)) == ["previous"]


def test_cooldown_spaces_out_actions():
    fired = run(hold("two_fingers", 0.9), nothing(0.65), hold("open_palm", 2))
    assert [action for _, action in fired] == ["next", "play_pause"]
    assert fired[1][0] - fired[0][0] >= 1500
