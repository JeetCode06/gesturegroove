import math
from collections import Counter, deque
from dataclasses import dataclass

ACTIONS = {"open_palm": "play_pause", "two_fingers": "next", "thumbs_up": "like", "pinch": "mute"}


@dataclass(frozen=True)
class Settings:
    min_confidence: float = 0.8
    hold_ms: float = 800
    release_ms: float = 600
    share: float = 0.75
    cooldown_ms: float = 1500
    min_hand: float = 0.04
    max_speed: float = 1.5
    speed_ms: float = 150
    swipe_ms: float = 700
    swipe_distance: float = 2.0
    swipe_gap_ms: float = 250


@dataclass(frozen=True)
class Hand:
    gesture: str
    confidence: float
    x: float
    y: float
    size: float
    width: float
    open: bool


class GestureMachine:
    def __init__(self, settings=Settings()):
        self.s = settings
        self.history = deque()
        self.trail = deque()
        self.armed = True
        self.last_fire = -math.inf
        self.stable = "none"
        self.note = ""

    def update(self, t, hand):
        self._track(t, hand)
        self.history.append((t, self._label(t, hand)))
        keep = max(self.s.hold_ms, self.s.release_ms) + 200
        while self.history[0][0] < t - keep:
            self.history.popleft()

        self.stable = self._held(t)
        released = self._share(t, self.s.release_ms).get("none", 0) >= self.s.share
        if released and t - self.last_fire >= self.s.release_ms:
            self.armed = True
        if self._swiped(hand):
            return self._fire(t, "previous")
        if self.armed and self.stable in ACTIONS:
            return self._fire(t, ACTIONS[self.stable])
        return None

    def _track(self, t, hand):
        if hand is None:
            return
        if self.trail and t - self.trail[-1][0] > self.s.swipe_gap_ms:
            self.trail.clear()
        self.trail.append((t, hand.x, hand.y, hand.size, hand.open))
        while t - self.trail[0][0] > self.s.swipe_ms:
            self.trail.popleft()

    def _label(self, t, hand):
        self.note = ""
        if hand is None:
            return "none"
        if hand.size < self.s.min_hand * hand.width:
            self.note = "too far, move closer"
            return "none"
        if self._speed(t, hand) > self.s.max_speed:
            self.note = "moving"
            return "none"
        if hand.confidence < self.s.min_confidence:
            return "none"
        return hand.gesture

    def _speed(self, t, hand):
        past = next((p for p in self.trail if t - p[0] <= self.s.speed_ms), None)
        if past is None or t - past[0] < 50:
            return 0.0
        distance = math.hypot(hand.x - past[1], hand.y - past[2]) / hand.size
        return distance / ((t - past[0]) / 1000)

    def _share(self, t, span):
        if self.history[0][0] > t - span:
            return {}
        window = [label for when, label in self.history if when >= t - span]
        return {label: count / len(window) for label, count in Counter(window).items()}

    def _held(self, t):
        shares = self._share(t, self.s.hold_ms)
        gestures = [(share, label) for label, share in shares.items() if label != "none"]
        if gestures:
            share, label = max(gestures)
            if share >= self.s.share:
                return label
        return "none"

    def _swiped(self, hand):
        if hand is None or not self.trail:
            return False
        _, x, y, size, _ = self.trail[0]
        dx = (hand.x - x) / size
        dy = (hand.y - y) / size
        open_enough = sum(p[4] for p in self.trail) * 3 >= len(self.trail)
        return dx > self.s.swipe_distance and abs(dy) < dx and open_enough

    def _fire(self, t, action):
        if t - self.last_fire < self.s.cooldown_ms:
            return None
        self.last_fire = t
        self.armed = False
        self.trail.clear()
        return action
