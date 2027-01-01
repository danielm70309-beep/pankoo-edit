"""Motion blur styles. A style says how long the shutter is open and how much each moment in that time counts. Settings copied
from the "blur" program can be pasted: length, weighting, gamma and its colour filters are used. Its interpolation, encoder and
duplicate settings are not, because pictures in between are made here from the measured movement."""
import json
import re

import cv2
import numpy as np

from . import gpu

KINDS = ("equal", "gaussian", "gaussian_reverse", "gaussian_sym", "pyramid", "vegas")
PLAIN = {"amount": 1.0, "fps": 60.0, "weighting": "equal", "std": 2.0, "mean": 2.0, "bound": [0.0, 2.0], "gamma": 1.0,
         "brightness": 1.0, "saturation": 1.0, "contrast": 1.0}
STYLES = {
    "natural": {"name": "Natural", "about": "Like a camera. Only fast movement streaks, everything else stays sharp.", "spec": None},
    "allyly": {"name": "allyly", "about": "Long, smooth streaks that end sharp on the current picture, with a little more contrast.",
               "spec": {**PLAIN, "amount": 1.15, "weighting": "gaussian", "std": 1.0, "mean": 2.0, "bound": [0.0, 2.0], "brightness": 1.01, "contrast": 1.08}},
    "even": {"name": "Even", "about": "Every moment counts the same, the classic frame blending look.", "spec": {**PLAIN}},
    "soft": {"name": "Soft", "about": "Fades in and out, the gentlest streaks.", "spec": {**PLAIN, "weighting": "gaussian_sym", "std": 1.0}},
    "heavy": {"name": "Heavy", "about": "Almost two frames of light. Strong and dreamy, details get lost.", "spec": {**PLAIN, "amount": 1.8, "weighting": "pyramid"}}}


def parse(text):
    """A style from settings of the blur program."""
    raw = {}
    for line in str(text)[:20000].splitlines():
        k, sep, v = line.partition(":")
        if sep and not line.strip().startswith(("-", "[", "#")):
            raw[" ".join(k.lower().split())] = v.strip()
    if "blur amount" not in raw:
        raise ValueError("These are not settings of the blur program: the line “blur amount” is missing.")

    def number(key, default, lo, hi):
        try:
            x = float(raw.get(key, default))
        except ValueError:
            raise ValueError(f"“{key}: {raw[key]}” is not a number.") from None
        if x != x:
            raise ValueError(f"“{key}” is not a number.")
        return min(max(x, lo), hi)
    if raw.get("blur", "true").lower() == "false":
        raise ValueError("Blur is switched off in these settings (blur: false).")
    kind = raw.get("blur weighting", "equal").lower()
    if kind.startswith("["):
        try:
            kind = [min(max(float(x), 0.0), 1000.0) for x in json.loads(kind)][:200]
        except (ValueError, TypeError):
            kind = []
        if len(kind) < 2 or not sum(kind) > 0:
            raise ValueError("The list of blur weights could not be read.")
    elif kind not in KINDS:
        raise ValueError(f"The blur weighting “{kind}” is not known here. Known: {', '.join(KINDS)}, or a list like [1, 2, 3].")
    try:
        low, high = (min(max(float(x), -20), 20) for x in re.findall(r"-?\d+(?:\.\d+)?", raw.get("blur weighting gaussian bound", "[0,2]")))
    except ValueError:
        raise ValueError("“blur weighting gaussian bound” needs two numbers, like [0,2].") from None
    tint = raw.get("filters", "true").lower() != "false"
    spec = {"amount": number("blur amount", 1, 0, 4), "fps": number("blur output fps", 60, 15, 480), "weighting": kind,
            "std": number("blur weighting gaussian std dev", 2, 0.05, 20), "mean": number("blur weighting gaussian mean", 2, -20, 20), "bound": [low, high],
            "gamma": number("blur gamma", 1, 0.2, 5), **{k: number(k, 1, 0, 2) if tint else 1.0 for k in ("brightness", "saturation", "contrast")}}
    if spec["amount"] < 0.01:
        raise ValueError("The blur amount is 0, so there would be no blur.")
    return spec


def curve(spec, n):
    """How much each of n moments counts, oldest first. Sums to 1."""
    kind, i = spec["weighting"], np.arange(n)
    if isinstance(kind, list):
        w = np.interp(np.linspace(0, len(kind) - 1, n), np.arange(len(kind)), kind)
    elif kind in ("gaussian", "gaussian_reverse"):
        w = np.exp(-(np.linspace(*spec["bound"], n) - spec["mean"]) ** 2 / (2 * spec["std"] ** 2))
        w = w[::-1] if kind == "gaussian_reverse" else w
    elif kind == "gaussian_sym":
        far = max(abs(x) for x in spec["bound"]) or 1.0
        w = np.exp(-np.linspace(-far, far, n) ** 2 / (2 * spec["std"] ** 2))
    elif kind == "pyramid":
        w = (n + 1) / 2 - np.abs(i - (n - 1) / 2)
    elif kind == "vegas":
        w = np.where((i == 0) | (i == n - 1), 1.0, 2.0)
    else:
        w = np.ones(n)
    return w / w.sum() if w.sum() > 1e-9 else np.ones(n) / n


class Steady:
    """Keeps blur from flickering. A picture that is shown twice keeps its streaks, and blur comes and goes over a few pictures
    instead of being there in one and gone in the next."""

    def __init__(self):
        self.last, self.gain, self.held = None, 0.0, 0

    def again(self):
        """The same picture once more: the same movement, for as long as a slower recording repeats its pictures."""
        self.held += 1
        return self.ease(self.last, 1.0 if self.held <= 4 else 0.0) if self.last is not None else None

    def still(self):
        """Nothing really moves."""
        return self.ease(self.last, 0.0) if self.last is not None else None

    def moving(self, f, want):
        self.held = 0
        if self.last is None:
            self.gain = want
        else:
            f = 0.7 * f + 0.3 * self.last                   # recorders do not take their pictures at perfectly even times
        self.last = f
        return self.ease(f, want)

    def ease(self, f, want):
        want = min(want, self.gain) if want == 1.0 and self.held else want
        self.gain += min(0.34, max(-0.34, want - self.gain))
        if self.gain < 0.04:
            self.last = None
            return None
        return f * self.gain

    def cut(self):
        """A menu or a jump."""
        self.last, self.gain, self.held = None, 0.0, 0
        return None


class Streak:
    """Blends many moments between the last picture and this one, each moved along the measured movement. The newest moment is
    the real picture, so hits stay on their frame."""
    STEPS = 6                                               # each step is a short streak itself: 48 moments in all

    def __init__(self, spec, strength, dt):
        self.spec, self.k = spec, strength * spec["amount"] / spec["fps"] / dt
        self.flow, self.prev = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST), None
        self.steady = Steady()
        self.weights = curve(spec, self.STEPS * 8).reshape(self.STEPS, 8).sum(1)[::-1]      # newest first
        s = min(strength, 1.0)
        x = np.arange(256, dtype=np.float64)
        x = ((x - 127.5) * (1 + (spec["contrast"] - 1) * s) + 127.5) * (1 + (spec["brightness"] - 1) * s)
        self.table = None if np.abs(x - np.arange(256)).max() < 0.5 else np.clip(np.round(x), 0, 255).astype(np.uint8)
        self.sat = 1 + (spec["saturation"] - 1) * s

    def tone(self, img):
        """The colour filters of the style."""
        if abs(self.sat - 1) > 0.004:
            img = cv2.transform(img, np.float32([[(1 - self.sat) * l + (self.sat if i == j else 0) for j, l in enumerate((0.0722, 0.7152, 0.2126))] for i in range(3)]))
        return cv2.LUT(img, self.table) if self.table is not None else img

    def movement(self, img):
        """Where every part of the picture came from, in pixels on a small grid, or None if nothing really moved."""
        h, w = img.shape[:2]
        size = (320, max(32, round(320 * h / w / 2) * 2))
        g = cv2.resize(cv2.cvtColor(cv2.resize(img, (size[0] * 2, size[1] * 2), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
        old, self.prev = self.prev, g
        if old is None or self.k < 0.02:
            return None
        change = cv2.absdiff(g, old)
        if change.mean() < 0.05:
            return self.steady.again()
        if change.mean() < 0.8:
            return self.steady.still()
        f = self.flow.calc(g, old, None)
        yy, xx = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
        back = cv2.remap(old, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if cv2.absdiff(g, back).mean() > 0.75 * change.mean():      # a menu or a jump, not a movement
            return self.steady.cut()
        f = cv2.GaussianBlur(f, (0, 0), 3) * (w / size[0]) * self.k
        far = np.sqrt((f ** 2).sum(2, keepdims=True))
        return self.steady.moving(f * np.minimum(1, 0.16 * w / np.maximum(far, 1e-3)), float(np.clip((np.percentile(far, 90) - 1.0) / 1.5, 0, 1)))

    def step(self, img):
        f = self.movement(img)
        if f is None:
            return self.tone(img)
        h, w = img.shape[:2]
        try:
            out = self.blend(cv2.UMat(img), f, w, h) if gpu.ON and w * h > 300000 and gpu.ready() else None
        except cv2.error:
            out = None
        if out is None:                                     # on the processor at half size, and only where the streak is longer than a pixel or two
            a, b = w // 2, h // 2
            low = self.blend(cv2.resize(img, (a, b), interpolation=cv2.INTER_AREA), f / 2, a, b)
            k = cv2.resize(np.clip((np.sqrt((f ** 2).sum(2)) - 1.5) / 3.0, 0, 1), (w, h))
            out = cv2.blendLinear(cv2.resize(low, (w, h)), np.ascontiguousarray(img), k, 1 - k)
        x0, x1, y0 = int(0.335 * w), int(0.665 * w), int(0.865 * h)
        out[y0:, x0:x1] = img[y0:, x0:x1]                   # hearts and hotbar do not move
        return self.tone(out)

    def blend(self, x, f, w, h):
        card = isinstance(x, cv2.UMat)
        gx, gy = np.meshgrid(np.linspace(0, w - 1, f.shape[1], dtype=np.float32), np.linspace(0, h - 1, f.shape[0], dtype=np.float32))
        send = (lambda a: cv2.UMat(np.ascontiguousarray(a))) if card else (lambda a: a)

        def moved(pic, u):                                  # the picture as it was a fraction u of the shutter time ago
            mx, my = (cv2.resize(send(g - f[..., i] * u), (w, h)) for i, g in enumerate((gx, gy)))
            return cv2.remap(pic, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = self.spec["gamma"]
        if abs(g - 1) > 0.01:
            x = cv2.LUT(x, np.float32(255 * (np.arange(256) / 255) ** g))
        for part in (0.5, 0.25, 0.125):                     # a short streak first, then six of them one behind the other
            x = cv2.addWeighted(x, 0.5, moved(x, part / self.STEPS), 0.5, 0)
        total, out = 0.0, None
        for i, v in enumerate(self.weights):
            if v < 1e-4:
                continue
            total += float(v)
            pic = x if not i else moved(x, i / self.STEPS)
            out = pic if out is None else cv2.addWeighted(out, 1 - v / total, pic, v / total, 0)
        out = gpu.host(out)
        if abs(g - 1) > 0.01:
            out = np.round(255 * (np.clip(out, 0, 255) / 255) ** (1 / g)).astype(np.uint8)
        return out
