"""Watches a finished edit like a second editor: measures every picture and the sound, compares with good edits, and says what to change.

It sees the finished video only, so it works for edits of other people too. What it claims was tested on faults that were put
into edits on purpose, see lab/tools/critic_test.py and knowledge/RESEARCH.md."""
import cv2
import numpy as np

from . import media, music

RATE = 60                                                   # pictures per second that are looked at
COLS = ("t", "light", "colour", "sharp", "change", "scene", "white", "black", "dx", "dy", "still")
# what ten edits that people like look like, lowest and highest normal value
NORMAL = {"change": (4.0, 12.5), "contrast": (0.65, 1.5), "scenes": (18, 50), "hits": (40, 80)}


class Eye:
    """Turns pictures into rows of numbers, one after the other."""

    def __init__(self):
        self.rows, self.last, self.hist = [], None, None

    def see(self, t, f):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        x = g.astype(np.float32)
        h = cv2.calcHist([f], [0, 1, 2], None, [6, 6, 6], [0, 256] * 3).ravel() / g.size
        sat = float((f.max(2).astype(int) - f.min(2)).mean())
        sharp = float(np.abs(np.diff(x, axis=1)).mean() + np.abs(np.diff(x, axis=0)).mean())
        row = [t, x.mean(), sat, sharp, 0, 0, (g > 245).mean(), (g < 12).mean(), 0, 0, 0]
        if self.last is not None:
            (dx, dy), _ = cv2.phaseCorrelate(cv2.resize(self.last, (80, 45)), cv2.resize(x, (80, 45)))
            d = np.abs(x - self.last)
            row[4:6], row[8:] = (d.mean(), np.abs(h - self.hist).sum() / 2), (dx / 80, dy / 45, d.max() < 1.5)
        self.rows.append(row)
        self.last, self.hist = x, h

    def table(self):
        return np.array(self.rows, np.float32)


def watch(path, cancel=None):
    """One row of numbers per picture."""
    v, eye = media.probe(path), Eye()
    fps = v["grid_fps"]
    skip = max(1, round(fps / RATE))
    for i, f in enumerate(media.frames(v, 0, v["duration"], size=(160, 90), hw=True, cancel=cancel)):
        if i % skip == 0:
            eye.see(i / fps, f)
    return eye.table()


def loudness(path):
    """Level of the sound every 50 ms."""
    a = media.load_audio(path, sr=8000, channels=1)[:, 0]
    n = len(a) // 400
    return np.sqrt((a[:n * 400].reshape(n, 400) ** 2).mean(1)) if n else np.zeros(1)


def spans(t, gap=0.25):
    out = []
    for x in t:
        if out and x - out[-1][1] < gap:
            out[-1][1] = float(x)
        else:
            out.append([float(x), float(x)])
    return out


def usual(v, n):
    """What is normal around each picture: the middle value of the seconds before and after."""
    k = np.arange(0, len(v), 6)
    return np.interp(np.arange(len(v)), k, [np.median(v[max(0, i - n):i + n + 1:3]) for i in k])


def hits(rows):
    """Moments at which the picture changes at once: cuts, flashes, explosions that fill the screen."""
    t, v = rows[:, 0], rows[:, 5].copy()
    v[1:] += np.maximum(np.abs(np.diff(rows[:, 1])) / 60, 0)
    out = []
    for i in np.argsort(-v):
        if v[i] < 0.22 or len(out) > 1.2 * t[-1]:
            break
        if all(abs(t[i] - x) > 0.22 for x in out):
            out.append(float(t[i]))
    return np.array(sorted(out))


def sync(rows, drums):
    """How far the picture is from the drums: (seconds, how sure). Positive: the sound comes too late."""
    h, lags = hits(rows), np.arange(-0.2, 0.2001, 0.01)
    if len(h) < 12 or len(drums) < 12:
        return 0.0, 0.0
    near = lambda x: np.exp(-0.5 * (np.abs(drums[None, :] - x[:, None]).min(1) / 0.022) ** 2)
    cur = np.array([near(h + q).mean() for q in lags])
    k = int(cur.argmax())
    far = np.abs(lags - lags[k]) > 0.05
    return float(lags[k]), float((cur[k] - cur[far].max()) / (cur.std() + 0.02))


def judge(rows, drums, loud):
    """What to change in this edit: [{fault, at, why, do}], most important first. Empty: nothing that it is sure about."""
    t, light, colour, sharp, change, scene, white, black, dx, dy, still = rows.T
    L, fps, out = float(t[-1]), 1 / max(float(np.median(np.diff(t))), 1e-3), []
    say = lambda fault, at, why, do: out.append({"fault": fault, "at": [round(float(x), 1) for x in at][:8], "why": why, "do": do})
    move = np.hypot(dx, dy)
    gaps = [s for s in spans(t[light < 9]) if s[1] - s[0] > 0.7 and s[0] > 1 and s[1] < L - 1.5]
    if gaps:
        say("black gap", [s[0] for s in gaps], f"{max(b - a for a, b in gaps):.1f} s of black in the middle", "Close the gap or shorten the fade")
    up = light > usual(light, 30) + 30
    flash = [s[0] for s in spans(t[up], 0.07)]
    worst = max([(sum(x <= y < x + 2 for y in flash), x) for x in flash] or [(0, 0)])
    if worst[0] >= 7:
        say("strobe", [worst[1]], f"{worst[0]} flashes within 2 seconds", "Keep the flash on the kill, remove the others")
    if np.mean(white) > 0.06 or np.mean(white > 0.3) > 0.06:
        say("burnt out", t[white > 0.3][:1], f"{100 * np.mean(white):.0f}% of the picture is pure white", "Less light and flashes")
    if np.median(light) < 32:
        say("too dark", [], f"brightness {np.median(light):.0f} of 255", "Raise the brightness, shorten dark effects")
    if np.median(colour) < 9:
        say("no colour", [], f"colour strength {np.median(colour):.0f}, good edits have about 35", "Saturation back to 100%")
    busy = change > 0.35 * np.median(change) if np.median(change) > 0 else change >= 0
    halt = float(np.mean(still))
    if halt > 0.25:
        say("stutters", [], f"{100 * halt:.0f}% of the pictures are repeats of the one before", "Export with the frame rate of the recording")
    if np.median(sharp) < 5.5:
        say("blurry", [], f"sharpness {np.median(sharp):.1f}, good edits have about 14", "Less motion blur, higher quality")
    jerk = (np.abs(np.diff(dx)) > 0.012) & (np.sign(dx[1:]) * np.sign(dx[:-1]) < 0) | (np.abs(np.diff(dy)) > 0.018) & (np.sign(dy[1:]) * np.sign(dy[:-1]) < 0)
    n = int(2 * fps)
    shaky = np.convolve(jerk, np.ones(n) / n, "valid") if len(jerk) > n else np.zeros(1)
    if np.median(shaky) > 0.2:
        say("always shaking", [], "the camera shakes all the time, so no hit stands out", "Shake only on kills")
    quiet = loud < 0.05 * max(np.percentile(loud, 80), 1e-6)
    mute = [s for s in spans(0.05 * np.flatnonzero(quiet), 0.11) if s[1] - s[0] > 1.2 and s[0] > 0.5 and s[1] < L - 1.5]
    if mute:
        say("no sound", [s[0] for s in mute], f"{max(b - a for a, b in mute):.1f} s without sound", "Check the song and the volume")
    lag, sure = sync(rows, drums)
    if sure > 0.5 and abs(lag) >= 0.06:
        say("off the beat", [], f"the picture is {abs(lag) * 1000:.0f} ms {'ahead of' if lag > 0 else 'behind'} the drums", f"Move the song by {-lag * 1000:+.0f} ms")
    cuts = [0.0] + [s[0] for s in spans(t[scene > 0.3])] + [L]
    a, b = max(zip(cuts, cuts[1:]), key=lambda x: x[1] - x[0])
    if b - a > 14 and not any(a < x < b for x in flash):
        say("nothing happens", [a], f"{b - a:.0f} s without a cut or a hit that stands out", "Shorten this clip or start it later")
    return out


FIX = {"strobe": {"light": 0.6}, "burnt out": {"light": 0.6}, "always shaking": {"shake": 0.5}, "blurry": {"blur": 0.3}}


def advise(rows, loud, blur=0.0):
    """For the program's own exports: what judge is sure about, then taste compared with good edits. "set" can be applied with one click."""
    out = [{**x, "sure": True, "set": FIX.get(x["fault"])} for x in judge(rows, np.zeros(0), loud)]
    change = rows[:, 4]
    if len(rows) > 600 and change.mean() > NORMAL["change"][1] and change.std() / change.mean() < NORMAL["contrast"][0] and blur < 0.35:
        out.append({"fault": "equally busy all the way", "at": [], "why": "the picture changes more than in good edits, and calm and hard parts look alike", "do": "Motion blur at 50% makes movement softer, so hits stand out", "sure": False, "set": {"blur": 0.5}})
    return out
