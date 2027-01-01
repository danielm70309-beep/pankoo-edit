"""Valorant: your kills and deaths, read from the kill feed, and moments where the desktop covers the game.

The feed marks your own rows with a thin yellow frame around your half. Your half is on the left for a kill and on the right
for a death, and the half of the victim or killer is red. Nothing is guessed from flashes or sounds: a row like this either
is there or it is not. Works for the normal 16:9 interface in the default team colours; with colours for colour blindness or
a stretched picture nothing is found, and kills have to be marked by hand."""
import cv2
import numpy as np

from .media import whole

X0, Y0, W, H = 0.72, 0.075, 538, 260                        # the feed as a part of the picture, and its size at 1080p
BAR = 24                                                    # height of the strip from the bottom edge, scaled to the same width
FPS, PITCH = 30, 33                                         # distance of the upper and the lower yellow line of a row


def runs(line):
    """(start, length) of the longest stretch without a gap over 3 pixels."""
    at = np.flatnonzero(line)
    if len(at) < 12:
        return 0, 0
    parts = np.split(at, np.flatnonzero(np.diff(at) > 4) + 1)
    p = max(parts, key=len)
    return int(p[0]), int(p[-1] - p[0] + 1)


def rows(img):
    """Own rows in one picture: [(y, "kill" or "death", small picture of the other player's name)]."""
    b, g, r = (img[..., i].astype(np.int16) for i in range(3))
    yellow = (r > 165) & (g > 165) & (b < 175) & (r - b > 50) & (np.abs(r - g) < 34)
    red, teal = (r > 195) & (g < 125) & (b < 125), (g > 140) & (b > 125) & (r < 130)
    count = yellow.sum(1)
    out, y = [], 0
    lines = np.flatnonzero(count > 40)
    while y < len(lines):
        top = lines[y]
        y += 1
        if out and top - out[-1][0] < 28:
            continue
        for d in (0, 1, -1, 2, -2):
            low = top + PITCH + d
            if low >= H or count[low] <= 40:
                continue
            a, n = runs(yellow[top])
            c, m = runs(yellow[low])
            if min(n, m) < 45 or abs(a - c) > 14 and abs(a + n - c - m) > 14:
                continue
            body = slice(top + 5, low - 4)
            left, right = min(a, c), max(a + n, c + m)
            ends = 0.985 * W
            if right < ends - 60 and red[body, int(ends) - 125:int(ends) - 45].mean() > 0.22 and teal[body, left + 45:right + 60].mean() > 0.08:
                out.append((int(top), "kill", cv2.resize(img[body, int(ends) - 150:int(ends)], (50, 8), interpolation=cv2.INTER_AREA)))
            elif right > ends - 45 and left > 150 and red[body, left - 140:left - 25].mean() > 0.22:
                out.append((int(top), "death", cv2.resize(img[body, left - 150:left], (50, 8), interpolation=cv2.INTER_AREA)))
            break
    return out


def desktop(strip):
    """The Windows taskbar lies over the lower edge of the game: icons on the left, an even bar beside them.
    A taskbar with its icons in the middle looks too much like the game's own interface and is not recognised."""
    x = strip[6:-3].astype(np.float32)
    parts = x[:, :W // 12 * 12].reshape(x.shape[0], 12, -1, 3).std((0, 2)).mean(1)
    return bool(parts[:3].min() > 15 and parts[5:9].max() < 5)


def same(a, b):
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)) > 0.8


def alike(a, b):
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def framed(img, y):
    """Is the yellow frame of a row really a frame? Each line is strongly yellow, or the picture right outside it is not yellow.
    A cream wall behind a teammate's row is weakly yellow everywhere."""
    good = []
    for k, out in ((y, -5), (y + PITCH, 5)):
        def line(q):
            b, g, r = (img[q, :, i].astype(np.int16) for i in range(3))
            return (r > 165) & (g > 165) & (b < 175) & (r - b > 50) & (np.abs(r - g) < 34), r - b
        q = max(range(max(0, k - 2), min(H, k + 3)), key=lambda q: runs(line(q)[0])[1])
        m, deep = line(q)
        a, n = runs(m)
        if n < 45:
            return None
        good.append(np.median(deep[a:a + n]) > 72 or 0 <= q + out < H and line(q + out)[0][a:a + n].mean() < 0.3)
    return all(good)


def teal(part):
    """How much of a piece has the colour of an empty new row."""
    if not part.size:
        return 0.0
    return float((np.abs(part.astype(np.int16) - (170, 182, 92)).max(2) < 34).mean())


def born(past, y, who):
    """How many pictures ago this row came up, or None if nobody saw it come. A new row is a plain teal bar for a moment,
    then the names appear on it. A row that was only hard to read for a while has no such beginning, and is no new kill.
    Rows move up when an older one disappears, so the places below are searched too."""
    for k in range(1, len(past) + 1):
        img = past[-k]
        for d in (0, 39, 40, 78, 79, 117, 118):
            part = img[y + d + 7:y + d + PITCH - 6]
            if y + d + PITCH >= H:
                break
            if teal(part) < 0.8 or part[:, 4:-12].std((0, 1)).max() > 24:      # the last columns may show the wall beside it
                continue
            if min(teal(img[max(0, y + d - 5):max(1, y + d - 2)]), teal(img[y + d + PITCH + 3:y + d + PITCH + 6])) > 0.4:
                continue                                    # no edge above or below: a teal wall, not a bar
            if k <= 12:
                return k - 1                                # it has only just come up, the name is still fading in
            after = [past[-j] for j in range(max(1, k - 8), k)]
            if not after or max(alike(cv2.resize(p[y + d + 5:y + d + PITCH - 4], (50, 8), interpolation=cv2.INTER_AREA), who) for p in after) > 0.6:
                return k - 1
    return None


def analyse(info, hw=False, cancel=None, progress=None):
    """{"kills": [t], "deaths": [t], "blocked": [[a, b]]} in recording time, as first seen in the feed."""
    w, h = info["width"], info["height"]
    if abs(w / h - 16 / 9) > 0.03 or h < 700:
        return {"kills": [], "deaths": [], "blocked": []}
    even = lambda v: int(v) // 2 * 2
    graph = (f"split[a][b];[a]crop={even(w * (1 - X0))}:{even(h * H / 1080)}:{even(w * X0)}:{even(h * Y0)},scale={W}:{H}:flags=bicubic[c];"
             f"[b]crop={w}:{even(h * 0.04)}:0:{h - even(h * 0.04)},scale={W}:{BAR}:flags=area[d];[c][d]vstack")
    known, found, covered, total, past = [], {"kill": [], "death": []}, [], max(1, info["duration"] * FPS), []
    x1 = int(0.985 * W)
    for i, f in enumerate(whole(info, FPS, (W, H + BAR), hw, cancel, graph)):
        t = i / FPS
        for y, kind, who in rows(f[:H]):
            old = next((k for k in known if k["kind"] == kind and t - k["seen"] < 1.0 and same(k["who"], who)), None)
            if old:
                old.update(seen=t, who=who, n=old["n"] + 1, yellow=old["yellow"] + [framed(f, y)])
            else:
                back = born(past, y, who) if kind == "kill" else 0
                first = -1.0 if back is None else t - back / FPS
                known.append({"kind": kind, "who": who, "seen": t, "first": first, "n": 1, "yellow": [framed(f, y)]})
        past.append(f[:H, x1 - 150:x1].copy())
        del past[:-15 * FPS]
        covered.append(desktop(f[H:]))
        if progress and i % 60 == 0:
            progress(min(i / total, 1))
    for k in known:
        if k["n"] >= 12 and k["first"] > 0.15 and (k["kind"] == "death" or np.mean([v for v in k["yellow"] if v is not None] or [0]) > 0.85):              # there for a while, and not already there when the recording began
            if all(abs(k["first"] - x) > (0.12 if k["kind"] == "kill" else 3) for x in found[k["kind"]]):
                found[k["kind"]].append(round(k["first"], 3))
    blocked, a = [], None
    for i, c in enumerate(covered + [False]):
        if c and a is None:
            a = i
        if not c and a is not None:
            if i - a >= 3:
                p, q = max(0, a / FPS - 0.25), i / FPS + 0.35
                if blocked and p - blocked[-1][1] < 0.5:
                    blocked[-1][1] = round(q, 3)
                else:
                    blocked.append([round(p, 3), round(min(q, info["duration"]), 3)])
            a = None
    return {"kills": sorted(found["kill"]), "deaths": sorted(found["death"]), "blocked": blocked}


NAMES = {1: "kill", 2: "double kill", 3: "triple kill", 4: "four kills", 5: "ace"}


def events(kills, onsets):
    """Kill events at the shot that caused them. The row is complete about a tenth of a second after the shot."""
    out = []
    for t in kills:
        near = [(p, s) for p, s in onsets if t - 0.32 <= p <= t - 0.02 and s > 0.3]
        at = max(near, key=lambda x: x[1] - 1.5 * abs(x[0] - (t - 0.1)))[0] if near else max(t - 0.1, 0)
        chain = out[-1]["chain"] + 1 if out and at - out[-1]["t"] < 4.5 else 1
        n = min(chain, 5)
        out.append({"t": float(at), "type": NAMES[n] if "kill" in NAMES[n] else NAMES[n] + " kill", "strength": round(1.0 + 0.05 * n, 2), "conf": 1.0 if near else 0.9, "flick": False,
                    "chain": chain, "visual_lock": True})
    return out
