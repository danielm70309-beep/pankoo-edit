"""Reads the Minecraft hotbar: how many of each item, which slot is held, and the totem in the off hand.
A count that drops is proof that something was thrown, placed or charged, whatever the camera does."""
import cv2
import numpy as np

HOT_W, HOT_H = 640, 96                                      # strip handed over by the scanner
VIEW = (800, 120)                                           # the same strip in 1080p pixels
FONT = {
    0: "01110 10001 10011 10101 11001 10001 01110", 1: "00100 01100 00100 00100 00100 00100 11111",
    2: "01110 10001 00001 00110 01000 10001 11111", 3: "01110 10001 00001 00110 00001 10001 01110",
    4: "00011 00101 01001 10001 11111 00001 00001", 5: "11111 10000 11110 00001 00001 10001 01110",
    6: "00110 01000 10000 11110 10001 10001 01110", 7: "11111 10001 00001 00010 00100 00100 00100",
    8: "01110 10001 10001 01110 10001 10001 01110", 9: "01110 10001 10001 01111 00001 00010 01100"}
GLYPH = np.array([[[c == "1" for c in row] for row in FONT[d].split()] for d in range(10)], np.float32).reshape(10, 35)
GLYPH = GLYPH - GLYPH.mean(1, keepdims=True)
GLYPH /= np.linalg.norm(GLYPH, axis=1, keepdims=True)
K = HOT_W / VIEW[0]


def crop():
    w, h = VIEW
    return f"scale=-2:1080:flags=bicubic,crop={w}:{h}:(iw-{w})/2:ih-{h},scale={HOT_W}:{HOT_H}:flags=area"


def size(strips, height):
    """Pixels per interface pixel. The leftmost heart marks the edge of the hotbar."""
    lefts = []
    for s in strips:
        b, g, r = cv2.split(s)
        red = ((r > 165) & (g < 75) & (b < 75))[:HOT_H * 3 // 4, :HOT_W // 2]
        cols = np.flatnonzero(red.sum(0) >= 2)
        if len(cols) >= 4:
            lefts.append(HOT_W / 2 - cols[0])
    if len(lefts) < 0.15 * len(strips) or len(lefts) < 4:
        return None
    for played in dict.fromkeys((height, 1080, 1440, 2160)):      # a recorder may have made the picture smaller than the game was
        steps = [n * 1080 / played * K for n in range(1, 12)]
        steps = [u for u in steps if 91 * u < HOT_W / 2 and 21 * u < HOT_H]
        votes = [sum(abs(x - 90 * u) < 1.6 * u for x in lefts) for u in steps]
        best = int(np.argmax(votes)) if votes else 0
        if votes and votes[best] >= 0.4 * len(lefts):
            return steps[best]
    u = float(np.median(lefts)) / 90                        # a window of any size: as wide as the hearts say, if numbers can be read then
    if sum(abs(x - 90 * u) < 2 for x in lefts) < 0.6 * len(lefts) or 91 * u >= HOT_W / 2 or 21 * u >= HOT_H:
        return None
    some = strips[::max(1, len(strips) // 10)]
    read = lambda v: float(np.mean([(r.read(s)[1] > 0.72).sum() for s in some])) if (r := place(some, v)) else 0.0
    score, u = max((read(u * k), u * k) for k in (0.99, 1.0, 1.01, 1.02))
    return u if score >= 3 else None


def place(strips, u):
    """A reader for this recording. Some interface mods draw the whole bar a little lower or higher:
    the numbers show by how many interface pixels."""
    best = (0.0, 0)
    whole = (0, 1, -1, -2, -3, -4)
    for down in whole + tuple(a + b for a in whole for b in (0.25, 0.5)):      # between two pixels if the recording was made smaller
        if down not in whole and best[0] >= 3.5:
            break
        r = Reader(u, down)
        got = [r.read(s)[1] for s in strips]
        score = float(np.mean([(x > 0.72).sum() for x in got])) if got else 0.0
        if score > best[0] * 1.15 + 0.3:
            best = (score, down)
    return Reader(u, best[1])


class Reader:
    def __init__(self, u, down=0):
        self.u, self.down = u, down
        x0, y0 = HOT_W / 2 - 91 * u, HOT_H - (22 - down) * u
        self.items = [(x0 + (3 + 20 * k) * u, y0 + 3 * u) for k in range(9)]
        self.off = (x0 - 26 * u, y0 + 3 * u)
        self.maps = [self.grid(x, y, 17) for x, y in self.items + [self.off]]
        self.frame = []
        for k in range(9):                                  # bright outline of the held slot
            x, y = x0 + (20 * k - 1) * u, y0 - u
            pts = [(x + (i + .5) * u, y + .5 * u) for i in range(3, 21)] + [(x + (i + .5) * u, y + 1.5 * u) for i in range(3, 21)]
            self.frame.append(np.array(pts, np.float32))

    def grid(self, x, y, n):
        a = (np.arange(n) + 0.5) * self.u - 0.5
        return (np.float32(np.tile(x + a, (n, 1))), np.float32(np.tile((y + a)[:, None], (1, n))))

    def read(self, strip):
        """counts (0 = no number), confidence, held slot, small icons"""
        soft = cv2.blur(strip, (2, 2)) if self.u > 1.8 else strip
        cells = [cv2.remap(soft, *m, cv2.INTER_LINEAR) for m in self.maps]
        counts, sure = np.zeros(9, int), np.zeros(9)
        for k in range(9):
            white = cells[k].min(2).astype(np.float32)
            got = []
            for x in (11, 5):
                g = white[9:16, x:x + 5].ravel()
                sd = g.std()
                v = GLYPH @ ((g - g.mean()) / (sd * 35 ** 0.5 + 1e-3))
                j = int(v.argmax())
                got.append((j, float(v[j]) if sd > 22 and g.max() > 120 else 0.0))
            (one, a), (ten, b) = got
            if a > 0.72:
                counts[k], sure[k] = one + (10 * ten if b > 0.72 else 0), a
        light = [float(cv2.remap(strip, p[:, 0:1], p[:, 1:2], cv2.INTER_LINEAR).min(2).mean()) for p in self.frame]
        o = np.argsort(light)[::-1]
        held = int(o[0]) if light[o[0]] - light[o[1]] > 14 else -1
        return counts, sure, held, np.stack([c[1:15, 1:15] for c in cells])


def covered(icons, valid):
    """Frames in which an open menu darkens the bar. The game dims everything behind a menu, whatever the menu itself looks
    like, and never dims the bar otherwise. So this holds for every texture pack."""
    b = icons[:, :9].astype(np.float32).mean((2, 3, 4))
    if valid.sum() < 20:
        return np.zeros(len(b), bool)
    usual = np.median(b[valid], 0)
    clear = usual > 12                                      # an empty slot in the dark says nothing
    if clear.sum() < 3:
        return np.zeros(len(b), bool)
    return valid & (np.median(b[:, clear] / usual[clear], 1) < 0.6)


def kind(icon):
    """What sits in a slot, from its colours alone (14x14 picture, number area ignored)."""
    m = np.ones((14, 14), bool)
    m[8:, 4:] = False
    p = icon[m].astype(np.float32)
    p = p[p.max(1) > 24] if (p.max(1) > 24).sum() > 12 else p
    b, g, r = p.mean(0)
    top = p.max(1).mean()
    if top < 85 and r - g > -4 and b >= g:
        return "dark"                                       # obsidian or anchor
    if g > r + 18 and b > r + 14 and top < 175:
        return "pearl"
    if r - g > 22 and b - g > 22:
        return "crystal"
    if r > g > b and top > 95 and r - b > 28:
        return "glowstone" if (r - b) / r < 0.52 else "gold"
    return "other"


def series(x, good):
    """Hold the last trusted value, and only believe a new one that is seen three times in 0.15 s."""
    out, now, new, seen = np.zeros(len(x), int), 0, None, []
    for i, (v, ok) in enumerate(zip(x, good)):
        if ok and v != now:
            seen = [s for s in seen if i - s[0] < 9 and s[1] == v] + [(i, v)]
            if len(seen) >= 3:
                now = v
                out[seen[0][0]:i] = v
                seen = []
        out[i] = now
    return out


def analyse(counts, sure, held, icons, off, dim, fps=60):
    """Item use from the readings. dim: frames with an open menu, where nothing is trusted."""
    n, out = len(counts), []
    ok = ~dim
    pick = np.flatnonzero(ok)
    if len(pick) < 20:
        return out, {}
    look = [np.median(icons[pick[::max(1, len(pick) // 40)], k], 0) for k in range(9)]
    names = [kind(x) for x in look]
    lines = [series(counts[:, k], ok & (sure[:, k] > 0.72)) for k in range(9)]
    drops = []
    for k in range(9):
        d = np.diff(lines[k])
        for i in np.flatnonzero((d < 0) & (d >= -2) & (lines[k][:-1] > 0) & (lines[k][1:] > 0)):
            near = held[max(0, i - 8):i + 9]
            if (near == k).any():                           # only the held item can be used
                drops.append((i + 1, k))
    drops.sort()
    glow = [k for k in range(9) if names[k] == "glowstone"]
    dark = {}
    for i, k in drops:                                      # the dark block that glowstone follows is an anchor
        if names[k] == "dark":
            dark.setdefault(k, [0, 0])
            dark[k][1] += 1
            dark[k][0] += any(j in glow and 0 < a - i < 0.8 * fps for a, j in drops)
    anchors = {k for k, (a, b) in dark.items() if a >= 1 and a >= 0.3 * b}
    names = ["anchor" if k in anchors else "obsidian" if x == "dark" else x for k, x in enumerate(names)]
    for i, k in drops:
        if names[k] in ("pearl", "crystal", "obsidian"):
            out.append((i, names[k]))
    placed = [i for i, k in drops if k in anchors]
    for j, i in enumerate(placed):                          # placed, charged, then touched with something else
        end = placed[j + 1] if j + 1 < len(placed) else n
        charge = [a for a, k in drops if k in glow and -3 <= a - i < 1.5 * fps and a <= end + 3]
        if charge:
            g = charge[-1]
            away = next((a for a in range(g, min(n, g + int(.7 * fps))) if held[a] >= 0 and held[a] not in glow), g + 5)
            out.append((max(i + 1, away - 2), "anchor"))      # checked against footage: gone 2-4 frames before
    # The totem in the off hand: gone means popped, back means retotemed. A menu dims it, so only its pattern counts.
    ic = icons[:, 9].astype(np.float32).reshape(n, -1)
    ic -= ic.mean(1, keepdims=True)
    sd = ic.std(1)
    ref = np.median(ic[pick[::max(1, len(pick) // 60)]], 0)
    if ref.std() > 25:
        like = (ic @ ref) / (np.linalg.norm(ic, axis=1) * np.linalg.norm(ref) + 1e-3)
        there = np.where(like > 0.72, 1, np.where(like < 0.45, 0, -1))
        there[(sd < 4) & dim] = -1
        there[(sd < 4) & ~dim] = 0
        state, start, run = 1, None, 0
        for i in range(n):
            if there[i] == -1 or there[i] == state:
                run = 0
                continue
            run += 1
            if run >= 2:
                state, run = there[i], 0
                if state == 0:
                    start = i - 1
                    out.append((start, "pop"))
                elif start is not None and i - 1 - start < 2 * fps:
                    out.append((i - 1, "retotem", round((i - 1 - start) / fps, 3)))
    out.sort(key=lambda e: e[0])
    return out, dict(enumerate(names))
