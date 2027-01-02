"""Minecraft Crystal PvP detector, tuned on real 1080p120 recordings.

What it reads from the picture:
* a placed end crystal (pink core inside a pale frame) that is there in one frame and
  gone in the next: a detonation, exact to the frame
* who died and when: see fatal.py
* a static desktop or menu without the hotbar: never usable as footage
* the open inventory, and gold hearts appearing on low health: the player's own totem pop"""
import base64

import cv2
import numpy as np

from . import deaths, fatal, hotbar, media, pops
from .media import ahead, whole

FPS, W, H, CHAT = 60, 640, 360, 364
def ringed(bars, x, y, w, h, p):
    """Do light bars lie all around this core? Armour and dropped items have a few on one side at most."""
    cx, cy, r = x + w / 2, y + h / 2, 0.95 * max(w, h) + 4
    x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
    yy, xx = np.nonzero(bars[y0:min(292, int(cy + r)), x0:min(W, int(cx + r))])
    dx, dy = xx + x0 - cx, yy + y0 - cy
    k = np.hypot(dx, dy) < r
    parts = np.bincount(((np.arctan2(dy[k], dx[k]) + np.pi) / (2 * np.pi) * 8).astype(int) % 8, minlength=8) / p
    return (parts > 0.02).sum() >= 6 and parts.sum() >= 0.4


def crystals(f, dim=False):
    """Placed crystals as (pink pixels, x, y, w, h), and the pink mask.
    The core is searched, not the cage: against a bright sky the cage has the sky's colour.
    Held and dropped crystals are purple, flat and small, so they do not count.
    dim: also those in shade or just placed, whose sides are far from bright. They need a cage on all sides."""
    b, g, r = (f[..., i].astype(np.int16) for i in range(3))
    if dim:
        pink = (r > 92) & (b > 104) & (r - g > 33) & (b - g > 42) & (b - r < 38) & (r - b < 60)
        light = (b > 105) & (b - r > 4) & (b - r < 80) & (g - r > 2) & (np.abs(b - g) < 48) & ~pink
    else:
        pink = (r > 115) & (b > 125) & (r - g > 38) & (b - g > 42) & (b - r < 45) & (r - b < 60)
    pink[:12] = pink[292:] = False                          # names of effects, hotbar
    pink[180:, 440:] = False                                # own hands
    pink[160:, :150] = False
    if np.count_nonzero(pink) < 18:
        return [], pink
    # Cage bars cut the core into pieces: join them, but drop single combat particles
    mask = pink.astype(np.uint8)
    solid = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid)
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) < 20 or min(w, h) < 12 or max(w, h) > (4 if y < 16 else 2.6) * min(w, h):
            continue
        p = int((mask[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)).sum())
        if p < 45 or p < 0.25 * w * h:
            continue
        # The cage: light, colourless bars in a ring around the core, broken up by dark or background gaps
        m = max(5, int(0.45 * max(w, h)))
        x0, y0, x1, y1 = max(x - m, 0), max(y - m, 0), min(x + w + m, W), min(y + h + m, H)
        ring = f[y0:y1, x0:x1].astype(np.int16)
        cb, cg, cr = ring[..., 0], ring[..., 1], ring[..., 2]
        bars = (cb > 105) & (cb - cr > 4) & (cb - cr < 80) & (cg - cr > 2) & (np.abs(cb - cg) < 48)
        near = cv2.dilate(mask[y0:y1, x0:x1], np.ones((7, 7), np.uint8)) > 0
        inside = lab[y0:y1, x0:x1] == i
        edges = np.abs(np.diff(gray[y0:y1, x0:x1].astype(np.int16), axis=1)) > 28
        rough = edges[~inside[:, 1:]].mean() if (~inside[:, 1:]).any() else 0
        if (bars & near & ~(mask[y0:y1, x0:x1] > 0)).sum() < (0.08 if dim else 0.16) * p + 6 or rough < 0.06:
            continue                                        # some packs draw a large core in a thin, wide cage
        if dim:
            core = f[y:y + h, x:x + w][pink[y:y + h, x:x + w]]
            if np.median(core[:, 1]) < 0.43 * np.median(core[:, 2]) or not ringed(light, x, y, w, h, p):
                continue                                    # glaring pink is a player's skin, even behind the bars of a crystal
        if x > 390 and y + h > 160 and p < 150:             # the player's own crystal, swinging
            continue
        out.append((p, x, y, w, h))
    return out, pink


def vanished(before, old_pink, now, pink, dx, dy):
    """Crystals of the last frame that are really gone. dx, dy: camera movement in pixels."""
    gone, free = [], list(now)
    for c in sorted(before, reverse=True):
        _, x, y, w, h = c
        cx, cy = x + w / 2 + dx, y + h / 2 + dy
        near = [q for q in free if np.hypot(q[1] + q[3] / 2 - cx, q[2] + q[4] / 2 - cy) < 22 + 0.9 * max(w, h)]
        if near:
            free.remove(max(near))
            continue
        seen = max(0, min(x + w + dx, W) - max(x + dx, 0)) * max(0, min(y + h + dy, 292) - max(y + dy, 12))
        if seen < 0.45 * w * h:
            continue                                        # the camera left it behind
        x0, y0 = int(np.clip(x + dx - 8, 0, W - 1)), int(np.clip(y + dy - 8, 0, H - 1))
        if pink[y0:y0 + h + 16, x0:x0 + w + 16].sum() < 0.35 * old_pink[y:y + h, x:x + w].sum():
            gone.append(c)                                  # otherwise only its outline broke up
    return gone


def crystals_cage(f):
    """Placed crystals as (pink pixels, x, y, w, h), and the cage mask.
    Best against dark skies; in bright scenes the sky itself looks like cage.
    Held and dropped ones are purple with a white edge, flat and small, so they do not count."""
    b, g, r = (f[..., i].astype(np.int16) for i in range(3))
    pink = (r > 115) & (b > 125) & (r - g > 38) & (b - g > 42) & (b - r < 45)
    pale = (r > 95) & (g > 120) & (b > 130) & (b - r > 6) & (b - r < 75) & (np.abs(b - g) < 45) & (g - r > 4)
    for m in (pink, pale):
        m[:12] = m[292:] = False                            # names of effects, hotbar
        m[180:, 440:] = False                               # own hands
        m[160:, :150] = False
    if np.count_nonzero(pink) < 6 or np.count_nonzero(pale) < 14 or np.count_nonzero(pale[12:180]) > 0.15 * 168 * W:
        return [], pale
    # Combat particles are pink too, but have no cage around them
    pink &= cv2.boxFilter(pale.astype(np.float32), -1, (31, 31), normalize=False) > 25
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((pink | pale).astype(np.uint8), np.ones((3, 3), np.uint8)))
    out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        px, py, pw, ph = cv2.boundingRect((pink[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)).astype(np.uint8))
        most = max(pw, ph)
        if most >= 12 and max(w, h) > 3.2 * most:           # grown together with a name or the horizon behind it: only what surrounds the core
            r = int(0.8 * most) + 6
            x0, y0, x1, y1 = max(x + px - r, x), max(y + py - r, y), min(x + px + pw + r, x + w), min(y + py + ph + r, y + h)
            tx, ty, tw, th = cv2.boundingRect((lab[y0:y1, x0:x1] == i).astype(np.uint8))
            tx, ty = x0 + tx, y0 + ty
            bars = (pale[ty:ty + th, tx:tx + tw] & (lab[ty:ty + th, tx:tx + tw] == i)).astype(np.float32)
            if min(tw, th) >= 50 and max(tw, th) <= 1.6 * min(tw, th) and cv2.resize(bars, (2, 2), interpolation=cv2.INTER_AREA).min() >= 0.06:
                x, y, w, h = tx, ty, tw, th                 # a cage has bars on all sides
        if w < 26 or h < 26 or max(w, h) < 40 or max(w, h) > (4 if y < 16 else 2.8) * min(w, h):
            continue
        k = lab[y:y + h, x:x + w] == i
        p, q = int((pink[y:y + h, x:x + w] & k).sum()), int((pale[y:y + h, x:x + w] & k).sum())
        if x > 390 and y + h > 160 and p < 150:             # the player's own crystal, swinging
            continue
        if p >= 18 and q >= 24 and p + q > 0.12 * w * h:
            out.append((p, x, y, w, h))
    return out, pale


def vanished_cage(before, old_cage, now, cage, dx, dy, cores=None):
    """Crystals of the last frame that are really gone. dx, dy: camera movement in pixels.
    cores: the pink pixels of the last and of this frame. A name behind the crystal stays, its core does not."""
    gone, free = [], list(now)
    if cores and np.count_nonzero(cores[0]) > 0.02 * W * H:
        cores = None                                        # a pink floor or a pink skin up close: pink proves nothing
    for c in sorted(before, reverse=True):
        _, x, y, w, h = c
        cx, cy = x + w / 2 + dx, y + h / 2 + dy
        near = [q for q in free if np.hypot(q[1] + q[3] / 2 - cx, q[2] + q[4] / 2 - cy) < 30 + 0.8 * max(w, h)]
        if near:
            free.remove(max(near))
            continue
        seen = max(0, min(x + w + dx, W) - max(x + dx, 0)) * max(0, min(y + h + dy, 292) - max(y + dy, 12))
        if seen < 0.45 * w * h:
            continue                                        # the camera left it behind
        x0, y0 = int(np.clip(x + dx - 12, 0, W - 1)), int(np.clip(y + dy - 12, 0, H - 1))
        left = cage[y0:y0 + h + 24, x0:x0 + w + 24].sum()
        share = left / max(old_cage[y:y + h, x:x + w].sum(), 1)
        core = cores and cores[0][y:y + h, x:x + w].sum()
        if share < 0.35 or share < 0.55 and abs(dx) + abs(dy) < 8 and core and core >= 60 and cores[1][y0:y0 + h + 24, x0:x0 + w + 24].sum() < 0.1 * core:
            gone.append(c)                                  # otherwise only its outline broke up
    return gone


class Watcher:
    """Runs both crystal finders and reports each disappearance once."""

    def __init__(self):
        self.old, self.moving, self.last = None, (0.0, 0.0), -9
        self.shade, self.wait, self.level = None, None, 0.0 # the same for crystals in shade, and one that seems gone

    def step(self, i, f, dx, dy, sure):
        if not sure > 0.12 or abs(dx) + abs(dy) > 45:       # a big blast can fool the motion estimate
            dx, dy = self.moving
        self.moving = (dx, dy)
        new, hit = (crystals(f), crystals_cage(f)), None
        shade, level = crystals(f, True), float(f[12:292:4, ::4].mean())
        if self.old:
            for find, a, b in zip((vanished, vanished_cage), self.old, new):
                for c in find(*a, *b, dx * 4, dy * 4, *([(self.old[0][1], new[0][1])] if find is vanished_cage else [])):
                    if not hit or c[0] > hit[1]:
                        hit = (i, c[0], c[1] + c[3] / 2, c[2] + c[4] / 2, max(c[3], c[4]))
            seen = [c for c in new[0][0] + new[1][0] + shade[0]]
            if self.wait:                                   # in shade a crystal can drop out of sight for a picture: is it really gone?
                k, p, x, y, d, lit = self.wait
                x, y = x + dx * 4, y + dy * 4
                back = any(np.hypot(c[1] + c[3] / 2 - x, c[2] + c[4] / 2 - y) < 22 + 0.9 * d for c in seen)
                self.wait = None if back or hit or level < 0.7 * lit else (k, p, x, y, d, lit)     # darker: a menu opened in front of it
                if self.wait and i - k >= 2:
                    self.wait = None
                    if k - self.last >= 3:
                        self.last = k
                        self.old, self.shade, self.level = new, shade, level
                        return k, p, x, y, d
            elif not hit:
                for c in vanished(*self.shade, seen, shade[1], dx * 4, dy * 4):
                    self.wait = (i, c[0], c[1] + c[3] / 2, c[2] + c[4] / 2, max(c[3], c[4]), self.level)
                    break
        self.old, self.shade, self.level = new, shade, level
        if hit and i - self.last >= 3:
            self.last = i
            return hit
        return None


def scan(info, cancel=None, progress=None, hw=False, note=None):
    """One decode pass: small picture on top, the chat corner at readable size below."""
    vf = (f"split=3[a][b][c];[a]scale={W}:{H}:flags=area[s];[b]scale=-2:1080:flags=bicubic,"
          f"crop={W}:{CHAT}:0:ih-424[t];[c]{hotbar.crop()}[u];[s][t][u]vstack=inputs=3")
    chat, rows, prev, hits, huds, signs = deaths.Chat(), [], None, [], [], []
    sig = []
    bar, wait, seen = None, [], []                          # hotbar reader, strips waiting for it, readings
    hann = cv2.createHanningWindow((160, 90), cv2.CV_32F)
    total, watch = max(1, info["duration"] * FPS), Watcher()
    for i, both in enumerate(ahead(whole(info, FPS, (W, H + CHAT + hotbar.HOT_H), hw, cancel, vf, note), 12)):
        f, corner, strip = both[:H], both[H:H + CHAT], both[H + CHAT:]
        if bar:
            seen.append(bar.read(strip))
        else:
            wait.append(strip.copy())
            if len(wait) >= 240:
                u = hotbar.size(wait[::6], info["height"])
                bar = hotbar.place(wait[::24], u) if u else None
                seen += [bar.read(s) if bar else None for s in wait]
                wait = []
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        dx = dy = 0.0
        coarse = gray[::4, ::4].astype(np.int16)            # a copy of its own: phaseCorrelate writes into its pictures
        change = float(np.abs(coarse - before).mean()) if i else 0.0
        before = coarse
        if prev is not None:
            (dx, dy), sure = cv2.phaseCorrelate(prev, small, hann)
            hit = watch.step(i, f, dx, dy, sure)
            dx, dy = watch.moving
            if hit:
                hits.append(hit)
        else:
            watch.step(i, f, 0, 0, 1)
        hearts = f[295:326, 225:415]
        gold = cv2.countNonZero(cv2.inRange(hearts, (0, 121, 171), (69, 255, 255)))
        red = cv2.countNonZero(cv2.inRange(hearts, (0, 0, 171), (69, 69, 255)))
        flat = cv2.inRange(f[110:285, 225:410], (186, 186, 186), (211, 211, 211))      # inventory window: large light grey
        inv = 0.0
        if cv2.countNonZero(flat) > 0.12 * flat.size:
            lo, hi = f[110:285, 225:410].min(2), f[110:285, 225:410].max(2)
            inv = float(((flat > 0) & (hi - lo < 8)).mean())
        if i % 6 == 0:
            slow = (float(np.percentile(small, 1)), float(np.percentile(small, 99)),
                    float(np.ptp(f[::6, ::6].astype(np.int16), axis=2).mean()))
        middle = small[12:66, 30:130]
        detail = float((cv2.absdiff(middle[:, 1:], middle[:, :-1]) > 6).mean())
        rows.append((dx * 4 / W, dy * 4 / H, change, gold, red, inv, cv2.mean(gray)[0], *slow, detail))
        if i % 6 == 0:
            sig.append(fingerprint(gray))
            huds.append(cv2.resize(gray[336:357, 215:425], (105, 10), interpolation=cv2.INTER_AREA).astype(np.float32))
            chat.add(i / FPS, cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY))
        q = fatal.measure(f); signs.append((*q[:4], 1.0 if prev is None else fatal.same_view(prev, small), q[4]))
        prev = small
        if progress and i % 60 == 0:
            progress(min(1, i / total))
    if wait:
        u = hotbar.size(wait[::6], info["height"]) if not bar else None
        bar = bar or (hotbar.place(wait[::max(1, len(wait) // 10)], u) if u else None)
        seen += [bar.read(s) if bar else None for s in wait]
    chat.work()
    return np.array(rows, float), hits, chat, np.array(signs), np.array(huds), np.array(sig), seen if bar else None


def fingerprint(gray):
    """A tiny picture of the world without HUD and hands, to recognise the same moment again."""
    e = cv2.resize(gray[24:236, 160:600], (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    e = (e - e.mean()) / (e.std() + 4)
    return np.clip(e * 40, -127, 127).astype(np.int8).ravel()


def spans(flag, pad=0.0, shortest=0.0):
    """Runs of True as [start, end] seconds."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], flag.astype(int), [0]])))
    return [[max(0, a / FPS - pad), b / FPS + pad] for a, b in zip(edge[::2], edge[1::2]) if (b - a) / FPS >= shortest]


def sounds(info, mine):
    """Totem pops of other players: [(second, likeness)]. mine: the player's own pops, which sound the same."""
    if not info.get("audio_tracks", 1):
        return []
    try:
        sound = media.load_audio(info["path"], sr=pops.SR).mean(1)
    except media.MediaError:
        return []                                           # no sound in the recording
    return pops.heard(sound, [e["t"] for e in mine])


def listen(events, found):
    """Mark the hits that popped another player's totem. Only a hit just before the sound counts."""
    out = []
    for t, like in found:
        hit = [e for e in events if e["type"] not in ("own totem pop", "player death") and "kill" not in e["type"] and -0.15 <= t - e["t"] <= 0.35]
        if hit:
            e = min(hit, key=lambda e: abs(t - 0.05 - e["t"]))
            e["pop"] = round(like, 2)
            out.append({"t": round(t, 3), "type": "enemy pop"})
    return out


def standstill(change, least=0.5):
    """Second from which a recording only repeats its last picture, or None. Some recorders fill the end like that."""
    moving = np.flatnonzero(np.asarray(change) > 0.05)
    last = (int(moving[-1]) + 1 if len(moving) else 0) / FPS
    return last if len(change) / FPS - last >= least else None


def analyse(info, cancel=None, progress=None, hw=False):
    note = {}
    rows, hits, chat, m, huds, sig, bar = scan(info, cancel, progress, hw, note)
    n = len(rows)
    if n < 10:
        return None
    dx, dy, change, gold, red, inv = rows[:, :6].T.copy()
    # The hotbar looks the same all through a recording. Where it is missing this is not gameplay.
    norm = lambda x: (x - x.mean((1, 2), keepdims=True)) / (x.std((1, 2), keepdims=True) + 3)
    z = norm(huds)
    pairs = (z.reshape(len(z), -1) @ z.reshape(len(z), -1).T) / z[0].size
    ref = z[int((pairs > 0.6).sum(0).argmax())]
    match = np.array([(a * ref).mean() for a in z])
    away = np.repeat(match < 0.45, 6)[:n]
    away = np.concatenate([away, np.full(n - len(away), away[-1])])
    open_inv = inv > 0.14
    if bar:
        blank = (np.zeros(9, int), np.zeros(9), -1, np.zeros((10, 14, 14, 3), np.uint8))
        c, sure, held, icons = (np.array(x) for x in zip(*[r or blank for r in bar]))
        open_inv |= hotbar.covered(icons, np.array([r is not None for r in bar]))      # any menu, in any texture pack
        some = np.convolve((sure > 0.72).sum(1) >= 2, np.ones(13))      # with a short gap between two readings, but not beyond the last one
        read = ((some[:len(sure)] > 0) & (some[12:] > 0))[:n]
        away[:len(read)] &= ~read                           # numbers can be read in the slots: it is there, however little of it the small picture shows
    for a, b in zip(*(np.flatnonzero(np.diff(np.concatenate([[0], (inv > 0.07).astype(int), [0]])) == s) for s in (1, -1))):
        open_inv[a:b] |= open_inv[a:b].any()                # filled slots make it less grey: it is open from the first to the last frame

    none = np.repeat(np.array([h.std() for h in huds]) < 3, 6)[:n]      # not a trace of a hotbar: black, or a logo of the recorder
    open_inv &= ~np.concatenate([none, np.full(n - len(none), none[-1])])
    away &= ~open_inv                                       # behind a menu the HUD is dark, not gone
    closed = [[float(a), float(b)] for a, b in spans(away, 0.15, 0.4)]

    def bad(t):
        i = min(int(t * FPS), n - 1)
        return any(a <= t <= b for a, b in closed) or open_inv[max(0, i - 2):i + 1].any()

    events = []
    for i, size, x, y, d in hits:
        t = i / FPS
        if bad(t) or (events and t - events[-1]["t"] < 0.05):
            continue
        events.append({"t": t, "type": "crystal", "strength": 0.55 + min(0.1, d / 1500), "conf": 0.9, "flick": False,
                       "chain": 1, "x": round(float(x) / W, 3), "y": round(float(y) / H, 3), "box": (float(x), float(y), float(d))})
    uses, slots = [], {}
    if bar:
        dim = away[:len(c)] | open_inv[:len(c)] | np.array([r is None for r in bar])
        found, slots = hotbar.analyse(c, sure, held, icons, None, dim)
        uses = [{"t": round(i / FPS, 3), "type": k, **({"took": x[0]} if x else {})} for i, k, *x in found
                if not (away[min(i, n - 1)] and k != "retotem")]
    events += [{"t": u["t"], "type": "anchor", "strength": 0.66, "conf": 0.85, "flick": False, "chain": 1} for u in uses
               if u["type"] == "anchor" and not any(abs(u["t"] - e["t"]) < 0.05 for e in events)]
    events.sort(key=lambda e: e["t"])
    for e in events:
        e["anchor"] = e["type"] == "anchor"
    for a, b in zip(events, events[1:]):
        gap = 0.6 if a["anchor"] or b["anchor"] else 0.45   # an anchor has to be charged first
        if b["t"] - a["t"] <= gap:
            b["chain"] = a["chain"] + 1
    names = {2: "double tap", 3: "triple tap"}
    for k, e in enumerate(events):
        if e["chain"] > 1:
            mixed = any(x["anchor"] for x in events[k - e["chain"] + 1:k + 1])
            e["type"] = f"{e['chain']} hit anchor chain" if mixed else names.get(e["chain"], f"{e['chain']} crystal chain")
            e["strength"] = min(0.95, 0.70 + 0.08 * (e["chain"] - 1))

    mine = []
    if bar:
        mine += [{"t": u["t"], "type": "own totem pop", "strength": 0.6, "conf": 0.9, "flick": False, "chain": 1}
                   for u in uses if u["type"] == "pop"]
    else:
        for k in np.flatnonzero(open_inv):                  # the open inventory dims the hearts: keep the last real value
            gold[k], red[k] = gold[max(k - 1, 0)], red[max(k - 1, 0)]
        calm = lambda x: np.median(x) if len(x) else 0
        i = 12
        while i < n - 8:                                    # own totem pop: gold hearts arrive on low health
            if calm(gold[i - 10:i - 3]) < 6 and calm(gold[i:i + 6]) > 25 and calm(red[i:i + 6]) < 60 and not away[i]:
                mine.append({"t": i / FPS, "type": "own totem pop", "strength": 0.6, "conf": 0.7, "flick": False, "chain": 1})
                i += 40
            i += 1

    # Deaths: several signs have to agree, see fatal.py. Explosions, damage and totem pops never make a kill.
    heard = sounds(info, mine)
    lines = chat.deaths()
    for l in lines:
        l.at = fatal.appears(info, chat, l, hw, cancel)
    menu = np.convolve(open_inv, np.ones(5), "same") > 0    # opening and closing takes a frame or two
    filled = (icons[:, :9].astype(np.float32).std((2, 3)).mean(2) > 9).sum(1) if bar else np.zeros(n, int)
    own, maybe = fatal.own_deaths(m, menu, away, filled, lines, events)
    busy = lambda t: any(-0.1 <= t - u["t"] <= 1.2 for u in uses if u["type"] in ("crystal", "obsidian", "anchor")) or any(-0.1 <= t - e["t"] <= 1.2 for e in events)
    kills, check = fatal.judge(m, menu, events, lines, own, [t for t, _ in heard], busy, [t for t, _ in maybe])

    def hit(t):                                             # the blast itself was not visible
        e = {"t": t, "type": "hit", "strength": 0.7, "conf": 0.8, "flick": False, "chain": 1, "anchor": False}
        last = [x for x in events if 0 < t - x["t"] <= 0.45]
        e["chain"] = last[-1]["chain"] + 1 if last else 1
        events.append(e)
        return e
    for e, t, sure, why in kills:
        e = e or hit(t)
        e["type"] = "kill" if e["chain"] == 1 else (names.get(e["chain"], f"{e['chain']} crystal chain") if e["type"] == "hit" else e["type"]) + " kill"
        e["strength"], e["conf"], e["signs"] = 1.2, sure, why
        e["t"] = fatal.exact(info, e["t"], e.get("box"), hw, cancel)
    dead = []
    for d in own:
        e = d["event"] or hit(d["t"])
        e.update(type="player death", strength=1.2, conf=d["conf"], signs=d["signs"], t=fatal.exact(info, e["t"], e.get("box"), hw, cancel))
        dead.append(round(float(e["t"]), 3))
    events = [e for e in events if e["type"] == "player death" or not any(0 < e["t"] - t < 3 for t in dead)]
    for s in closed:                                        # the moment of your death stays usable, the respawn screen does not
        for t in dead:
            if s[0] < t + fatal.SHOWN and s[1] > t:
                s[0] = t + fatal.SHOWN
    closed = [s for s in closed if s[1] > s[0]]
    if note.get("missing"):
        closed.append(list(note["missing"]))
    still = standstill(change)
    if still is not None:                                   # nothing moves any more: an edit must not end on that
        a = max([still + 0.1] + [e["t"] + fatal.SHOWN for e in events if e["type"] == "player death" or "kill" in e["type"]])
        if a < n / FPS:
            closed.append([a, n / FPS])
    checks = sorted(({"t": round(float(t), 3), "why": w} for t, w in check + maybe if all(abs(t - x) > 1.2 for x in dead + [k[1] for k in kills])), key=lambda x: x["t"])
    checks = [c for k, c in enumerate(checks) if not k or c["t"] - checks[k - 1]["t"] > 1.2]

    events += mine
    events.sort(key=lambda e: e["t"])
    uses += listen(events, heard)
    for k, e in enumerate(events):
        e.pop("box", None)
        e.update(t=round(float(e["t"]), 4), strength=round(float(e["strength"]), 3), id=k, on=e["type"] != "own totem pop",
                 visual_lock=True)
    good = ~away
    return {"events": events, "motion_dt": 1 / FPS, "blocked": [[round(a, 3), round(b, 3)] for a, b in closed],
            "inventory": [[round(a, 3), round(b, 3)] for a, b in spans(open_inv, 0, 0.05)],
            "lum": np.where(away | open_inv, -1, np.round(rows[:, 6])).astype(int).tolist(),      # brightness of every picture, -1 where no game is seen
            "dx": np.round(dx * FPS, 2).tolist(), "dy": np.round(dy * FPS, 2).tolist(),
            "levels": [float(np.median(rows[good, 7])), float(np.median(rows[good, 8])), float(np.median(rows[good, 6])),
                       float(np.median(rows[good, 9]))] if good.any() else [0, 255, 110, 80],
            "hidden": [[round(a, 3), round(b, 3)] for a, b in spans((rows[:, 10] < 0.03) & ~open_inv & ~away, 0, 0.12)],
            "sig": base64.b64encode(sig.tobytes()).decode(), "sig_dt": 6 / FPS,
            "crystals": len(hits), "kills": sum("kill" in e["type"] for e in events), "uses": uses, "slots": slots, "deaths": dead,
            "checks": checks, "unread": note.get("missing"), "unread_why": note.get("why", "")}
