"""The outline of the enemy in one still picture of a recording, for the jump into the player.

No model and no texture pack is known here: what moves against the blocks is found with the camera movement taken out,
GrabCut makes the outline exact, and only a shape that stands like a player counts. Not sure means None."""
import hashlib
import math
import json
import os
import tempfile
from pathlib import Path
import cv2
import numpy as np

SURE, W, H, RATE = 0.93, 480, 270, 60

def still(a, b, m):
    p = cv2.goodFeaturesToTrack(a, 400, .004, 7, mask=m)
    if p is None or len(p) < 16: return None
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=4); ok = ok[:, 0] == 1
    if ok.sum() < 12: return None
    H, inl = cv2.findHomography(p[ok], q[ok], cv2.RANSAC, 3)
    return None if H is None or inl.mean() < .3 else H
def moving(fr, k):
    f = fr[k]; h, w = f.shape[:2]; g = [cv2.cvtColor(x, 6) for x in fr]; m = np.zeros((h, w), np.uint8); m[int(.05*h):int(.72*h), int(.25*w):int(.8*w)] = 255; m[:int(.45*h), :int(.25*w)] = 255
    L = []
    for j in (k - 4, k - 2, k + 2, k + 4):
        if 0 <= j < len(fr) and (H := still(g[j], g[k], m)) is not None:
            a = cv2.warpPerspective(fr[j], H, (w, h), borderMode=cv2.BORDER_TRANSPARENT, dst=f.copy())
            L.append(cv2.absdiff(cv2.GaussianBlur(a, (0, 0), 1.3), cv2.GaussianBlur(f, (0, 0), 1.3)).max(2).astype(np.float32))
    return np.median(np.minimum(L, 70), 0) if len(L) > 1 else None
def cut(f, seed, strong=None):
    h, w = f.shape[:2]; x, y, bw, bh = cv2.boundingRect(seed); gm = np.zeros((h, w), np.uint8); px, py = int(.3*bw)+5, int(.15*bh)+5
    gm[max(0, y-py):y+bh+py, max(0, x-px):x+bw+px] = 2; gm[seed > 0] = 3; gm[cv2.erode(seed, np.ones((7, 5))) > 0] = 1
    x0, x1, y0, y1 = max(0, x-3*px), min(w, x+bw+3*px), max(0, y-3*py), min(h, y+bh+3*py); c, s = f[y0:y1, x0:x1], gm[y0:y1, x0:x1].copy()
    if not (s == 1).any() or not (s == 0).any(): return None
    full = s.shape[::-1]; half = (max(full[0] // 2, 2), max(full[1] // 2, 2))      # the rough search; `sharp` works out the edge
    c, s = cv2.resize(c, half, interpolation=cv2.INTER_AREA), cv2.resize(s, half, interpolation=cv2.INTER_NEAREST)
    if not (s == 1).any() or not (s == 0).any(): return None
    try: cv2.grabCut(c, s, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error: return None
    s = cv2.resize(s, full, interpolation=cv2.INTER_NEAREST)
    m = np.zeros((h, w), np.uint8); m[y0:y1, x0:x1] = (s & 1); m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((7, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return None if n < 2 else (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
def like(m):
    """0 to 1: how much the shape looks like a standing player"""
    h, w = m.shape; x, y, bw, bh = cv2.boundingRect(m); a = m.sum()
    if bh < .17*h or bh > .85*h or bw < 8 or y > .48*h or y + bh > .88*h or x < .17*w or x + bw > .82*w: return 0.
    asp, fill = bh / bw, a / (bw * bh); c = max(cv2.findContours(m, 0, 2)[0], key=cv2.contourArea); sol = a / max(cv2.contourArea(cv2.convexHull(c)), 1)
    return float(np.clip((asp - 1.15) / .5, 0, 1) * np.clip((3.9 - asp) / .7, 0, 1) * np.clip((fill - .38) / .2, 0, 1) * np.clip((sol - .55) / .2, 0, 1))
def find(fr, k):
    d = moving(fr, k)
    if d is None: return None, 0., "no camera"
    h, w = d.shape; best = (None, 0., "nothing")
    for th in (12, 20, 30):
        b = (d > th).astype(np.uint8); b[:, :int(.15*w)] = 0; b[int(.45*h):, :int(.25*w)] = 0; b[:, int(.82*w):] = 0; b[int(.8*h):] = 0
        b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((h // 22, h // 36)))
        n, lab, st, ce = cv2.connectedComponentsWithStats(b)
        for i in np.argsort(-st[1:, 4])[:4] + 1 if n > 1 else []:
            if st[i][4] < .002*h*w or st[i][3] < .08*h or st[i][2] > 2*st[i][3]: continue
            m = cut(fr[k], (lab == i).astype(np.uint8))
            if m is None or not m.any(): continue
            q = like(m) * (.6 + .4 * float(d[m > 0].mean() > 12)) * np.exp(-((ce[i][0] / w - .5) / .35) ** 2)
            if q > best[1]: best = (m, q, "ok")
        if best[1] > SURE: break
    return best
def follow(f0, m, f1):
    fl = cv2.calcOpticalFlowFarneback(cv2.cvtColor(f1, 6), cv2.cvtColor(f0, 6), None, .5, 4, 21, 3, 5, 1.1, 0); h, w = m.shape; y, x = np.mgrid[:h, :w].astype(np.float32)
    return cv2.remap(m, x + fl[..., 0], y + fl[..., 1], cv2.INTER_NEAREST)


def read(path, t, n, size=(W, H)):
    v = cv2.VideoCapture(str(path))
    try:
        fps = v.get(cv2.CAP_PROP_FPS) or 60
        v.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t * fps))))
        out, at, step = [], 0.0, max(1.0, fps / RATE)
        i = 0
        while len(out) < n:
            if i < int(at):
                if not v.grab():
                    break
                i += 1
                continue
            ok, f = v.read()
            if not ok:
                break
            i += 1
            at += step
            out.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
        return out
    finally:
        v.release()


def biggest(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return (lab == 1 + st[1:, 4].argmax()).astype(np.uint8) if n > 1 else m


def refine(f, m, seed, rounds):
    """GrabCut around the outline m. seed: 0 background, 1 player, 2 and 3 undecided."""
    h, w = m.shape
    x, y, bw, bh = cv2.boundingRect(m)
    box = np.s_[max(y - bh // 2, 0):y + bh + bh // 2, max(x - bw, 0):x + 2 * bw]
    s, out = seed[box].copy(), np.zeros((h, w), np.uint8)
    if not (s == 1).any() or not (s == 0).any():
        return m
    flat = cv2.cvtColor(cv2.bilateralFilter(f[box], 7, 30, 5), cv2.COLOR_BGR2LAB)      # the pixels of a texture count less than its colour
    try:
        cv2.grabCut(flat, s, None, np.zeros((1, 65)), np.zeros((1, 65)), rounds, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m
    out[box] = s & 1
    return out


def trim(f, m):
    """`body`, but only if what it takes off looks like the wall and not like the head."""
    c = body(m)
    off = (m > 0) & (c == 0)
    if not off.any():
        return m
    x, y, w, h = cv2.boundingRect(m)
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
    near = np.zeros(m.shape, bool)
    near[max(y - h // 8, 0):y + h // 3, max(x - w // 2, 0):x + w + w // 2] = True
    wall, rest = lab[near & (cv2.dilate(m, np.ones((7, 7), np.uint8)) == 0)], lab[near & (c > 0)]
    if not len(wall) or not len(rest):
        return c
    part = np.median(lab[off], 0)
    return c if np.linalg.norm(part - np.median(wall, 0)) < np.linalg.norm(part - np.median(rest, 0)) else m


def sharp(f, m):
    """The outline fitted to a larger picture: to the edge of the player, without the shadow below and the wall beside them."""
    h, w = f.shape[:2]
    size = lambda k: np.ones((int(k) | 1,) * 2, np.uint8)
    big = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    bw = cv2.boundingRect(big)[2]
    g = np.where(big > 0, 3, np.where(cv2.dilate(big, size(0.35 * bw)) > 0, 2, 0)).astype(np.uint8)
    g[cv2.erode(big, size(0.34 * bw)) > 0] = 1
    a = refine(f, big, g, 5)
    a = trim(f, biggest(cv2.morphologyEx(cv2.morphologyEx(a, cv2.MORPH_OPEN, size(5)), cv2.MORPH_CLOSE, size(9))))
    if not 0.4 < a.sum() / max(big.sum(), 1) < 1.5:
        a = big
    # what has the colour of the surroundings, only darker, is a shadow or a strip of wall
    bw = cv2.boundingRect(a)[2]
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 2.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    wide, r = cv2.dilate(a, size(9)), int(0.9 * bw) | 1
    out = (wide == 0).astype(np.float32)
    mean = cv2.blur(lab * out[..., None], (r, r)) / np.maximum(cv2.blur(out, (r, r)), 0.02)[..., None]
    k = lab[..., 0] / np.maximum(mean[..., 0], 1)
    bad = (np.hypot(lab[..., 1] - mean[..., 1], lab[..., 2] - mean[..., 2]) < 3.5) & (k > 0.5) & (k < 1.35) & (a > 0)
    bad = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, size(5))
    got = a
    if 0 < bad.sum() < 0.45 * a.sum():
        g = np.where(a > 0, 3, np.where(wide > 0, 2, 0)).astype(np.uint8)
        g[bad > 0] = 0
        g[cv2.erode(a * (1 - bad), size(0.2 * bw)) > 0] = 1
        got = refine(f, a, g, 4)
        got = biggest(cv2.morphologyEx(cv2.morphologyEx(got, cv2.MORPH_OPEN, size(7)), cv2.MORPH_CLOSE, size(0.16 * bw)))
        if got.sum() < 0.45 * a.sum():
            got = a
    got = (cv2.GaussianBlur(trim(f, got).astype(np.float32), (0, 0), h / 400) > 0.5).astype(np.uint8)
    full = np.zeros((h, w), np.uint8)                       # without holes
    cv2.drawContours(full, cv2.findContours(biggest(got), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    return full


def body(m):
    """The outline without the name above the head."""
    rows = m.sum(1).astype(int)
    y = np.flatnonzero(rows)
    if len(y) < 20:
        return m
    top, n = y[0], len(y)
    part = rows[top:top + int(0.3 * n)]
    wide = int(part[:max(int(0.14 * n), 3)].max())
    neck = int(np.argmin(part[int(0.05 * n):])) + int(0.05 * n)
    if part[neck] < 0.85 * wide and neck < 0.24 * n and rows[top + neck:top + int(0.45 * n)].max() > 1.1 * part[neck]:        # a wide bar, then narrower: text, not a head
        m = m.copy()
        m[:top + neck] = 0
        return m
    for y in range(top + 4, top + int(0.25 * n)):           # a stub of wall between the name and the head: suddenly much wider
        if rows[y + max(n // 40, 3)] > 1.35 * rows[y - 1] and rows[top + 1:y].min() > 0.6 * rows[top + 1:y].max():
            m = m.copy()
            m[:y + 1] = 0
            return m
    return m


def solid(m):
    """0 to 1: no thin place in the middle, which would be two things grown together."""
    rows = m.sum(1).astype(float)
    y = np.flatnonzero(rows)
    if len(y) < 20:
        return 0.0
    r = np.convolve(rows[y[0]:y[-1] + 1], np.ones(3) / 3, "same")
    n = len(r)
    thin = r[int(0.25 * n):int(0.75 * n)].min() / max(np.median(r), 1)
    return float(np.clip((thin - 0.3) / 0.25, 0, 1))


def pose(m):
    """0 to 1: big enough, with a head on shoulders, stands upright in the middle of the picture, as wide as somebody seen from the front, left like right.
    An outline cannot tell the face from the back of the head."""
    h, w = m.shape
    x, y, bw, bh = cv2.boundingRect(m)
    q = cv2.moments(m, True)
    if not q["m00"]:
        return 0.0
    cx = q["m10"] / q["m00"]
    lean = abs(np.degrees(0.5 * np.arctan2(2 * q["mu11"], q["mu02"] - q["mu20"])))
    c = int(round(cx - x))
    r = min(c, bw - c)
    if r < 4:
        return 0.0
    part = m[y:y + bh, x:x + bw] > 0
    left, right = part[:, c - r:c], part[:, c:c + r][:, ::-1]
    alike = (left & right).sum() / max((left | right).sum(), 1)
    ramp = lambda v, a, b: float(np.clip((v - a) / (b - a), 0, 1))
    rows = part.sum(1).astype(float)
    head = np.median(rows[int(0.03 * bh):int(0.14 * bh) + 1]) / max(np.percentile(rows[int(0.22 * bh):int(0.5 * bh)], 80), 1) if bh > 12 else 1
    return ramp(head, 0.95, 0.8) * ramp(bh / h, 0.17, 0.24) * ramp(lean, 16, 4) * ramp(abs(cx / w - 0.5), 0.24, 0.08) * ramp(bw / bh, 0.3, 0.42) * ramp(bw / bh, 0.85, 0.68) * ramp(alike, 0.5, 0.75)


def fit(was, m, now):
    """The outline moved from the picture it was found in to the one that is shown: a recording may be a frame off."""
    small = lambda f: cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
    a, b = small(was), small(now)
    if cv2.absdiff(a, b).mean() < 0.6:
        return m
    fl = cv2.calcOpticalFlowFarneback(cv2.cvtColor(b, 6), cv2.cvtColor(a, 6), None, .5, 4, 21, 3, 5, 1.1, 0)
    on = cv2.dilate(cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8)) > 0
    dx, dy = (float(np.median(fl[..., i][on])) * m.shape[1] / W for i in (0, 1))      # as a whole, so its edge stays clean
    return cv2.warpAffine(m, np.float32([[1, 0, -dx], [0, 1, -dy]]), m.shape[::-1], flags=cv2.INTER_NEAREST)


def full(m, now):
    """The outline completed on the very picture that is shown: a leg or an edge of the enemy that was left out. What touches it and is
    clearly not the colour of the world around belongs to it. Never much more than there was."""
    h, w = m.shape
    lab = cv2.cvtColor(cv2.resize(now, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    size = max(int(0.035 * w) | 1, 3)
    on = (m > 0).astype(np.uint8)
    near = cv2.dilate(on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1, 2 * size + 1)))
    ring = (cv2.dilate(near, np.ones((size, size), np.uint8)) > 0) & (near == 0)
    if ring.sum() > 50:
        world = lab[ring]
        usual = np.median(world, 0)
        far = np.linalg.norm((lab - usual)[..., 1:], axis=2)
        edge = max(14.0, float(np.percentile(np.linalg.norm((world - usual)[:, 1:], axis=1), 90)) * 1.3)
        more = cv2.morphologyEx(((far > edge) & (near > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) | on
        _, ids = cv2.connectedComponents(more)
        more = np.isin(ids, np.unique(ids[on > 0])) & (more > 0)
        if more.sum() < 1.4 * on.sum():
            on = cv2.morphologyEx(more.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return (cv2.dilate(on, np.ones((5, 5), np.uint8)) * max(int(m.max()), 1)).astype(m.dtype)


FREE = np.ones((H, W), np.uint8)                            # without hands, hotbar, chat and effect icons
FREE[int(0.84 * H):] = FREE[:int(0.03 * H)] = FREE[int(0.5 * H):, :int(0.24 * W)] = FREE[int(0.55 * H):, int(0.76 * W):] = FREE[int(0.28 * H):int(0.62 * H), int(0.79 * W):] = 0


def mover(fr, k):
    """What moves by itself in picture k, without crystals: (weight, x, y, height), all but the weight as shares of the picture."""
    from . import crystal
    d = moving(fr, k)
    if d is None:
        return None
    a, q = (d > 16).astype(np.uint8) * FREE, H / crystal.H
    for j, g in ((k, 0.25), (max(k - 4, 0), 0.1), (min(k + 4, len(fr) - 1), 0.1)):      # one that comes or goes leaves a trace as well
        f = cv2.resize(fr[j], (crystal.W, crystal.H))
        for _, x, y, w, h in crystal.crystals(f)[0] + crystal.crystals_cage(f)[0]:
            a[int(max(y - g * h, 0) * q):int((y + (1 + g) * h) * q), int(max(x - g * w, 0) * q):int((x + (1 + g) * w) * q)] = 0
    a = cv2.morphologyEx(cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((15, 11)))
    n, lab, st, ce = cv2.connectedComponentsWithStats(a)
    best = None
    for i in range(1, n):
        _, _, w, h, s = st[i]
        if s < 0.004 * W * H or h < 0.1 * H or w > 2.2 * h:
            continue
        v = float(s * d[lab == i].mean())
        if best is None or v > best[0]:
            best = (v, float(ce[i][0]) / W, float(ce[i][1]) / H, h / H)
    return best


def line(seen):
    """Samples (second, weight, x, y, height) -> the way most of them agree on, or None. One wrong find may not pull it away."""
    seen = [s for s in seen if s[1] > 90000 and s[3] < 0.6]     # lower down it is fire, a hand or the ground
    best = None
    for i, a in enumerate(seen):
        for b in seen[i + 1:]:
            go = lambda t: [a[j] + (b[j] - a[j]) * (t - a[0]) / (b[0] - a[0]) for j in (2, 3)]
            if abs(b[2] - a[2]) + abs(b[3] - a[3]) > 4.0 * (b[0] - a[0]):       # nobody flies through the picture like that
                continue
            near = [s for s in seen if np.hypot(*(p - q for p, q in zip(go(s[0]), s[2:4]))) < 0.1]
            if len(near) >= 3 and (best is None or sum(s[1] for s in near) > best[0]):
                best = (sum(s[1] for s in near), near)
    if not best or len(best[1]) < 0.6 * len(seen):
        return None
    near = best[1]
    t, w = np.array([s[0] for s in near]), np.sqrt([s[1] for s in near])
    fits = [np.polyfit(t, [s[j] for s in near], 1, w=w) for j in (2, 3)]
    ends = (float(t.min()), float(t.max()))
    if not 0.1 < np.polyval(fits[0], ends[1]) < 0.9:        # leaves the picture before the kill
        return None
    return [[round(q, 3), *(round(float(np.clip(np.polyval(f, q), 0.02, 0.98)), 3) for f in fits)] for q in ends], round(float(np.average([s[4] for s in near], weights=w)), 3)


def outline(fr, k, at):
    """The enemy near at, cut out of picture k: (points as shares of the picture, how well it agrees with what moves), or None."""
    from . import crystal
    d = moving(fr, k)
    if d is None:
        return None
    a, f, q = (d > 14).astype(np.uint8) * FREE, cv2.resize(fr[k], (crystal.W, crystal.H)), H / crystal.H
    for _, x, y, w, h in crystal.crystals(f)[0] + crystal.crystals_cage(f)[0]:
        a[int(y * q):int((y + h) * q), int(x * q):int((x + w) * q)] = 0
    a = cv2.morphologyEx(cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((15, 11)))
    n, lab, st, ce = cv2.connectedComponentsWithStats(a)
    near = [i for i in range(1, n) if st[i][4] > 0.004 * W * H and np.hypot(ce[i][0] / W - at[0], ce[i][1] / H - at[1]) < 0.16]
    if not near:
        return None
    seed = (lab == max(near, key=lambda i: st[i][4])).astype(np.uint8)
    m = cut(fr[k], seed)
    if m is None or not 0.006 < m.mean() < 0.2:
        return None
    c = cv2.approxPolyDP(max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea), 0.8, True)[:, 0]
    return [[round(float(x) / W, 4), round(float(y) / H, 4)] for x, y in c], float((m & seed).sum() / max((m | seed).sum(), 1))


def outlines(fr, a, t, way):
    """Outlines of the enemy on their way, [[second against t, points], ...]. Empty unless nearly all are clean: a copy with a piece of floor looks broken."""
    got, count, old = [], 0, 0
    at = lambda q: [float(np.interp(q, [p[0] for p in way], [p[j] for p in way])) for j in (1, 2)]
    for k in range(4, len(fr) - 4, 3):
        q = a + k / RATE - t
        if q < way[0][0] - 0.03:
            continue
        count += 1
        o = outline(fr, k, at(q))
        if o and o[1] >= 0.55:
            got.append([round(q, 3), o[0]])
        elif count - len(got) > 2:                          # will not be enough any more
            return []
    return got if count >= 4 and len(got) >= 0.75 * count else []


def chase(path, t, n):
    """Where the enemy is in the last n seconds before t: ([[second against t, x, y], ...], height, outlines). None if it is not sure."""
    path = Path(path)
    if not path.is_file():
        return None
    st = path.stat()
    file = Path(tempfile.gettempdir()) / "pankoo_shapes" / (hashlib.sha1(f"chase5|{path}|{st.st_size}|{st.st_mtime_ns}|{t:.3f}|{n:.3f}".encode()).hexdigest() + ".json")
    try:
        return json.loads(file.read_text("utf8"))
    except (OSError, ValueError):
        pass
    a, seen = max(t - n - 4 / RATE, 0), []
    fr = read(path, a, int((t - a) * RATE))
    for k in range(4, len(fr) - 4, 3):
        b = mover(fr, k)
        if b:
            seen.append((a + k / RATE - t, *b))
    got = line(seen)
    if got:
        got = [*got, outlines(fr, a, t, got[0])]
    try:
        file.parent.mkdir(exist_ok=True)
        part = file.with_suffix(f".{os.getpid()}")
        part.write_text(json.dumps(got), "utf8")
        os.replace(part, file)
    except OSError:
        pass
    return got


def own(m, im):
    """How much of the outline has colours that the world around it does not have (0 to 1). A wall can have the shape of a player, but it
    looks like the wall next to it; a player does not."""
    h, w = m.shape
    lab = cv2.cvtColor(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32) * np.float32([0.5, 1.3, 1.3])
    on, n = (m > 0).astype(np.uint8), max(w // 16, 8) | 1
    world = lab[(cv2.dilate(on, np.ones((n, n), np.uint8)) > 0) & (cv2.dilate(on, np.ones((9, 9), np.uint8)) == 0)]
    if len(world) < 50 or not on.any():
        return 0.0
    cv2.setRNGSeed(1)
    usual = cv2.kmeans(world[::max(1, len(world) // 3000)], 5, None, (3, 15, 1.0), 2, cv2.KMEANS_PP_CENTERS)[2]
    return float((np.linalg.norm(lab[on > 0][:, None] - usual[None], axis=2).min(1) > 14).mean())


def clean(path, fr, k, t):
    """The enemy in picture k with an exact outline you recognise a player in: (how good, outline, large picture) or None."""
    m, q, _ = find(fr, k)
    if m is None or q < SURE - 0.12:
        return None
    m = body(m)
    q *= solid(m) * (0.5 + 0.5 * like(m))
    g, p, _ = find(fr, k + 2)
    if q < 0.6 or g is None or p < 0.6:
        return None
    g, x = body(g), follow(fr[k + 1], follow(fr[k], m, fr[k + 1]), fr[k + 2])
    if (x & g).sum() < 0.5 * max((x | g).sum(), 1):
        return None
    big = read(path, t, 1, (2 * W, 2 * H))
    if not big:
        return None
    m = sharp(big[0], fit(fr[k], m, big[0]))
    up, alone = pose(m), own(m, big[0])
    if up < 0.6 or alone < 0.75:
        return None
    up *= alone * min((m > 0).sum() / max((full(m, big[0]) > 0).sum(), 1) / 0.85, 1)      # nothing of the enemy left out
    return (q * up * (0.6 + 0.4 * min(cv2.boundingRect(m)[3] / (0.88 * H), 1)), m, big[0])


def glance(path, a, n):
    """How good n seconds from a on look as a small picture: (0 to 2: is the enemy clearly seen and how large, share of it that is black, mean colour)."""
    path = Path(path)
    if not path.is_file():
        return 0.0, 0.0, (0.0, 0.0, 0.0)
    st = path.stat()
    file = Path(tempfile.gettempdir()) / "pankoo_shapes" / (hashlib.sha1(f"glance2|{path}|{st.st_size}|{st.st_mtime_ns}|{a:.3f}|{n:.2f}".encode()).hexdigest() + ".json")
    try:
        return tuple(json.loads(file.read_text("utf8")))
    except (OSError, ValueError):
        pass
    fr, seen = read(path, a, max(int(n * RATE), 9)), []
    at = range(4, len(fr) - 4, 9)
    for k in at:
        b = mover(fr, k)
        if b:
            seen.append((k / RATE, *b))
    sure, some = line(seen), fr[::5] or [np.zeros((H, W, 3), np.uint8)]
    tall = float(np.median([x[4] for x in seen])) if seen else 0.0
    got = (1.0 * bool(sure) + min(tall / 0.35, 1.0) * len(seen) / max(len(at), 1),
           float(np.median([(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[: int(0.85 * H)] < 42).mean() for f in some])),
           tuple(float(v) for v in np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0) for f in some], 0)))
    try:
        file.parent.mkdir(exist_ok=True)
        part = file.with_suffix(f".{os.getpid()}")
        part.write_text(json.dumps(got), "utf8")
        os.replace(part, file)
    except OSError:
        pass
    return got


def stands(path, a, b, tries=2):
    """Moments between a and b at which the enemy stands in clear view with a clean outline, the best first: [(how good, second)]."""
    path = Path(path)
    if not path.is_file() or b - a < 0.3:
        return []
    st, first = path.stat(), math.ceil(a * RATE)
    file = Path(tempfile.gettempdir()) / "pankoo_shapes" / (hashlib.sha1(f"stands8|{path}|{st.st_size}|{st.st_mtime_ns}|{first}|{b:.2f}".encode()).hexdigest() + ".npy")
    try:
        return [tuple(x) for x in np.load(file).tolist()]
    except (OSError, ValueError):
        pass
    fr, best = read(path, first / RATE, int(b * RATE) - first + 6), []
    for k in range(len(fr) - 7, 3, -4):
        m, q, _ = find(fr, k)
        if m is None or q < SURE - 0.12 or cv2.boundingRect(m)[3] < 0.16 * H:
            continue                                        # nobody there: no need to look at the pictures around it
        near = [(got[0], n, got) for n in range(max(k - 2, 4), min(k + 2, len(fr) - 6)) if (got := clean(path, fr, n, (first + n) / RATE))]
        if near:
            q, n, got = max(near, key=lambda x: x[:2])
            best.append((q, round((first + n) / RATE, 4)))
            keep(path, best[-1][1], fr[n], *got)
            if len(best) >= tries:
                break
    best = [(round(float(q), 3), round(t, 4)) for q, t in sorted(best, reverse=True)]
    try:
        file.parent.mkdir(exist_ok=True)
        part = file.with_suffix(f".{os.getpid()}.npy")
        np.save(part, np.array(best, float).reshape(-1, 2))
        os.replace(part, file)
    except OSError:
        pass
    return best


def kept(path, at):
    st = path.stat()
    return Path(tempfile.gettempdir()) / "pankoo_shapes" / (hashlib.sha1(f"stood3|{path}|{st.st_size}|{st.st_mtime_ns}|{at:.4f}".encode()).hexdigest() + ".npz")


def keep(path, at, f, q, m, big):
    """Save a moment as it was found. Opened a second time a video may give slightly different pictures."""
    small, file = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST), kept(path, at)
    ring = (cv2.dilate(small, np.ones((25, 25), np.uint8)) > 0) & (small == 0)
    file.parent.mkdir(exist_ok=True)
    part = file.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(part, m=m, q=q, c=cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[ring].astype(np.float32).mean(0), p=cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA))
    os.replace(part, file)


def stood(path, t, at):
    """What spot gives back, for the very moment that stands has chosen."""
    path = Path(path)
    for again in (False, True):
        try:
            g = np.load(kept(path, at))
            return round(at - t, 4), g["m"], float(g["q"]), g["c"], g["p"]
        except (OSError, ValueError, KeyError):
            if again or not path.is_file():
                return None
        fr = read(path, at - 7 / RATE, 18)                  # the saved one is gone: the best picture close to it
        got = [(x[0], k, x) for k in range(4, 11) if k + 6 < len(fr) and (x := clean(path, fr, k, at + (k - 7) / RATE))]
        if not got:
            return None
        _, k, x = max(got, key=lambda x: x[:2])
        keep(path, at, fr[k], *x)


def spot(path, t, offsets):
    """The best moment among t + offsets to stand still on the enemy: (offset, outline, how sure, colour around it, the picture). None without a player."""
    path = Path(path)
    if not path.is_file():
        return None
    st = path.stat()
    offsets = [round(float(o), 3) for o in offsets]
    key = hashlib.sha1(f"20|{path}|{st.st_size}|{st.st_mtime_ns}|{t:.3f}|{offsets}".encode()).hexdigest()
    file = Path(tempfile.gettempdir()) / "pankoo_shapes" / f"{key}.npz"
    try:
        got = np.load(file)
        return (float(got["o"]), got["m"], float(got["q"]), got["c"], got["p"]) if len(got["m"]) else None
    except (OSError, ValueError, KeyError):
        pass
    lead, found = 4, []
    first = t + offsets[0] - lead / RATE
    fr = read(path, first, int((offsets[-1] - offsets[0]) * RATE) + 2 * lead + 4)
    for o in offsets:
        k = int(round((o - offsets[0]) * RATE)) + lead
        if k + 6 >= len(fr):
            break
        m, q, _ = find(fr, k)
        if m is None or q < SURE - 0.12:
            continue
        m = body(m)
        q *= solid(m) * (0.5 + 0.5 * like(m))
        stands = pose(m)
        if q < 0.6 or stands < 0.4:                         # turned away, leaning or at the side: nobody recognises a player in that
            continue
        q *= 0.5 + 0.5 * stands * (0.7 + 0.3 * min(cv2.boundingRect(m)[3] / (0.44 * H), 1))
        g, p, _ = find(fr, k + 2)                           # the same player has to be there two pictures later
        if g is None or p < 0.6:
            continue
        g = body(g)
        x = follow(fr[k + 1], follow(fr[k], m, fr[k + 1]), fr[k + 2])
        same = (x & g).sum() / max((x | g).sum(), 1)
        q *= same * (0.55 + 0.45 * min(o / 0.6, 1))           # a longer look back is nicer
        if same < 0.5:
            continue
        found.append((q, o, m, k))
        if q > 0.84 and len(found) > 2:
            break
    best = None
    for q, o, m, k in sorted(found, key=lambda x: -x[0])[:4]:
        big = read(path, t + o, 1, (2 * W, 2 * H))
        if big:
            m = sharp(big[0], fit(fr[k], m, big[0]))
        if pose(m) >= 0.5 and (not big or own(m, big[0]) >= 0.75):                                  # the exact outline decides, the rough one can be wrong
            best = (q, o, m, k)
            break
    if best:
        q, o, m, k = best
        ring = cv2.dilate(cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST), np.ones((25, 25), np.uint8)) > 0
        ring &= cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) == 0
        c = cv2.cvtColor(fr[k], cv2.COLOR_BGR2LAB)[ring].astype(np.float32).mean(0)
        got = (o, m, q, c, cv2.resize(big[0], (W, H), interpolation=cv2.INTER_AREA) if big else fr[k])
    else:
        got = None
    try:
        file.parent.mkdir(exist_ok=True)
        part = file.with_suffix(f".{os.getpid()}.npz")
        np.savez_compressed(part, o=got[0] if got else 0, m=got[1] if got else np.zeros(0), q=got[2] if got else 0, c=got[3] if got else np.zeros(3), p=got[4] if got else np.zeros(0))
        os.replace(part, file)
    except OSError:
        pass
    return got
