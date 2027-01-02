"""Per-frame picture work. Everything depends on time, never on frame count: one source frame comes in, one picture
goes out. What happens when is decided by director.py; what an effect does over time is in fx.py; this file paints it."""
import math

import cv2
import numpy as np

from . import blur, fx, gpu
from .fx import ease as _ease, noise

OVERLAP = ("dissolve", "window", "strip", "wipe", "flare", "luma", "push", "circle", "clock", "blocks", "blinds", "flip3d", "portal", "frame", "iris", "stack", "ring")  # both clips are visible, see render.py


SWIPE = (0.62, 0.635)                                       # seconds the old clip needs to leave, size of the small picture


def swiped(tr, t, leaving, start, end):
    """Where the picture is during a swipe: (size, x). It shrinks fast, shoots out sideways, a moment of black, the next one shoots in and rushes back to full size.
    All curves are fast first and slow down softly. None: full picture."""
    small, side = SWIPE[1], 1 if tr["kind"].endswith("right") else -1
    if leaving:
        n = tr.get("span", SWIPE[0])
        u = t - (end - n)
        if u < 0:
            return None
        go = u - (n - min(0.36, 0.6 * n))
        return small + (1 - small) * (0.6 * math.exp(-u / 0.025) + 0.4 * math.exp(-u / 0.13)), side * 0.92 * (1 - math.exp(-go / 0.065)) if go > 0 else 0.0
    u = t - start
    back = u - tr.get("hold", 0.5)
    if back > 0.4:
        return None
    return (small if back < 0 else 1 - (1 - small) * math.exp(-back / 0.05)), -side * 0.84 * math.exp(-max(u, 0) / 0.085)


def ease(u):
    return _ease("smooth", u)


def frame_state(t, shot, nxt, style):
    """All animated values for one output moment, with the blur a real camera would add to these moves."""
    s = moment(t, shot, nxt, style)
    for tr, leaving in ((shot["trans"], False), (nxt["trans"] if nxt else None, True)):
        if tr and tr["kind"].startswith("swipe") and swiped(tr, t, leaving, shot["start"], shot["end"]):
            way = [swiped(tr, t - k / 900, leaving, shot["start"], shot["end"]) or (1.0, 0.0) for k in range(16)]       # a full 60 fps frame of open shutter: the speed has to be seen
            s["card"], s["trail"] = (*way[0], 0.0, 0.0, 0), way
        elif tr and leaving and tr["kind"].startswith("swipe"):
            u = t - (shot["end"] - tr.get("span", SWIPE[0])) + tr.get("lead", 0.25)          # a short push of blur, calm for a moment, then it gets small
            if 0 <= u < 0.135:
                rush = min(u / 0.035, 1) * min(1, 1 - (u - 0.035) / 0.1) ** 2
                s["radial"], s["scale"] = max(s["radial"], 0.08 * rush), s["scale"] * (1 + 0.05 * rush)
    d, near = 1 / 120, t - shot["start"] > 2 / 120          # half a 60 fps frame of open shutter, never across a cut
    if near and (shot.get("cues") or shot["trans"]["kind"] != "cut" or nxt):
        o = moment(t - d, shot, nxt, style)
        k = (0.35 + 0.8 * style.get("smear", 0)) * min(style.get("blur", 0), 1)      # none at all with the motion blur slider at 0
        s["radial"] = max(s["radial"], min(0.045, k * abs(s["scale"] - o["scale"]) / max(s["scale"], 0.5)))
        s["blur"] = tuple(max(b, min(0.02, k * abs(s[a] - o[a]))) for b, a in zip(s["blur"], ("x", "y")))
    return s


def moment(t, shot, nxt, style):
    s = dict(scale=1.0, x=0.0, y=0.0, rot=0.0, flash=0.0, ca=0.0, bloom=0.0, vig=0.0, blur=(0.0, 0.0), radial=0.0, slices=0.0, white=0.0, black=0.0,
             hold=True, dark=0.0, grey=0.0, hard=0.0, burst=0.0, outline=0.0, lens=0.0, wave=None, at=(0.5, 0.42), pop=0.0, expo=0.0, contrast=0.0, echo=0.0,
             frame=None, spot=0.0, rim=0.0, bars=0.0, veil=0.0, soft=0.0, blown=0.0, leak=None,
             smash=(0.0, True), swap=None, bulge=0.0, swing=(0.0, 0.0), rays=0.0, aura=0.0, sheen=None, pixel=0.0, heat=None, mirror=0, step=0, card=None, shut=None, trail=None,
             vortex=0.0, tile=0.0, shatter=0.0, vhs=0.0, rgbtime=0.0, solar=0.0, glint=0.0, bolt=None, tone=None, prism=None, omen=None)
    amount, z = style["zoom"] * shot["ov"].get("effects", 0.0 if shot.get("calm") else 1.0), style["zoom_shape"]
    start, end = shot["start"], shot["end"]
    if z == "float":                                        # all others leave the camera alone between the effects
        s["scale"] += amount * (0.12 + 0.12 * math.sin((t - start) * 0.9))
        s["x"] += 0.1 * amount * math.sin(t * 0.7)
        s["y"] += 0.08 * amount * math.sin(t * 0.53 + 1)
    if style["shake_shape"] == "sway":
        k = style["shake"] * shot["ov"].get("effects", 0.0 if shot.get("calm") else 1.0)
        s["x"] += k * noise(t * 0.8, 1)
        s["y"] += k * noise(t * 0.7, 5)
        s["rot"] += k * 25 * noise(t * 0.5, 9)
        s["scale"] += 2.4 * k
    for c in shot.get("cues") or []:
        fx.apply(s, t, c)
    # a turned or shifted picture has to be larger than the frame, or its edge comes into view
    a = math.radians(abs(s["rot"]))
    s["scale"] = max(s["scale"], math.cos(a) + 1.78 * math.sin(a) + 2 * abs(s["y"]) + 0.6 * abs(s["x"]) * math.sin(a), math.cos(a) + 0.57 * math.sin(a) + 2 * abs(s["x"]))
    if style.get("fade_in", 0) > 0 and shot["trans"].get("why") == "opening":      # the edit starts out of black, and is there before the first hit
        rise = min(style["fade_in"], max(0.2, min([i["t"] for i in shot["impacts"]] or [end]) - start - 0.3))
        s["black"] = 1 - ease(min(max(t - start, 0) / rise, 1))
    if nxt is None and not shot.get("front"):               # the edit ends on black, after the last kill was seen
        gone = shot.get("dark", end)                        # earlier than the end if the recording stops too soon
        left = gone - max([i["t"] for i in shot["impacts"]] or [start])
        out = max(min(0.35, max(0.1, 0.5 * left)), min(max(style.get("fade_out", 0.3), 0.5), left - 0.95))      # the kill can be seen first
        if gone - t < out:
            s["black"] = ease(1 - max(gone - t, 0) / out)
    # cuts: this shot leaves, the next arrives with the same movement
    for tr, d, leaving in ((shot["trans"], t - start, False), (nxt["trans"] if nxt else None, end - t, True)):
        if not tr or tr["kind"] == "cut":
            continue
        span = style["span"]
        kind, _, way = tr["kind"].partition(" ")
        power = min(1.0, tr["power"] * style["trans"])
        if kind == "portal" and leaving and 0 <= d < 0.14:      # the old clip already rushes towards the player
            q = (1 - d / 0.14) ** 2
            s["scale"] *= 1 + 0.45 * q * power
            s["radial"] = max(s["radial"], 0.07 * q * power)
        if kind in OVERLAP:
            u = min(max((-d if leaving else d) / max(tr.get("span", 0.3), 0.05), 0), 1)
            if d < 0 or not leaving:
                if kind == "dissolve":                      # the old clip drifts past the camera while the new one settles
                    s["scale"] *= 1 + power * (0.05 * u * u if leaving else 0.03 * (1 - u) ** 2)
                    s["radial"] = max(s["radial"], 0.03 * power * (u if leaving else (1 - u) ** 2))
                elif kind == "flare":                       # both clips meet in the light
                    s["expo"] += 1.3 * power * (ease(u) if leaving else (1 - u) ** 2)
                    s["scale"] *= 1 + 0.02 * power * (u if leaving else (1 - u) ** 2)
                elif kind == "wipe":
                    s["scale"] *= 1 + 0.02 * power * (u if leaving else (1 - u) ** 2)
            continue
        if kind == "dip":                                   # a short breath, slower out than in
            span = 0.34 if leaving else 0.2
        if kind == "blink":
            span = 0.09
        if kind == "warp":                                  # five pictures before the cut, and a softer landing
            span = 5 / 60 if leaving else 0.3
        if not -0.02 <= d < span:                           # the picture on the cut may lie a hair before it
            continue
        d = max(d, 0.0)
        u = (1 - d / span) ** 2.5 * power
        sign = 1 if leaving else -1
        vx, vy = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1), "up left": (-0.75, -0.75), "up right": (0.75, -0.75), "down left": (-0.75, 0.75), "down right": (0.75, 0.75)}.get(way, (0, 0))
        s["hold"] = False
        if kind == "whip":
            s["x"] += sign * vx * 0.26 * u                  # the picture goes on mirrored past its edge: a move, not a zoom
            s["y"] += sign * vy * 0.26 * u
            s["scale"] *= 1 + 0.06 * u
            s["blur"] = (abs(vx) * 0.11 * u, abs(vy) * 0.11 * u)
        elif kind == "warp":                                # thrown over its mirrored edge, and bent like glass on the way
            s["x"] += sign * vx * 0.42 * u
            s["y"] += sign * vy * 0.42 * u
            s["scale"] *= 1 + 0.1 * u
            s["bulge"] += (0.5 if leaving else -0.4) * u
            s["blur"] = (abs(vx) * 0.13 * u, abs(vy) * 0.13 * u)
        elif kind == "rgb":                                 # the colours fly apart and meet again in the next clip
            s["ca"] += 0.055 * u
            s["scale"] *= 1 + 0.1 * u
            s["radial"] = max(s["radial"], 0.03 * u)
        elif kind == "slide":
            s["x"] += sign * vx * 0.34 * u
            s["y"] += sign * vy * 0.34 * u
            s["scale"] *= 1 + 0.06 * u
            s["blur"] = (abs(vx) * 0.07 * u, abs(vy) * 0.07 * u)
        elif kind == "zoom":
            s["scale"] *= 1 + (0.55 if leaving else 0.35) * u
            s["radial"] = max(s["radial"], 0.10 * u)
        elif kind == "spin":
            s["rot"] += sign * 26 * u
            s["scale"] *= 1 + 0.95 * u
            s["radial"] = max(s["radial"], 0.06 * u)
        elif kind == "flash":
            s["white"] = max(s["white"], 0.6 * u)
            s["scale"] *= 1 + 0.22 * u
        elif kind == "dip":
            s["black"] = max(s["black"], min(1.0, 1.15 * (1 - d / span) * power + 0.1))
        elif kind == "blink":                               # an eye that closes for a moment
            s["lens"] = max(s["lens"], 2.4 * ease(1 - d / span) * power)
            s["dark"] = max(s["dark"], 0.6 * ease(1 - d / span) * power)
        elif kind == "pixels":                              # falls apart into large pixels and comes back out of them
            s["pixel"] = max(s["pixel"], ease(1 - d / span) * power)
        elif kind == "glitch":
            s["slices"] = max(s["slices"], 0.9 * u + 0.1)
            s["ca"] += 0.008 * u
    return s


def rgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def own_colours(table, style):
    """Brightness, contrast and warmth from the Adjust tab, on top of everything the style does."""
    light, contrast, warm = style.get("own") or (0, 0, 0)
    if max(abs(light), abs(contrast), abs(warm)) < 0.005:
        return table
    x = table.reshape(256, 3).astype(np.float64) / 255
    x = np.clip(x, 0, 1) ** (2.0 ** (-0.9 * light))        # black stays black and white stays white
    x = x + 0.45 * contrast * np.sin((x - 0.5) * 2 * math.pi) / math.pi
    x = x * (1 + 0.16 * warm * np.array([-1.0, 0.0, 1.0]))    # B, G, R
    return np.round(255 * np.clip(x, 0, 1)).astype(np.uint8).reshape(256, 1, 3)


def grade_tables(levels, style):
    return own_colours(style_tables(levels, style), style)


def style_tables(levels, style):
    """One curve per channel: correct only what is wrong, then add the look.
    Bright maps are never pushed brighter, dark arenas are never crushed."""
    paint = style.get("paint", 1.0)
    same = np.repeat(np.arange(256, dtype=np.float64)[:, None], 3, 1)
    if paint < 0.02:                                        # original colours, value for value
        return same.astype(np.uint8).reshape(256, 1, 3)
    p1, p99, mean, _ = levels
    bright = min(max((mean - 95) / 70, 0), 1)               # 0 dark arena, 1 desert at noon
    x = np.arange(256) / 255
    low = min(p1, 18) / 255 * 0.6
    top = max(p99, 215 + 40 * bright) / 255
    x = np.clip((x - low) / (min(top + 0.02, 1.0) - low), 0, 1)
    x = x ** (1 + 0.16 * bright - 0.10 * (1 - bright) * (mean < 60))
    c = style["contrast"] * (1 - 0.6 * bright)
    x = x + c * np.sin((x - 0.5) * 2 * math.pi) / math.pi
    x = np.maximum(x, 0.45 * np.arange(256) / 255)          # caves and obsidian keep their detail
    if bright > 0.2:                                        # soft shoulder instead of clipping sand and sky
        k = 0.80
        x = np.where(x > k, k + (1 - k) * np.tanh((x - k) / (1 - k)) * 0.93, x)
    out = []
    sh, li = rgb(style["shadow"]), rgb(style["light"])
    gs, gl, t = sum(sh) / 3, max(li), style["tint"]
    for j, warm in ((2, -1), (1, 0), (0, 1)):               # B, G, R
        y = x * (1 + warm * style["temp"])
        y = y + t * (sh[j] - gs) * 1.1 * (1 - x) ** 2 * (0.35 + x)
        y = y * (1 - t * (1 - li[j] / gl) * x)
        out.append(np.clip(y, 0, 1))
    full = np.stack([o * 255 for o in out], 1)
    return np.round(same + (full - same) * paint).astype(np.uint8).reshape(256, 1, 3)


def tone(img, table):
    """Light and tint follow the brightness of a pixel; its colour stays exactly as strong as it was recorded."""
    d = table.reshape(256, 3).astype(np.int16) - np.arange(256, dtype=np.int16)[:, None]
    up, down = np.clip(d, 0, 255).astype(np.uint8), np.clip(-d, 0, 255).astype(np.uint8)
    more, less = up.any(0), down.any(0)                     # what changes nothing is not calculated
    if not more.any() and not less.any():
        return img
    plain, out = (d == d[:, :1]).all(), np.empty_like(img)
    for y in range(0, img.shape[0], 72):                    # in strips that fit the cache of the processor: twice as fast
        x = img[y:y + 72]
        grey, parts = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.split(x)
        # no further than the strongest and the weakest channel allow, or a blue sky turns pale
        room, floor = cv2.bitwise_not(cv2.max(cv2.max(parts[0], parts[1]), parts[2])), cv2.min(cv2.min(parts[0], parts[1]), parts[2])
        lift = [(cv2.min(cv2.LUT(grey, up[:, k]), room) if more[k] else None, cv2.min(cv2.LUT(grey, down[:, k]), floor) if less[k] else None) for k in range(1 if plain else 3)]
        done = []
        for c, (u, o) in zip(parts, lift * 3 if plain else lift):
            c = c if u is None else cv2.add(c, u)
            done.append(c if o is None else cv2.subtract(c, o))
        out[y:y + 72] = cv2.merge(done)
    return out


def lighten(out, light):
    """Add light that only fills the room a pixel has left, so bright places keep their detail instead of turning white."""
    return cv2.add(out, cv2.multiply(cv2.min(light, (205, 205, 205, 0)), cv2.bitwise_not(out), scale=1 / 255))


class Painter:
    def __init__(self, src_size, out_size, framing):
        self.sw, self.sh = src_size
        self.w, self.h = out_size
        cover, contain = max(self.w / self.sw, self.h / self.sh), min(self.w / self.sw, self.h / self.sh)
        self.base = cover if framing != "fit" else contain
        self.boxed = framing == "fit" and cover / contain > 1.02
        self.wide = abs(self.w / self.h - self.sw / self.sh) < 0.09
        y, x = np.mgrid[-1:1:self.h * 1j, -1:1:self.w * 1j].astype(np.float32)
        self.radius = np.clip((x * x + y * y) / 2, 0, 1) ** 1.3
        self.across, self.down = x, y
        self.vmaps, self.rushes, self.curves, self.last, self.held = {}, {}, {}, None, None
        self.past, self.cells = [], None
        rng = np.random.default_rng(1)
        self.grain = [cv2.resize(np.abs(rng.normal(0, 1, (self.h // 2 + 1, self.w // 2 + 1))).astype(np.float32), (self.w, self.h))
                      for _ in range(4)]
        # hotbar and hearts: soft-edged patch that stays put while the world moves
        self.hx0, self.hx1, self.hy0 = int(0.335 * self.w), int(0.665 * self.w), int(0.865 * self.h)
        m = np.zeros((self.h - self.hy0, self.hx1 - self.hx0), np.float32)
        f = max(4, self.h // 60)
        m[f:, f:-f] = 1
        m = cv2.GaussianBlur(m, (0, 0), f / 2)
        m[-f:] = np.maximum(m[-f:], m[-f - 1])
        self.hud = m
        c = max(6, round(self.h / 135))                     # comic dots, 45 degrees
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        u, v = (xx + yy) * 0.7071 * math.pi / c, (xx - yy) * 0.7071 * math.pi / c
        self.dots = ((np.cos(u) * np.cos(v) + 1) * 127.5).astype(np.uint8)
        self.lines = np.where(np.arange(self.h) % max(3, self.h // 270) == 0, 215, 255).astype(np.uint8)[:, None, None]
        self.lines = np.broadcast_to(self.lines, (self.h, self.w, 3)).copy()

    def matrix(self, scale, x, y, rot, base=None):
        k = (base or self.base) * scale
        a = math.radians(rot)
        c, s = k * math.cos(a), k * math.sin(a)
        cx, cy = self.sw / 2, self.sh / 2
        return np.float32([[c, -s, self.w / 2 + x * self.w - c * cx + s * cy],
                           [s, c, self.h / 2 + y * self.h - s * cx - c * cy]])

    def draw(self, img, s, style, table, index, levels, plain=False):
        sun = min(max((levels[2] - 95) / 70, 0), 1)          # sand and sky are bright and yellow already: far less glow on top
        if sun > 0.02 and style["look"] in ("neon", "dream"):
            style = {**style, "look_amount": style["look_amount"] * (1 - 0.65 * sun)}
        still = abs(s["scale"] - 1) < 4e-4 and abs(s["x"]) < 2e-4 and abs(s["y"]) < 2e-4 and abs(s["rot"]) < 0.01
        same = (self.sw, self.sh) == (self.w, self.h)
        soft = s["radial"] > 0.008 or max(s["blur"]) > 0.004     # blurred right after: fine interpolation would be wasted
        interp = cv2.INTER_AREA if self.base < 0.6 else cv2.INTER_LINEAR if self.base < 1 or soft else cv2.INTER_CUBIC

        def warp(im, k=1.0, m=None, size=None):
            m = self.matrix(s["scale"] * k, s["x"], s["y"], s["rot"]) if m is None else m
            on = gpu.warp(im, m, (self.w, self.h), interp) if size is None else None
            if on is not None:
                return on
            return cv2.warpAffine(im, m, size or (self.w, self.h), flags=interp, borderMode=cv2.BORDER_REFLECT_101)
        if plain:
            still, s = True, {**s, "ca": 0}
        if still and same:
            out = img
        else:
            out = warp(img, m=self.matrix(1, 0, 0, 0) if still else None)
        if plain or s["ca"] > 0.0006 or s["radial"] > 0.003 or max(int(v * d) for v, d in zip(s["blur"], (self.w, self.h))) > 1:
            out = gpu.host(out)                             # otherwise it stays on the card for the colours
        if plain:
            return self.box(out, img) if self.boxed else np.ascontiguousarray(out)
        if s["ca"] > 0.0006:                                # red and blue scaled apart, the centre stays sharp
            b, g, r = cv2.split(out)
            grow = lambda im, k: cv2.warpAffine(im, cv2.getRotationMatrix2D((self.w / 2, self.h / 2), 0, k), (self.w, self.h), borderMode=cv2.BORDER_REFLECT_101)
            real = cv2.subtract(g, cv2.max(b, r))
            b, r = grow(b, 1 - s["ca"]), grow(r, 1 + s["ca"])
            out = cv2.merge([b, cv2.min(g, cv2.add(cv2.max(b, r), real)), r])      # split edges may turn red or blue, never green
        if s["radial"] > 0.003:
            out = self.rush(out, s["radial"])
        bx, by = (int(v * d) | 1 for v, d in zip(s["blur"], (self.w, self.h)))
        if bx > 2 or by > 2:
            out = cv2.blur(out, (bx, by), borderType=cv2.BORDER_REFLECT_101)
        out = self.colour(out, style, table)
        out = self.look(out, style, levels, index)
        if abs(s["expo"]) > 0.02 or s["contrast"] > 0.01:
            out = self.expose(out, s["expo"], s["contrast"], levels)
        if s["bloom"] > 0.02 and style["look"] != "manga":  # light from the crystals only, never from sand or sky
            small = cv2.resize(out, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA)
            b, g, r = cv2.split(small)
            pink = cv2.threshold(cv2.subtract(cv2.min(b, r), g), 34, 255, cv2.THRESH_BINARY)[1]
            if cv2.countNonZero(pink) > 6:
                glow = cv2.GaussianBlur(cv2.bitwise_and(small, small, mask=pink), (0, 0), self.h / 100)
                out = cv2.addWeighted(out, 1, cv2.resize(glow, (self.w, self.h)), min(s["bloom"], 0.95), 0)
        if s["pop"] > 0.03:                                 # colour that left before the hit comes back with a little light, never stronger than recorded
            out = cv2.convertScaleAbs(out, alpha=1 + 0.08 * s["pop"] * (1 - sun))
        if s["wave"]:
            out = self.ring(out, s)
        if s["rim"] > 0.03:
            out = self.trace(out, s, style)
        if s["spot"] > 0.03:
            out = self.spotlight(out, s)
        vig = round(min(style["vignette"] + s["vig"], 0.6) * 25) / 25
        if vig > 0.01:
            if vig not in self.vmaps:
                v = np.round(255 * (1 - vig * self.radius)).astype(np.uint8)
                self.vmaps[vig] = cv2.merge([v, v, v])
            out = cv2.multiply(out, self.vmaps[vig], scale=1 / 255)
        moved = not still and s["hold"] and self.wide and style["look"] in ("none", "noir", "glitch")
        if moved:                                           # the HUD does not zoom or shake
            m = self.matrix(1, 0, 0, 0)
            m[0, 2] -= self.hx0
            m[1, 2] -= self.hy0
            size = (self.hx1 - self.hx0, self.h - self.hy0)
            patch = self.look(self.colour(warp(img, m=m, size=size), style, table), style, levels, index)
            part = out[self.hy0:, self.hx0:self.hx1]
            out[self.hy0:, self.hx0:self.hx1] = cv2.blendLinear(patch, part, self.hud, 1 - self.hud)
        if s["slices"] > 0.05:
            out = self.tear(out, s["slices"], index)
        if style["grain"] > 0.002:
            g = np.clip(self.grain[index % 4] * style["grain"] * 255, 0, 60).astype(np.uint8)
            g = cv2.merge([g, g, g])
            out = cv2.add(out, g) if index % 2 else cv2.subtract(out, g)
        ghost = max(0.45 * style["echo"], s["echo"])
        if ghost > 0.03 and self.last is not None and (s["echo"] > 0.03 or not still):
            out = cv2.addWeighted(out, 1 - ghost, self.last, ghost, 0)
        self.last = out
        if self.boxed:
            out = self.box(out, img)
        if s["frame"]:
            out = self.impact_frame(out, *s["frame"], style)
        if s["flash"] > 0.01 or s["white"] > 0.01:          # weaker the brighter the scene already is
            light = float(cv2.resize(out, (32, 18), interpolation=cv2.INTER_AREA).mean()) / 255
            a = min(s["flash"] + s["white"], 0.6) * max(0.12, 1.1 - 1.7 * light)
            out = cv2.addWeighted(out, 1 - a, np.full_like(out, (255, 236, 248)), a, 0)
        if sun > 0:                                         # a desert is nearly white already
            s = {**s, "veil": s["veil"] * (1 - 0.35 * sun), "blown": s["blown"] * (1 - 0.6 * sun)}
        if s["soft"] > 0.03:                                # out of focus: calculated small, the eye cannot tell
            k = 8 if s["soft"] > 0.35 else 4 if s["soft"] > 0.12 else 2
            small = cv2.resize(out, (max(self.w // k, 2), max(self.h // k, 2)), interpolation=cv2.INTER_AREA)
            out = cv2.resize(cv2.GaussianBlur(small, (0, 0), max(0.03 * self.h * s["soft"] / k, 0.3)), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        if s["blown"] > 0.02:
            mean = max(float(cv2.resize(out, (32, 18), interpolation=cv2.INTER_AREA).mean()), 12.0)
            gain, rich = 1 + s["blown"] * (min(max(235 / mean, 1.25), 3.6) - 1), 1 + 0.35 * s["blown"]      # the light burns out, black stays black and the colours get stronger
            mix = gain * (rich * np.eye(3) + (1 - rich) * np.float64([[0.114, 0.587, 0.299]] * 3))
            out = cv2.transform(out, np.hstack([mix, np.full((3, 1), -14.0 * s["blown"])]))
        if s["leak"] and s["leak"][0] > 0.01:
            out = self.leak(out, *s["leak"])
        if s["tone"]:
            out = self.tint(out, *s["tone"])
        if s["prism"] and s["prism"][0] > 0.01:
            out = self.prism(out, *s["prism"])
        out = self.bend(out, s, sun)
        if s["veil"] > 0.01:
            out = cv2.convertScaleAbs(out, alpha=1 - s["veil"], beta=250 * s["veil"])
        if s["omen"]:
            out = self.omen(out, *s["omen"])
        if s["outline"] > 0.02:
            out = self.lines_of_light(out, s["outline"], style)
        if s["grey"] > 0.02:
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            much = 0.92 * s["grey"]
            if s["hard"] > 0.02:                     # around the middle of this picture: light gets white, shade gets black
                mid, much = float(np.clip(cv2.mean(g[::8, ::8])[0], 45, 150)), s["grey"]
                x = np.arange(256, dtype=float)
                curve = np.where(x < mid, mid * (np.minimum(x, mid) / mid) ** 2.4, 255 - (255 - mid) * ((255 - np.maximum(x, mid)) / (255 - mid)) ** 2.4)
                g = cv2.LUT(g, np.round((1 - s["hard"]) * np.arange(256) + s["hard"] * np.clip(curve, 4, 245)).astype(np.uint8))
            out = cv2.addWeighted(out, 1 - much, cv2.merge([g, g, g]), much, 0)
        if s["burst"] > 0.02:
            out = self.overexpose(out, s["burst"], style)
        if s["lens"] > 0.02:
            edge = 1 - s["lens"] * (0.17 + 0.07 * self.across ** 2)
            out = cv2.multiply(out, np.repeat(np.clip((edge - np.abs(self.down)) * self.h / 6, 0, 1)[..., None], 3, 2), dtype=cv2.CV_8U)
        if s["shut"]:
            cx, cy = self.where({**s, "at": s["shut"][2]})      # its own place: other effects of this hit look at the crystal
            form = s["shut"][3] and [self.where({**s, "at": q}) for q in s["shut"][3]]
            out = self.close_in(out, s["shut"][0], cx / self.w, cy / self.h, s["shut"][1], form)
        if s["dark"] > 0.01:
            out = cv2.convertScaleAbs(out, alpha=1 - 0.985 * min(s["dark"], 1))
        if s["card"] or abs(s["swing"][0]) + abs(s["swing"][1]) > 0.05:
            out = self.stand(out, s)
        if s["step"]:                                       # the last picture stays until the next step
            if self.held and self.held[0] == s["step"]:
                out = self.held[1]
            self.held = (s["step"], out)
        else:
            self.held = None
        if s["black"] > 0.01:
            out = cv2.convertScaleAbs(out, alpha=1 - min(s["black"], 1))
        bars = max(style["bars"], s["bars"])
        if bars > 0.004 and self.w > self.h:
            n = max(1, int(self.h * bars))
            out = out.copy() if out is img else out
            out[:n] = 0
            out[-n:] = 0
        return np.ascontiguousarray(out)

    def overexpose(self, out, b, style):
        """The camera is blinded for a moment. A soft shoulder keeps detail and the HUD in the highlights."""
        mean = max(float(cv2.resize(out, (32, 18), interpolation=cv2.INTER_AREA).mean()), 12.0)
        gain = 1 + b * (max(min(2.5 * mean, 178.0) / mean, 1.18) - 1)
        x = np.arange(256) * gain + 30 * b
        x = np.where(x > 185, 185 + 60 * (1 - np.exp(-np.maximum(x - 185, 0) / 95)), x)
        tint = rgb(style.get("spark", "#ffffff"))
        table = np.stack([np.clip(np.arange(256) * (1 - k) + x * k, 0, 245) for k in
                          (1 - 0.8 * min(b, 1) * (1 - tint[j]) for j in (2, 1, 0))], 1)
        return cv2.LUT(out, np.round(table).astype(np.uint8).reshape(256, 1, 3))

    def lines_of_light(self, out, k, style):
        """Glowing outlines on a dark world."""
        halo = cv2.resize(self.edges(out), (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        tint, deep = rgb(style["light"]), rgb(style["shadow"])
        glow = cv2.merge([cv2.convertScaleAbs(halo, alpha=0.8 * tint[j]) for j in (2, 1, 0)])
        base = cv2.addWeighted(out, 0.34, np.full_like(out, tuple(90 * deep[j] for j in (2, 1, 0))), 0.4, 0)
        new = cv2.addWeighted(out, 1 - k, cv2.add(base, glow), k, 0)
        if self.wide:                                       # hearts and hotbar stay readable
            box = (slice(self.hy0, None), slice(self.hx0, self.hx1))
            new[box] = cv2.blendLinear(np.ascontiguousarray(out[box]), np.ascontiguousarray(new[box]), self.hud, 1 - self.hud)
        return new

    def where(self, s):
        """Where the hit is on screen after the camera move."""
        x, y = s["at"]
        return ((x - 0.5) * s["scale"] + 0.5 + s["x"]) * self.w, ((y - 0.5) * s["scale"] + 0.5 + s["y"]) * self.h

    def ring(self, out, s):
        """A pressure wave that runs outwards from the kill and bends the picture for a third of a second."""
        u, power = s["wave"]
        cx, cy = self.where(s)
        r, width = self.h * (0.06 + 0.75 * ease(u) ** 0.8), self.h * 0.055
        x0, y0 = int(max(0, cx - r - 2 * width)), int(max(0, cy - r - 2 * width))
        x1, y1 = int(min(self.w, cx + r + 2 * width)), int(min(self.h * 0.86, cy + r + 2 * width))
        if x1 - x0 < 20 or y1 - y0 < 20:
            return out
        q = 4                                               # the bend is smooth, so a coarse map is enough
        xx, yy = np.meshgrid(np.arange(x0, x1, q, np.float32), np.arange(y0, y1, q, np.float32))
        dx, dy = xx - cx, yy - cy
        far = np.sqrt(dx * dx + dy * dy) + 1e-3
        k = np.exp(-((far - r) / (width * 0.6)) ** 2) * self.h * 0.075 * power * (1 - u) / far
        size = (x1 - x0, y1 - y0)
        mx, my = cv2.resize(xx - dx * k, size), cv2.resize(yy - dy * k, size)
        out = np.array(out) if not out.flags.writeable else out
        part = cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        rim = np.exp(-((far - r) / (width * 0.28)) ** 2) * 60 * power * (1 - u) ** 1.5       # a thin edge of light runs with it
        rim = cv2.resize(rim.astype(np.float32), size)
        out[y0:y1, x0:x1] = cv2.add(part, cv2.merge([cv2.convertScaleAbs(rim, alpha=a) for a in (1.0, 0.62, 0.9)]))
        return out

    def rush(self, out, k):
        """Radial blur. Each pass doubles the number of samples. Done at half size, and only where it moves: the centre stays sharp."""
        small = cv2.resize(out, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        for part in (0.5, 0.25, 0.125):
            m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + k * part)
            small = cv2.addWeighted(small, 0.5, cv2.warpAffine(small, m, (w, h), borderMode=cv2.BORDER_REFLECT_101), 0.5, 0)
        key = round(min(k, 0.1) * 100)
        if key not in self.rushes:                          # where the streak is longer than a pixel or two
            far = np.sqrt((self.across * self.w / 2) ** 2 + (self.down * self.h / 2) ** 2) * max(key, 0.5) / 100
            self.rushes[key] = np.clip((far - 1.0) / 2.5, 0, 1).astype(np.float32)
        a = self.rushes[key]
        return cv2.blendLinear(cv2.resize(small, (self.w, self.h)), np.ascontiguousarray(out), a, 1 - a)

    def bend(self, out, s, sun):
        """Effects that treat the finished picture: thrown, bent, recoloured, cut into pixels, lit."""
        w, h = self.w, self.h
        if s["smash"][0] > 0.03:
            k = int(s["smash"][0] * (0.17 * h if s["smash"][1] else 0.11 * w)) | 1
            if k > 2:
                out = cv2.blur(out, (1, k) if s["smash"][1] else (k, 1), borderType=cv2.BORDER_REFLECT_101)
        if abs(s["bulge"]) > 0.01 or s["heat"] and s["heat"][0] > 0.02:
            y, x = np.mgrid[-1:1:55j, -1:1:97j].astype(np.float32)
            f = 1 - min(max(s["bulge"], -0.45), 0.6) * (1 - np.minimum(x * x + y * y, 2) / 2) ** 1.5
            mx, my = (x * f + 1) * (w - 1) / 2, (y * f + 1) * (h - 1) / 2
            if s["heat"]:
                a, t = s["heat"]
                edge = np.clip(6 * (1 - np.abs(x)), 0, 1) * np.clip(6 * (1 - np.abs(y)), 0, 1)
                mx += 0.011 * h * a * edge * (np.sin(9 * y + 11 * t) + 0.6 * np.sin(17 * y - 5 * x + 17 * t))
                my += 0.008 * h * a * edge * np.sin(12 * x + 9 * t + 2 * y)
            out = cv2.remap(out, cv2.resize(mx, (w, h)), cv2.resize(my, (w, h)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if abs(s["vortex"]) > 0.02 or s["tile"] > 0.02 or s["shatter"] > 0.02:
            out = self.break_up(out, s)
        if s["rgbtime"] > 0.04:                             # red is a little late, blue even later
            self.past = (self.past + [out.copy()])[-9:]
            n = len(self.past) - 1
            a, b = self.past[max(0, n - int(round(4 * s["rgbtime"])))], self.past[max(0, n - int(round(8 * s["rgbtime"])))]
            out = cv2.merge([b[..., 0], out[..., 1], a[..., 2]])
        elif self.past:
            self.past = []
        if s["solar"] > 0.03:                               # the bright half of the picture turns over
            x = np.arange(256, dtype=np.float32)
            y = np.where(x > 128, 255 - x, x) * 1.35
            out = cv2.LUT(out, np.clip(x + (y - x) * s["solar"], 0, 255).astype(np.uint8))
        if s["vhs"] > 0.03:
            out = self.tape(out, s["vhs"])
        if s["mirror"]:
            out, half = np.ascontiguousarray(out).copy(), w // 2
            if s["mirror"] == 1:
                out[:, w - half:] = out[:, :half][:, ::-1]
            else:
                out[:, :half] = out[:, w - half:][:, ::-1]
        if s["pixel"] > 0.02:
            n = max(2, int(round(h * (0.004 + 0.062 * s["pixel"]))))
            out = cv2.resize(cv2.resize(out, (max(w // n, 2), max(h // n, 2)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
        if s["swap"] and s["swap"][1] > 0.02:
            m = np.float32([[0.05, 0.05, 0.95], [0.1, 0.85, 0.05], [0.9, 0.1, 0.0]]) if s["swap"][0] == "cool" else np.float32([[0.3, 0.35, 0.12], [0.1, 0.5, 0.26], [0.05, 0.42, 0.62]])
            out = cv2.transform(out, (1 - s["swap"][1]) * np.eye(3, dtype=np.float32) + s["swap"][1] * m)
        calm = 1 - 0.85 * sun
        if s["rays"] * calm > 0.03:                         # the bright parts stream away from the hit
            small = cv2.resize(out, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            lit = cv2.subtract(small, (118, 118, 118, 0))
            cx, cy = s["at"][0] * (w // 4), s["at"][1] * (h // 4)
            for part in (0.28, 0.14, 0.07, 0.035):
                lit = cv2.addWeighted(lit, 0.5, cv2.warpAffine(lit, cv2.getRotationMatrix2D((cx, cy), 0, 1 + part), (w // 4, h // 4)), 0.5, 0)
            out = lighten(out, cv2.resize(cv2.convertScaleAbs(lit, alpha=2.1 * s["rays"] * calm), (w, h)))
        if s["glint"] * calm > 0.03:                        # stars on the brightest places
            small = cv2.subtract(cv2.resize(out, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (150, 150, 150, 0))
            a, b = cv2.blur(small, (max(3, w // 15) | 1, 1)), cv2.blur(small, (1, max(3, w // 15) | 1))
            out = lighten(out, cv2.resize(cv2.convertScaleAbs(cv2.add(a, b), alpha=6 * s["glint"] * calm), (w, h)))
        if s["bolt"]:
            p, seed = s["bolt"]
            rng, sky = np.random.default_rng(seed + 11), np.zeros((h // 2, w // 2, 3), np.uint8)
            x1, y1 = s["at"][0] * w / 2, s["at"][1] * h / 2
            x0 = x1 + rng.uniform(-0.16, 0.16) * w / 2
            k = np.linspace(0, 1, 15)
            line = np.stack([x0 + (x1 - x0) * k + rng.normal(0, 0.016 * w, 15) * np.sin(math.pi * k), y1 * k], 1)
            thick = max(2, h // 240)
            cv2.polylines(sky, [line.astype(np.int32)], False, (255, 225, 205), thick, cv2.LINE_AA)
            for i in rng.choice(np.arange(3, 12), 3, False):
                side = line[i] + np.cumsum(np.stack([rng.normal(0, 0.014 * w, 5) + rng.choice([-1, 1]) * 0.011 * w, rng.uniform(0.01, 0.035, 5) * h], 1), 0)
                cv2.polylines(sky, [np.vstack([line[i:i + 1], side]).astype(np.int32)], False, (225, 170, 130), max(1, thick // 2), cv2.LINE_AA)
            glow = cv2.add(sky, cv2.convertScaleAbs(cv2.GaussianBlur(sky, (0, 0), h / 80), alpha=3.0))
            out = lighten(out, cv2.resize(cv2.convertScaleAbs(glow, alpha=min(1, 1.3 * p)), (w, h)))
        if s["aura"] * calm > 0.03:                         # a soft glow around everything bright
            small = cv2.subtract(cv2.resize(out, (w // 8, h // 8), interpolation=cv2.INTER_AREA), (95, 95, 95, 0))
            glow = cv2.add(cv2.GaussianBlur(small, (0, 0), h / 260), cv2.GaussianBlur(small, (0, 0), h / 75))
            out = lighten(out, cv2.resize(cv2.convertScaleAbs(glow, alpha=0.95 * s["aura"] * calm), (w, h)))
        if s["sheen"]:
            u, p = s["sheen"]
            band = np.exp(-((self.across + 0.55 * self.down - (-1.9 + 3.8 * u)) / 0.2) ** 2) * 120 * p * calm
            out = lighten(out, cv2.merge([band.astype(np.uint8)] * 3))
        return out

    def break_up(self, out, s):
        """Twisted around the hit, repeated as mirrored tiles, or broken into pieces that fall back into place."""
        w, h = self.w, self.h
        x, y = self.across, self.down
        mx, my = x, y
        if abs(s["vortex"]) > 0.02:
            cx, cy = 2 * s["at"][0] - 1, 2 * s["at"][1] - 1
            u, v = (x - cx) * w / h, y - cy
            a = 1.15 * s["vortex"] * np.exp(-(u * u + v * v) / 0.55)
            c, q = np.cos(a), np.sin(a)
            mx, my = cx + (c * u - q * v) * h / w, cy + q * u + c * v
        if s["tile"] > 0.02:
            k = 1 + 1.9 * min(s["tile"], 1.2)
            mx, my = mx * k, my * k
        dark = None
        if s["shatter"] > 0.02:
            if self.cells is None:
                rng = np.random.default_rng(5)
                seeds = np.stack([rng.uniform(-1, 1, 26), rng.uniform(-1, 1, 26)], 1).astype(np.float32)
                sx, sy = cv2.resize(x, (w // 2, h // 2)), cv2.resize(y, (w // 2, h // 2))
                d = np.stack([((sx - a) * w / h) ** 2 + (sy - b) ** 2 for a, b in seeds])
                two = np.sort(d, 0)[:2]
                near = d.argmin(0)
                self.cells = (near, seeds, cv2.resize(np.clip(1 - (np.sqrt(two[1]) - np.sqrt(two[0])) / 0.022, 0, 1).astype(np.float32), (w, h)))
            near, seeds, edge = self.cells
            away = seeds - np.float32([2 * s["at"][0] - 1, 2 * s["at"][1] - 1])
            away = away / (np.linalg.norm(away, axis=1, keepdims=True) + 0.25) * 0.085 * min(s["shatter"], 1.2)
            move = cv2.resize(away[near], (w, h), interpolation=cv2.INTER_NEAREST)
            mx, my = mx - move[..., 0], my - move[..., 1]
            dark = edge * min(1, 1.2 * s["shatter"])
        out = cv2.remap(out, ((mx + 1) * (w - 1) / 2).astype(np.float32), ((my + 1) * (h - 1) / 2).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return out if dark is None else cv2.blendLinear(out, np.full_like(out, 235), 1 - 0.7 * dark, 0.7 * dark)

    def tape(self, out, p):
        """A worn video tape: lines slip sideways, colours bleed, one band of noise."""
        w, h = self.w, self.h
        self.tick = getattr(self, "tick", 0) + 1
        rng = np.random.default_rng(self.tick)
        rows = cv2.GaussianBlur(rng.normal(0, 1, (h // 6 + 1, 1)).astype(np.float32), (1, 5), 0)
        slip = cv2.resize(rows, (1, h), interpolation=cv2.INTER_NEAREST)[:, 0] * 0.012 * w * p
        band = (self.tick * 0.037) % 1.0
        pull = np.exp(-((np.arange(h) / h - band) / 0.05) ** 2)
        x = np.arange(w, dtype=np.float32)[None] + (slip + pull * 0.05 * w * p)[:, None]
        y = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, 1)
        out = cv2.remap(out, x.astype(np.float32), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        lab = cv2.split(cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb))
        k = max(3, int(0.02 * w * p)) | 1
        out = cv2.cvtColor(cv2.merge([lab[0], cv2.blur(np.roll(lab[1], k // 3, 1), (k, 1)), cv2.blur(np.roll(lab[2], -(k // 3), 1), (k, 1))]), cv2.COLOR_YCrCb2BGR)
        noise = cv2.resize(rng.integers(0, 255, (h // 2, w // 6), np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        a = np.repeat((0.06 * p + 0.5 * p * pull.astype(np.float32))[:, None], w, 1).astype(np.float32)
        return cv2.blendLinear(cv2.merge([noise] * 3), np.ascontiguousarray(out), a, 1 - a)

    TONES = (((34, 12, 5), (176, 104, 66), (255, 248, 222)), ((20, 12, 26), (128, 118, 176), (226, 240, 255)), ((26, 4, 16), (238, 52, 214), (255, 200, 255)))      # night blue, old rose, purple ink

    def tint(self, out, which, a, stops):
        """The whole picture in the shades of one colour, lighter or darker by some stops."""
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        if stops > 0:                                       # a bright map needs less light to blow out
            mean = max(float(cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).mean()), 16.0)
            stops = min(stops, max(math.log2(168 / mean), 0.12))
        x = np.clip(np.arange(256) / 255 * 2.0 ** stops, 0, 1)
        x = np.clip(0.5 + (x - 0.5) * 1.12, 0, 1)
        lut = np.stack([np.interp(x, (0, 0.5, 1), [c[i] for c in self.TONES[which]]) for i in range(3)], 1).astype(np.uint8)[None]
        shade = cv2.LUT(cv2.merge([g, g, g]), lut)
        lit = cv2.LUT(out, (255 * x).astype(np.uint8))
        full = shade if which == 2 else cv2.addWeighted(shade, 0.56, lit, 0.44, 0)
        return full if a > 0.99 else cv2.addWeighted(full, a, out, 1 - a, 0)

    def stand(self, out, s):
        """The finished picture as an object: a card on black, or tipped in space."""
        w, h = self.w, self.h
        if s["card"]:
            k, x, y, rot, own = s["card"]
            if k > 0.999 and abs(y) < 1e-3 and abs(rot) < 0.02:
                return out
            m = cv2.getRotationMatrix2D((w / 2, h / 2), rot, k)
            m[:, 2] += (x * w, y * h)
            way = s["trail"]
            if way and max(abs(way[0][1] - way[-1][1]) + abs(way[0][0] - way[-1][0]) / 2, 0) > 0.004:
                gap = max(1, int(round(abs(way[0][1] - way[-1][1]) * w / (len(way) - 1))))
                if gap > 1:
                    out = cv2.blur(out, (int(gap / way[0][0]) | 1, 1), borderType=cv2.BORDER_REPLICATE)
                step = abs(way[0][0] - way[-1][0]) / way[0][0] / (len(way) - 1)
                out = rushed(out, 1.0, step) if step * w > 4 else out           # no double edges between two steps
                places = [np.float32([[size, 0, (1 - size) * w / 2 + across * w], [0, size, (1 - size) * h / 2]]) for size, across in way]
                done = gpu.mean(out, places, (w, h))
                if done is not None:
                    return done
                total = np.zeros((h, w, 3), np.float32)
                for m in places:
                    cv2.accumulate(cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), total)
                return cv2.convertScaleAbs(total, alpha=1 / len(way))
            if not own:
                return cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            small = cv2.resize(out, (w // 8, h // 8), interpolation=cv2.INTER_AREA)      # behind it: the same picture, closer, dark and out of focus
            e = int(h / 8 * 0.14)
            small = cv2.GaussianBlur(small[e:h // 8 - e, int(e * w / h):w // 8 - int(e * w / h)], (0, 0), h / 420)
            back = cv2.convertScaleAbs(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), alpha=0.36)
            cv2.warpAffine(out, m, (w, h), dst=back, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
            return back
        a, b = (math.radians(min(max(q, -24), 24)) for q in s["swing"])
        f, q = 1.7 * w, np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
        to = []
        for x, y in q:
            z = f + x * math.sin(a) + y * math.sin(b)
            to.append((x * math.cos(a) * f / z, y * math.cos(b) * f / z))
        to = np.float32(to)
        grow = max(1.0, (w / 2) / np.abs(to[:, 0]).min(), (h / 2) / np.abs(to[:, 1]).min())      # no edge comes into view
        m = cv2.getPerspectiveTransform(q + np.float32([w / 2, h / 2]), to * grow + np.float32([w / 2, h / 2]))
        return cv2.warpPerspective(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    COLOURS = (((255, 75, 120), (245, 190, 40), (250, 60, 105), (195, 30, 235)), ((110, 235, 255), (150, 240, 130), (205, 110, 245), (255, 130, 130)))      # the four corners: violet to cyan and pink, or the whole rainbow

    def omen(self, out, which, u, p):
        """Right before a hit the picture breaks: 0 violet negative, the game, green lines on black; 1 negative, grey, closer, wrong colours, a swirl, black.
        Every step keeps about the brightness of the picture before, so nothing flashes."""
        h, w = out.shape[:2]
        light = float(cv2.resize(out, (32, 18), interpolation=cv2.INTER_AREA).mean())

        def level(im, most=1.35):
            return cv2.convertScaleAbs(im, alpha=min(1.0, max(light, 40) * most / max(float(cv2.resize(im, (32, 18), interpolation=cv2.INTER_AREA).mean()), 1)))

        def lined(im, dark=0.45):
            row = max(h // 180, 2)
            im = im.copy()
            for k in range(row):
                im[k::2 * row] = cv2.convertScaleAbs(im[k::2 * row], alpha=dark)
            return im
        grey = lambda: cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        tinted = lambda g, c: cv2.merge([cv2.convertScaleAbs(g, alpha=x) for x in c])
        if which == 0:
            if u < 0.2:
                return level(lined(tinted(255 - grey(), (1.0, 0.82, 0.95))), 1.5)
            if u < 0.62:
                return out
            g = grey()
            edge = cv2.convertScaleAbs(cv2.morphologyEx(cv2.GaussianBlur(g, (0, 0), h / 540), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), alpha=3.2)
            return lined(tinted(cv2.add(edge, cv2.convertScaleAbs(g, alpha=0.3)), (0.25, 0.8 * p, 0.2)), 0.15)
        if u < 0.14:
            return level(lined(tinted(255 - grey(), (1.0, 0.72, 0.9))))
        if u < 0.28:
            return level(lined(tinted(grey(), (1.0, 1.0, 1.0)), 0.6))
        if u < 0.4:
            return level(tinted(255 - grey(), (1.0, 1.0, 1.0)))
        if u < 0.56:
            return cv2.warpAffine(out, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.25), (w, h), flags=cv2.INTER_LINEAR)
        if u < 0.68:                                        # the bright half of every colour turns over
            x = np.arange(256, dtype=float)
            y = np.clip(np.where(x < 110, 2.1 * x, 2.1 * (220 - x)), 0, 255).astype(np.uint8)
            b, g, r = cv2.split(out)
            return level(cv2.merge([cv2.LUT(r, y), cv2.LUT(g, y), 255 - b]))
        if u < 0.86:                                        # everything turns around the middle
            turn, (y, x) = 2.6 * (u - 0.6) / 0.26, np.mgrid[0:h, 0:w].astype(np.float32)
            x, y = (x - w / 2) / h, (y - h / 2) / h
            a = turn * np.exp(-(x * x + y * y) / 0.16)
            c, s = np.cos(a), np.sin(a)
            im = cv2.remap(out, ((x * c - y * s) * h + w / 2).astype(np.float32), ((x * s + y * c) * h + h / 2).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            return level(lined(tinted(255 - cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (1.0, 0.62, 0.5)), 0.1))
        return cv2.convertScaleAbs(out, alpha=max(0.0, 0.5 * (1 - (u - 0.86) / 0.14)))

    def prism(self, out, a, u, which):
        """Colours that run across the picture. They take the light and shade of the picture, so the fight can still be read."""
        y, x = np.mgrid[0:1:36j, 0:1:64j].astype(np.float32)[..., None]
        x = np.clip(x + 0.16 * (u - 0.4), 0, 1)
        tl, tr, bl, br = np.float32(self.COLOURS[which])
        col = cv2.resize(np.clip((tl * (1 - x) + tr * x) * (1 - y) + (bl * (1 - x) + br * x) * y, 0, 255).astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        g = cv2.LUT(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), (np.clip(92 + 1.15 * np.arange(256), 0, 330) * 235 / 330).astype(np.uint8))
        full = cv2.multiply(col, cv2.merge([g, g, g]), scale=1 / 163)
        return cv2.addWeighted(full, a, out, 1 - a, 0)

    def leak(self, out, a, u):
        """Coloured light as if it fell into the lens: three soft spots that drift and add to the picture."""
        y, x = np.mgrid[0:36, 0:64].astype(np.float32)
        glow = np.zeros((36, 64, 3), np.float32)
        for cx, cy, r, c in ((4 + 24 * u, 32 - 8 * u, 12, (255, 90, 225)), (62 - 20 * u, 6 + 8 * u, 12, (255, 200, 60)), (36 + 22 * u, 34 - 6 * u, 10, (80, 205, 255))):
            glow += np.exp(-((x - cx) ** 2 + (1.3 * (y - cy)) ** 2) / (2 * r * r))[..., None] * np.float32(c)
        light = cv2.resize(np.clip(glow * a, 0, 225).astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        return cv2.bitwise_not(cv2.multiply(cv2.bitwise_not(out), cv2.bitwise_not(light), scale=1 / 255))

    def expose(self, out, stops, contrast, levels):
        """Exposure like a camera: highlights roll off instead of clipping. Weaker where the scene is bright already."""
        if stops > 0:
            stops *= min(max(1.25 - levels[2] / 160, 0.3), 1.0)
        key = (round(stops, 2), round(contrast, 2))
        if key not in self.curves:
            if len(self.curves) > 400:
                self.curves.clear()
            x = np.arange(256) / 255 * 2.0 ** key[0]
            x = np.where(x > 0.72, 0.72 + 0.24 * (1 - np.exp(-(x - 0.72) / 0.3)), x) if key[0] > 0 else x
            mid = min(max(levels[2] / 255, 0.16), 0.5)
            x = np.clip(mid + (x - mid) * (1 + key[1]), 0.35 * x, 0.99)          # shadows get deeper, never empty
            self.curves[key] = np.round(255 * x).astype(np.uint8)
        return cv2.LUT(out, self.curves[key])

    def impact_frame(self, out, kind, p, style):
        """A single graphic picture, like a drawn frame: ink on paper, or its negative. Neither is allowed to be a white flash."""
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        small = cv2.GaussianBlur(cv2.resize(g, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA), (0, 0), 1.2)
        near = cv2.resize(cv2.GaussianBlur(small, (0, 0), self.h / 90), (self.w, self.h))
        g = cv2.resize(small, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        d = cv2.addWeighted(g, 5.0, near, -5.0, 128)        # brighter or darker than its surroundings: works on dark and bright maps
        d = cv2.LUT(d, (255 / (1 + np.exp(-(np.arange(256) - 128) / 14))).astype(np.uint8))
        lit = cv2.LUT(g, np.clip((np.arange(256) - 90) * 2.0, 0, 255).astype(np.uint8))
        d = cv2.max(cv2.convertScaleAbs(d, alpha=0.62), lit)
        d = 255 - d if kind == "negative" else d
        d = cv2.convertScaleAbs(d, alpha=min(1.0, 112 / max(float(cv2.mean(d)[0]), 1)))
        tint = rgb(style["spark"])
        new = cv2.merge([cv2.convertScaleAbs(d, alpha=0.35 + 0.65 * tint[j]) for j in (2, 1, 0)])
        return cv2.addWeighted(out, 1 - 0.92 * p, new, 0.92 * p, 0)

    def edges(self, out):
        """Outlines of the picture as a soft glow, at one fixed size: equally bright lines at 720p and 4K."""
        size = (round(300 * self.w / self.h), 300)
        small = cv2.GaussianBlur(cv2.resize(out, size, interpolation=cv2.INTER_AREA), (0, 0), 0.5)
        edge = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(2)
        edge = cv2.LUT(edge, (255 * np.clip((np.arange(256) - 16) / 70, 0, 1) ** 0.9).astype(np.uint8))
        return cv2.addWeighted(edge, 0.8, cv2.GaussianBlur(edge, (0, 0), 4), 0.9, 0)

    def fall(self, s, size):
        """Distance from the hit on a small grid, in picture heights."""
        cx, cy = self.where(s)
        xx, yy = np.meshgrid(np.linspace(0, self.w, size[0], dtype=np.float32), np.linspace(0, self.h, size[1], dtype=np.float32))
        return np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / self.h

    def trace(self, out, s, style):
        """Light on the outlines around the hit. The picture itself stays as it is."""
        halo = self.edges(out)
        d = self.fall(s, halo.shape[1::-1])
        halo = np.clip(halo * (0.18 + 0.82 * np.exp(-(d / 0.36) ** 2)) * s["rim"], 0, 255).astype(np.uint8)
        halo = cv2.resize(halo, (self.w, self.h))
        if self.wide:
            box = (slice(self.hy0, None), slice(self.hx0, self.hx1))
            halo[box] = (halo[box] * (1 - self.hud)).astype(np.uint8)
        tint = rgb(style["light"])
        return cv2.add(out, cv2.merge([cv2.convertScaleAbs(halo, alpha=0.62 * tint[j]) for j in (2, 1, 0)]))

    def close_in(self, out, u, x, y, tall=0.25, form=None):
        """The light closes on the enemy until only they are left. With a clean outline (form, in pixels) they come apart in three. u: 0 to 1."""
        w, h = self.w, self.h
        gy, gx = np.mgrid[0:h:8, 0:w:8].astype(np.float32)
        x, y = x * w, y * h
        d = np.hypot(gx - x, gy - y) / h
        part, big = min(u / 0.25, 1), min(max(tall / 0.45, 0.6), 1.5)       # tall: height of the enemy
        if form is not None and len(form) > 2:              # only the enemy comes apart; blocks, crosshair and hotbar stay as they are
            solid = np.zeros((h, w), np.uint8)
            cv2.fillPoly(solid, [np.round(form).astype(np.int32)], 255, cv2.LINE_AA)
            solid = cv2.GaussianBlur(solid, (0, 0), max(h / 450, 0.6)).astype(np.float32) / 255
            one, step = out, (0.02 + 0.065 * part) * w
            for side in (-1, 1):
                m = np.float32([[1, 0, side * step], [0, 1, 0]])
                a = cv2.warpAffine(solid, m, (w, h)) * min(2 * part, 1)
                out = cv2.blendLinear(cv2.warpAffine(one, m, (w, h)), out, a, 1 - a)
            out = cv2.blendLinear(one, out, solid, 1 - solid)
        reach = 1.75 * (1 - u) ** 0.9 + 0.16 + 0.1 * big
        light = cv2.resize(np.clip((reach - d) / (0.25 + 0.35 * reach), 0, 1).astype(np.float32), (w, h))
        return cv2.multiply(out, cv2.merge([light] * 3), dtype=cv2.CV_8U)

    def spotlight(self, out, s):
        """Everything around the hit steps back."""
        d = self.fall(s, (self.w // 16, self.h // 16))
        k = 255 * (1 - min(0.6 * s["spot"], 0.7) * (1 - np.exp(-(d / 0.42) ** 2.2)))
        k = cv2.resize(k.astype(np.float32), (self.w, self.h)).astype(np.uint8)
        return cv2.multiply(out, cv2.merge([k, k, k]), scale=1 / 255)

    def colour(self, out, style, table):
        original = style.get("paint", 1.0) < 0.02 and not any(style.get("own") or ())      # original colours: only your own settings count
        out = gpu.host(out)
        if not original:
            out = tone(out, table)
        if abs(style["sat"] - 1) > 0.015 and style["look"] not in ("noir", "manga"):
            k, lum = style["sat"], (0.0722, 0.7152, 0.2126)
            out = cv2.transform(out, np.float32([[(1 - k) * lum[j] + (k if i == j else 0) for j in range(3)] for i in range(3)]))
        a = style["sharpen"] * 0.35
        if a > 0.012:
            out = cv2.filter2D(out, -1, np.float32([[0, -a, 0], [-a, 1 + 4 * a, -a], [0, -a, 0]]))
        return out

    def look(self, out, style, levels, index):
        kind, amount = style["look"], style["look_amount"]
        if kind in ("none", "glitch") or amount < 0.03:
            return out
        if kind in ("noir", "manga"):
            b, g, r = cv2.split(out)
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            pink = cv2.inRange(cv2.subtract(cv2.min(b, r), g), 26, 255)
            pink &= cv2.inRange(r, 100, 255) & cv2.bitwise_not(cv2.inRange(cv2.subtract(b, r), 52, 255))
            if kind == "manga":
                p1, p99 = levels[0], max(levels[1], levels[0] + 60)
                g2 = cv2.LUT(gray, np.clip((np.arange(256) - p1) / (p99 - p1) * 235 + 10, 0, 255).astype(np.uint8))
                flat = cv2.LUT(g2, (np.floor(np.arange(256) / 52) * 52 + 24).clip(0, 250).astype(np.uint8))   # five flat tones
                mid = cv2.inRange(g2, 62, 150)              # dots shade the middle tones only
                dark = cv2.compare(self.dots, 150, cv2.CMP_GT)
                shade = cv2.convertScaleAbs(flat, alpha=0.66)
                gray = cv2.copyTo(shade, cv2.bitwise_and(mid, dark), flat)
                small = cv2.GaussianBlur(g2, (0, 0), self.h / 700)
                edge = cv2.subtract(cv2.GaussianBlur(small, (0, 0), self.h / 300), small)
                gray = cv2.subtract(gray, cv2.convertScaleAbs(edge, alpha=9))   # ink on the dark side of every edge
            flat = cv2.merge([gray, gray, gray])
            new = cv2.copyTo(out, pink, flat)
        elif kind == "neon":                                # rich colour, bright parts shine into their surroundings
            small = cv2.resize(out, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA)
            lit = cv2.LUT(small, np.clip((np.arange(256) - 105) * 1.5, 0, 255).astype(np.uint8))
            wide = cv2.addWeighted(cv2.GaussianBlur(lit, (0, 0), self.h / 150), 0.30, cv2.GaussianBlur(lit, (0, 0), self.h / 45), 0.22, 0)
            new = cv2.addWeighted(out, 0.97, cv2.resize(wide, (self.w, self.h)), 1.0, 0)
        elif kind == "dream":
            small = cv2.GaussianBlur(cv2.resize(out, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA), (0, 0), self.h / 130)
            soft = cv2.resize(small, (self.w, self.h))
            new = cv2.addWeighted(out, 0.68, cv2.max(out, soft), 0.32, 0)
        elif kind == "duotone":
            lum = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            a, b = rgb(style["shadow"]), rgb(style["light"])
            t = np.stack([np.round(255 * (a[j] + (b[j] - a[j]) * np.arange(256) / 255)) for j in (2, 1, 0)], 1).astype(np.uint8)
            new = cv2.LUT(cv2.merge([lum, lum, lum]), t.reshape(256, 1, 3))
        else:                                               # vhs
            y, cr, cb = cv2.split(cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb))
            shift = max(2, self.w // 480)
            c = [np.roll(cv2.resize(cv2.resize(q, (self.w // 8, self.h // 2), interpolation=cv2.INTER_AREA), (self.w, self.h)), shift, 1)
                 for q in (cr, cb)]
            y = cv2.blur(y, (max(3, self.w // 640) | 1, 1))
            new = cv2.cvtColor(cv2.merge([y, *c]), cv2.COLOR_YCrCb2BGR)
            new = cv2.multiply(new, self.lines, scale=1 / 255)
            rng = np.random.default_rng(index // 2)
            for _ in range(2):                              # tracking errors
                p, n = int(rng.integers(0, self.h - 20)), int(rng.integers(3, max(4, self.h // 60)))
                new[p:p + n] = np.roll(new[p:p + n], int(rng.integers(-self.w // 80, self.w // 80)), 1)
        return new if amount > 0.97 else cv2.addWeighted(new, amount, out, 1 - amount, 0)

    def tear(self, out, amount, index):
        rng = np.random.default_rng(index // 2)
        new = out.copy()
        for _ in range(int(3 + 6 * amount)):
            p, n = int(rng.integers(0, int(self.h * 0.85))), int(rng.integers(self.h // 90, self.h // 14))
            d = int(rng.normal(0, 0.035 * amount) * self.w)
            new[p:p + n] = np.roll(out[p:p + n], d, 1)
        return new

    def box(self, out, img):
        """Whole picture over a blurred, darkened copy of itself (vertical 'fit' framing)."""
        k = max(self.w / self.sw, self.h / self.sh)
        small = (self.w // 8, self.h // 8)
        bg = cv2.GaussianBlur(cv2.warpAffine(img, self.matrix(1.1, 0, 0, 0, k) / 8, small, borderMode=cv2.BORDER_REFLECT_101), (0, 0), 5)
        bg = cv2.resize(cv2.convertScaleAbs(bg, alpha=0.45), (self.w, self.h))
        ih, iw = int(self.sh * self.base), int(self.sw * self.base)
        y, x = (self.h - ih) // 2, (self.w - iw) // 2
        bg[y:y + ih, x:x + iw] = out[y:y + ih, x:x + iw]
        return bg


class Shutter:
    """Motion blur of an open shutter, made from the movement between two real frames. No frame is held, mixed or invented."""

    def __init__(self, amount, dt):
        self.k = amount * min((1 / 60) / dt, 2.2)           # the same streak whether the recording has 60 or 120 frames
        self.flow, self.prev = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST), None
        self.steady = blur.Steady()

    def movement(self, img):
        """Where every part of the picture came from, on a small grid, or None."""
        h, w = img.shape[:2]
        size = (320, max(32, round(320 * h / w / 2) * 2))
        g = cv2.resize(cv2.cvtColor(cv2.resize(img, (size[0] * 2, size[1] * 2), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
        old, self.prev = self.prev, g
        if old is None or self.k < 0.02:
            return None
        change = cv2.absdiff(g, old)
        if change.mean() < 0.05:
            return self.steady.again()
        if change.mean() < 1.0:                             # nearly still
            return self.steady.still()
        f = self.flow.calc(g, old, None)
        yy, xx = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
        back = cv2.remap(old, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if cv2.absdiff(g, back).mean() > 0.75 * change.mean():      # a menu or a jump, not a movement
            return self.steady.cut()
        f = cv2.GaussianBlur(f, (0, 0), 3) * (w / size[0]) * self.k
        far = np.sqrt((f ** 2).sum(2, keepdims=True))
        return self.steady.moving(f * np.minimum(1, 0.055 * w / np.maximum(far, 1e-3)), float(np.clip((np.percentile(far, 80) - 2.0) / 2.0, 0, 1)))

    def step(self, img):
        f = self.movement(img)
        if f is None:
            return img
        h, w = img.shape[:2]
        a, b, q = w // 2, h // 2, 8                         # streaks need no fine detail: half size, with coarse maps, for the moving parts only
        gx, gy = np.meshgrid(np.linspace(0, a - 1, w // q, dtype=np.float32), np.linspace(0, b - 1, h // q, dtype=np.float32))
        f = cv2.resize(f, (w // q, h // q)) / 2
        out = cv2.resize(img, (a, b), interpolation=cv2.INTER_AREA)
        for part in (0.5, 0.25, 0.125):                     # each pass doubles the number of samples
            mx, my = cv2.resize(gx + f[..., 0] * part, (a, b)), cv2.resize(gy + f[..., 1] * part, (a, b))
            out = cv2.addWeighted(out, 0.5, cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0.5, 0)
        k = cv2.resize(np.clip((np.sqrt((f ** 2).sum(2)) * 2 - 2.0) / 3.0, 0, 1), (w, h))
        out = cv2.blendLinear(cv2.resize(out, (w, h)), np.ascontiguousarray(img), k, 1 - k)
        x0, x1, y0 = int(0.335 * w), int(0.665 * w), int(0.865 * h)
        out[y0:, x0:x1] = img[y0:, x0:x1]                   # hearts and hotbar do not move
        return out


# How large the enemy is while the camera pulls back, against the size at the end: (share of the time, size). Measured in a good edit.
PULL = ((0.03, 3.6), (0.05, 3.1), (0.094, 2.1), (0.156, 1.7), (0.28, 1.3), (0.41, 1.16), (0.57, 1.06), (1.0, 1.0))


def rushed(img, zoom, much):
    """The picture closer by zoom, smeared out from the middle by much: how it looks while the camera shoots forwards or back."""
    h, w = img.shape[:2]
    n = 1 if much < 0.004 else 5 if much < 0.05 else 9
    places = [np.float32([[z, 0, w / 2 * (1 - z)], [0, z, h / 2 * (1 - z)]]) for z in (zoom * (1 + much * i / max(n - 1, 1)) for i in range(n))]
    done = gpu.mean(img, places, (w, h)) if zoom >= 1 else None      # never further away than full size, so nothing beside it is seen
    if done is not None:
        return done
    total = np.zeros((h, w, 3), np.float32)
    for m in places:
        cv2.accumulate(cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), total)
    return cv2.convertScaleAbs(total, alpha=1 / n)


def portal(old, new, mask, u, step=0.0, around=None):
    """Out of the player: the clip before fills the screen, the camera shoots back out of the enemy and glides on slowly.
    The clip before keeps its full size, only the outline moves over it. At the end the enemy slides up into the outline.
    `new` stands still meanwhile. around: colour (Lab) next to the enemy. Grey in front of grey: the surroundings step back a little."""
    h, w = new.shape[:2]
    run = ease(u / 0.08) * (1 - ease((u - 0.08) / 0.12))    # a run-up: the clip before rushes forwards, then the camera shoots back out
    if run > 0.02:
        old = rushed(old, 1 + 0.3 * run, 0.16 * run)
    speedy = 0.10 * (1 - ease((u - 0.14) / 0.28))
    dim = 0.0
    if around is not None:
        c = cv2.cvtColor(cv2.resize(old[h // 5:4 * h // 5, w // 4:3 * w // 4], (16, 9), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32).mean(0)
        dim = 0.24 * (1 - ease((float(np.linalg.norm(c - around)) - 15) / 45))
        if dim > 0.03:                                      # the colours inside get stronger instead
            rich = 1 + 2.5 * dim * ease(u / 0.14)
            old = cv2.transform(old, (1 + 0.9 * dim * ease(u / 0.14)) * (rich * np.eye(3) + (1 - rich) * np.float64([[0.114, 0.587, 0.299]] * 3)))
    bx, by, bw, bh = cv2.boundingRect(mask)
    sx, sy = w / mask.shape[1], h / mask.shape[0]
    deep = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ay, ax = np.unravel_index(int(deep.argmax()), deep.shape)
    ax, ay, room = (ax + 0.5) * sx, (ay + 0.5) * sy, max(float(deep.max()) * sy, 2.0)
    bx, by, bw, bh = bx * sx, by * sy, max(bw * sx, 8), max(bh * sy, 8)
    close = min(max(0.47 * h / bh, 1.0), 1.9)                                  # somebody further away is shown larger first
    top = min(max(0.56 * math.hypot(w, h) / room, 2.0), 40.0)                  # so close that the outline lies outside the screen
    when, size = [0.01] + [a for a, _ in PULL], [math.log(max(top / close, 4.0))] + [math.log(z) for _, z in PULL]

    def place(u):
        u = max(u - 0.07, 0) / 0.93                         # the run-up comes first
        z = math.exp(float(np.interp(u, when, size))) * close      # it stays this close: the light of the hit at the end hides the step back
        go = ease(u / 0.12)                                 # from the middle of the body to the middle of the whole figure
        px, py = ax + (bx + bw / 2 - ax) * go, ay + (by + bh / 2 - ay) * go
        mx, my = w / 2 - z * px, 0.52 * h - z * py
        return z, min(max(mx, w - z * w), 0), min(max(my, h - z * h), 0)       # never past the edge of the picture

    def picture(u):
        z, mx, my = place(u)
        put = np.float32([[z, 0, mx], [0, z, my]])
        on = np.float32([[z * sx, 0, mx], [0, z * sy, my]])
        out = cv2.warpAffine(empty, put, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = rushed(out, 1.0, speedy) if speedy > 0.004 else out
        a = cv2.warpAffine(soft, on, (w, h), flags=cv2.INTER_LINEAR)
        clean = out
        if hold > 0:
            bright = 0.28 * ease(u / 0.1) * (1 - ease((u - 0.5) / 0.25))
            if dark and bright * 90 >= 1:
                out = cv2.add(out, cv2.merge([(cv2.warpAffine(lines, on, (w, h), flags=cv2.INTER_LINEAR) * (bright * 90)).astype(np.uint8)] * 3))
            out = cv2.blendLinear(old, out, a * hold, 1 - a * hold)
            if dim > 0.05:
                out = cv2.add(out, cv2.merge([(np.clip(1 - np.abs(a - 0.5) * 2, 0, 1) * 200 * dim * hold).astype(np.uint8)] * 3))
        if u > 0.7 and hold > 0:                                         # the enemy comes up from below, blurred by the speed
            e = 1 - (1 - min((u - 0.7) / 0.24, 1)) ** 3
            down = 1.05 * bh * z * (1 - e)
            move = np.float32([[1, 0, 0], [0, 1, down]])
            body = cv2.multiply(clean, cv2.merge([a] * 3), dtype=cv2.CV_32F)
            body, b = cv2.warpAffine(body, move, (w, h)), cv2.warpAffine(a, move, (w, h))
            n = int(down * 0.3) | 1
            if n > 2:
                body, b = cv2.blur(body, (1, n)), cv2.blur(b, (1, n))
            out = np.clip(out * (1 - b[..., None]) + body + 0.5, 0, 255).astype(np.uint8)
        return out

    empty = new
    if speedy > 0.004:                                      # the place without the enemy: their colours must not smear out of the outline
        sw, sh = max(w // 4, 16), max(h // 4, 16)
        gone = cv2.dilate(cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8))
        filled = cv2.resize(cv2.inpaint(cv2.resize(new, (sw, sh), interpolation=cv2.INTER_AREA), (gone > 0).astype(np.uint8), 4, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_LINEAR)
        g = np.clip(cv2.resize((gone > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) * 1.5, 0, 1)
        empty = cv2.blendLinear(filled, new, g, 1 - g)
    hold = 1 - ease((u - 0.92) / 0.08)
    form = mask.astype(np.float32)
    soft = np.clip((cv2.GaussianBlur(form, (0, 0), 1.2) - 0.25) / 0.5, 0, 1)
    far = cv2.distanceTransform(1 - (mask > 0).astype(np.uint8), cv2.DIST_L2, 5) / mask.shape[0]
    thin, dark = 0.002, around is not None and around[0] < 120
    lines = np.maximum(np.clip(1 - np.abs(far - 0.018) / thin, 0, 1), 0.7 * np.clip(1 - np.abs(far - 0.045) / thin, 0, 1)).astype(np.float32)
    speed = place(max(u - step, 0))[0] / place(u)[0]
    n = 1 if speed < 1.03 else 3 if speed < 1.12 else 6
    if n == 1:
        return picture(u)
    total = np.zeros((h, w, 3), np.float32)
    for i in range(n):
        cv2.accumulate(picture(max(u - 0.7 * step * i / n, 0)), total)
    return (total / n).astype(np.uint8)


def stacked(t, grow):
    """((size, height) of a clip that slid in t seconds ago, the same of the one it pushed away). Measured on three slides of one edit.
    It shoots up from below and stops as a small picture that plays on. From `grow` on it fills the screen."""
    quick, slow = math.exp(-max(t, 0) / 0.035), math.exp(-max(t, 0) / 0.14)
    new, y = SWIPE[1] + 0.65 * math.exp(-max(t, 0) / 0.04) + 0.155 * math.exp(-max(t, 0) / 0.19), 0.6 * quick + 0.37 * slow
    old, far = min(1, 0.5 + 0.3 * quick + 0.37 * slow), -0.6 * (1 - math.exp(-max(t - 0.03, 0) / 0.08))
    left = math.exp(-max(t - grow, 0) / 0.07) * (1 - ease((t - grow - 0.2) / 0.1))
    return (1 - (1 - new) * left, y * left), (old, far)


def aim(mask, u):
    """The camera goes in on the enemy while the closing picture still moves, u from 0 to 1: at the end their feet are just below its edge."""
    h, w = mask.shape[:2]
    bx, by, bw, bh = cv2.boundingRect((mask > 0.5).astype(np.uint8))
    if bh < 8:
        return np.float32([[1, 0, 0], [0, 1, 0]])
    feet = by + bh
    z = min(max(0.8 * h / bh, 1.09 * h / feet, 1.12), 2.6)
    x, y = min(max(w / 2 - z * (bx + bw / 2), w - z * w), 0), min(max(1.09 * h - z * feet, h - z * h), 0)
    q = ease(u)
    k = z ** q                                              # as fast at the end as at the start, and never past the edge of the picture
    far = (k - 1) / (z - 1)
    return np.float32([[k, 0, far * x], [0, k, far * y]])


def in_front(pic, mask, goal, u, v):
    """The closing picture: u seconds after it froze it has stepped back on black, and the enemy stands in front of it with their feet over its edge.
    v: seconds since both leave, the picture to the left and the enemy to the right. mask: the outline in the size of pic, goal: see aim."""
    h, w = pic.shape[:2]
    k = 1 - 0.31 * ease(u / 0.1) if u < 0.1 else 0.54 + 0.15 * math.exp(-(u - 0.1) / 0.17)
    go = lambda q: 1.25 * (1 - math.exp(-(max(q, 0) / 0.26) ** 1.3))
    x, speed = go(v), int((go(v) - go(v - 1 / 60)) * w * 0.7)

    def put(size, aside):
        """Where a picture of this size lies, as a matrix from the recording to the screen."""
        m = np.vstack([goal, [0, 0, 1]])
        return np.float32((np.float64([[size, 0, (1 - size) * w / 2 + aside * w], [0, size, (1 - size) * h / 2]]) @ m))
    m = put(k, -x)
    out = cv2.warpAffine(pic, m, (w, h), flags=cv2.INTER_AREA if m[0, 0] < 0.6 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    l, r, a, b = (1 - k) * w / 2 - x * w, (1 + k) * w / 2 - x * w, (1 - k) * h / 2, (1 + k) * h / 2
    l, r, a, b = max(int(round(l)), 0), max(int(round(r)), 0), int(round(a)), int(round(b))
    out[:a], out[b:], out[:, :l], out[:, r:] = 0, 0, 0, 0
    if speed > 2:
        out = cv2.blur(out, (speed | 1, 1), borderType=cv2.BORDER_CONSTANT)
    if x > 1.2:
        return out
    m = put(k * (1 + 0.03 * ease(u / 0.5)), x)              # a little closer than the picture: it stands in front of it
    a = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_LINEAR)
    who = cv2.warpAffine(pic, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if speed > 2:
        a, who = cv2.blur(a, (speed | 1, 1), borderType=cv2.BORDER_CONSTANT), cv2.blur(who, (speed | 1, 1))
    return cv2.blendLinear(who, out, a, 1 - a)


def slid(t, enters, grow, stays=True):
    """(size, height) of every picture t seconds into sliding clips, None while it cannot be seen. The first one is the clip before."""
    out = []
    for j in range(len(enters) + 1):
        if j and t < enters[j - 1]:
            out.append(None)
            continue
        k, y = stacked(t - enters[j - 1], grow - enters[j - 1])[0] if j else (1.0, 0.0)
        for n, e in enumerate(enters[j:]):
            if t < e:
                break
            away = stacked(t - e, 9)[1]
            if j == 0 and n == 0:
                k, y = away[0], away[1] if stays else 1.5 * away[1]
            else:                                           # a small one leaves the screen completely
                k, y = k * (0.69 + 0.31 * math.exp(-(t - e) / 0.1)) if n == 0 else k, y - 0.85 * (1 - math.exp(-max(t - e - 0.03, 0) / 0.13))
        out.append((k, y) if abs(y) < 0.5 + k / 2 else None)
    return out


def visible(enters, t, grow, stays=True):
    """Which pictures of sliding clips can be seen at all. The others need not be drawn."""
    return [bool(a or b) for a, b in zip(slid(t, enters, grow, stays), slid(t - 0.022, enters, grow, stays))]


def stack(ims, enters, t, grow, stays=True):
    """Small pictures on black: each one slides in from below, stops and plays, and is pushed away by the next. The last one grows to the whole screen.
    A picture that cannot be seen may be None."""
    h, w = next(im for im in ims if im is not None).shape[:2]
    steps = [slid(t - 0.022 * i / 11, enters, grow, stays) for i in range(12)]
    fast = max([abs(a[1] - b[1]) + abs(a[0] - b[0]) / 2 for a, b in zip(steps[0], steps[-1]) if a and b] + [1.0 * any((a is None) != (b is None) for a, b in zip(steps[0], steps[-1]))])
    steps = steps if fast > 0.004 else steps[:1]
    soft = []
    for im, a, b in zip(ims, steps[0], steps[-1]):
        gap = int(round(abs(a[1] - b[1]) * h / 11 / a[0])) | 1 if a and b else 1
        soft.append(cv2.blur(im, (1, gap), borderType=cv2.BORDER_REPLICATE) if gap > 2 and im is not None else im)
    done = gpu.layers(soft, steps, (w, h)) if len(steps) > 1 else None
    if done is not None:
        return done
    total = np.zeros((h, w, 3), np.float32)
    for places in steps:
        out = np.zeros((h, w, 3), np.uint8)
        for im, at in zip(soft, places):
            if at and im is not None:
                k, y = at
                cv2.warpAffine(im, np.float32([[k, 0, (1 - k) * w / 2], [0, k, (1 - k) * h / 2 + y * h]]), (w, h), dst=out, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        cv2.accumulate(out, total)
    return cv2.convertScaleAbs(total, alpha=1 / len(steps))


def crackle(rng, n, low=3, rough=0.95):
    """A closed jagged line like lightning: n offsets around 0, most of them small and a few that shoot out."""
    f = np.arange(n // 2 + 1)
    wave = np.where(f >= low, np.maximum(f, 1.0) ** -rough, 0) * np.exp(2j * np.pi * rng.random(n // 2 + 1))
    line = np.fft.irfft(wave, n)
    line /= line.std() + 1e-9
    return np.sign(line) * np.abs(line) ** 1.45


def ring(old, new, u, span):
    """An electric ring opens in the middle of the old clip with a glitch, the next one is seen in it, then the camera flies through."""
    h, w = old.shape[:2]
    sec, q = u * span, ease((u - 0.5) / 0.5)
    fly = max((u - 0.48) / 0.52, 0)
    z = (1 + 0.06 * min(u / 0.48, 1)) * math.exp(math.log(11) * fly ** 1.9)      # it waits, comes slowly and then rushes through
    rx, ry = 0.063 * w * z * (1 + 0.15 * fly), 0.275 * h * z
    far = min(1.04 + 0.04 * u + 0.07 * (z - 1), 1.6)        # the old place comes closer too, blurred and darker and darker
    back = rushed(old, far, 0.05 + 0.05 * fly)
    yy, xx = np.mgrid[-1:1:36j, -1:1:64j].astype(np.float32)
    shade = cv2.resize(np.clip(0.97 - (0.3 + 0.45 * fly) * ease(u / 0.5) * (xx * xx + 0.7 * yy * yy), 0.05, 1) * (1 - 0.14 * ease(u / 0.3) - 0.5 * ease(fly / 0.75)), (w, h), interpolation=cv2.INTER_LINEAR)
    k = min(max(0.62, 0.62 * z), 1.0)                       # the next clip is a window first and full size when the ring has passed
    inner = new if k > 0.995 else cv2.warpAffine(new, np.float32([[k, 0, (1 - k) * w / 2], [0, k, (1 - k) * h / 2]]), (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    Y, X = np.mgrid[0:h // 2, 0:w // 2].astype(np.float32) * 2
    r = np.sqrt(((X - w / 2) / rx) ** 2 + ((Y - h / 2) / ry) ** 2)
    a = cv2.resize(np.maximum(np.clip((1 - r) * 14 + 0.5, 0, 1), ease((u - 0.93) / 0.07)), (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.blendLinear(np.ascontiguousarray(inner), cv2.multiply(back, cv2.merge([shade] * 3), dtype=cv2.CV_8U), a, 1 - a)
    rng = np.random.default_rng(int(sec * 24) + 5)          # the current jumps 24 times a second
    light, n = np.zeros((h // 2, w // 2), np.uint8), 420
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cos, sin, thick = np.cos(t), np.sin(t), h / 540 * min(z, 6) ** 0.55
    for strand in range(4):                                 # one clean thin oval, and lightning that jumps around it
        off = crackle(rng, n) * (0.0, 0.035, 0.06, 0.042)[strand] * 0.063 * w / 2 * 1.5 * min(z, 7) ** 0.75
        along = crackle(rng, n) * (0.0, 0.03, 0.06, 0.05)[strand] * 0.063 * w / 2 * 1.5 * min(z, 7) ** 0.75
        edge = np.stack([w / 4 + rx / 2 * cos + off * cos - along * sin, h / 4 + ry / 2 * sin + off * sin + along * cos], 1)
        cv2.polylines(light, [np.round(np.clip(edge, -4000, 4000) * 8).astype(np.int32)], True, (225, 255, 255, 205)[strand], max(1, int(round(thick * (0.9, 1.1, 1.0, 0.8)[strand]))), cv2.LINE_AA, 3)
    fixed = np.random.default_rng(11)
    sparks = np.zeros((h // 2, w // 2), np.uint8)
    for _ in range(34):
        x0, y0, vx, vy, born = fixed.random() * w / 2, fixed.random() * h / 2, fixed.normal(0, 0.10) * w / 2, -fixed.uniform(0.02, 0.16) * h / 2, fixed.random()
        g = min(max(np.sin(np.pi * ((sec * 0.9 + born) % 1)), 0), 1) * ease(u / 0.25) * (1 - q)
        x1, y1 = x0 + vx * sec * 2, y0 + vy * sec * 2
        if g > 0.05:
            cv2.line(sparks, (int(x1), int(y1)), (int(x1 + vx * 0.10), int(y1 + vy * 0.14)), int(255 * g), max(1, h // 540), cv2.LINE_AA)
    show = ease(u / 0.06) * (1 - ease((u - 0.9) / 0.1))
    near = cv2.GaussianBlur(light, (0, 0), h / 260 * min(z, 4) ** 0.5)
    wide = cv2.resize(cv2.GaussianBlur(cv2.resize(light, (w // 8, h // 8), interpolation=cv2.INTER_AREA), (0, 0), h / 200 * min(z, 5) ** 0.6), (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
    smoke = cv2.resize(rng.random((9, 16), np.float32), (w // 2, h // 2), interpolation=cv2.INTER_CUBIC) * 1.5 + 0.25      # violet light, in clouds and not even all around
    glow = near[..., None].astype(np.float32) * np.float32((1.25, 0.35, 0.75)) + (wide.astype(np.float32) * np.clip(smoke, 0.2, 1.8))[..., None] * np.float32((2.5, 0.42, 1.35)) + light[..., None].astype(np.float32)
    hot = cv2.GaussianBlur(sparks, (0, 0), h / 300)
    glow = glow * show + hot[..., None].astype(np.float32) * np.float32((0.9, 1.1, 2.6)) + sparks[..., None].astype(np.float32) * np.float32((0.5, 0.6, 1.0))
    out = cv2.add(out, cv2.resize(np.clip(glow, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR))
    lines = 1 - 0.34 * (1 - ease((u - 0.3) / 0.3))          # an old screen: every other line is darker at first
    step = max(h // 270, 1) * 2
    for k in range(step // 2):
        out[k::step] = cv2.convertScaleAbs(out[k::step], alpha=lines)
    beat = next((b for b, e in ((0.0, 0.05), (0.085, 0.115), (0.21, 0.24)) if b <= sec < e), None)      # three short tears, the last one on the way out
    if beat is not None:
        rng = np.random.default_rng(int(beat * 1000) + 3)
        torn, y = out.copy(), 0
        while y < h:
            b = int(h * rng.uniform(0.006, 0.07)) + 1
            d = int(w * rng.normal(0, 0.10)) if rng.random() < 0.65 else 0
            torn[y:y + b] = np.roll(out[y:y + b], d, 1)
            if rng.random() < 0.09:
                torn[y:y + b] = np.clip(torn[y:y + b].astype(np.float32) * np.float32(((0.5, 1.35, 0.5), (1.3, 0.35, 1.3))[int(rng.integers(2))]) + 18, 0, 255).astype(np.uint8)
            y += b
        torn[::4] = (torn[::4] * 0.72).astype(np.uint8)
        out = torn
    return out


def reveal(old, new, kind, u, power=1.0, span=0.85):
    """One picture made of the end of one clip and the start of the next. Both keep running at normal speed."""
    if kind == "dissolve":
        return cv2.addWeighted(old, 1 - ease(u), new, ease(u), 0)
    if kind == "flare":
        return cv2.addWeighted(old, 1 - ease(u), new, ease(u), 0)
    if kind == "stack":
        return stack([old, new], [0.0], u * span, max(span - 0.3, 0.2))
    if kind == "ring":
        return ring(old, new, u, span)
    h, w = old.shape[:2]
    if kind.startswith("push"):                             # both clips on one strip of film that is pulled through
        way, e = kind.split()[-1], ease(u)
        gap, out = int(0.04 * h), np.zeros_like(old)
        if way in ("up", "down"):
            d = int(round(e * (h + gap)))
            for im, y in ((old, -d), (new, h + gap - d)) if way == "up" else ((old, d), (new, d - h - gap)):
                a, b = max(y, 0), min(y + h, h)
                if b > a:
                    out[a:b] = im[a - y:b - y]
        else:
            d = int(round(e * (w + gap)))
            for im, x in ((old, -d), (new, w + gap - d)) if way == "left" else ((old, d), (new, d - w - gap)):
                a, b = max(x, 0), min(x + w, w)
                if b > a:
                    out[:, a:b] = im[:, a - x:b - x]
        k = int(0.07 * h * 4 * u * (1 - u)) | 1              # as fast as it moves, so much it smears
        return cv2.blur(out, (1, k) if way in ("up", "down") else (k, 1)) if k > 2 else out
    if kind == "portal":                                    # nobody to jump into
        kind = "circle"
    if kind == "frame":                                     # the next moment as a tilted picture that grows over the old one, which steps back: larger and dark
        e = min(u / 0.92, 1)
        k, turn, come = 0.44 + 0.56 * e ** 1.15, -2.2 * (1 - e), ease(u / 0.2)
        z = 1.1 + 0.3 * e
        back = cv2.warpAffine(old, np.float32([[z, 0, (1 - z) * w / 2], [0, z, (1 - z) * h / 2]]), (w, h), flags=cv2.INTER_LINEAR)
        back = cv2.convertScaleAbs(back, alpha=1 - 0.66 * come)
        out = np.zeros(old.shape, np.float32)
        for i in range(3):                                  # blurred by its own speed
            m = cv2.getRotationMatrix2D((w / 2, h / 2), turn, max(k - 0.016 * i * (1 - 0.4 * e), 0.1))
            m[1, 2] += 0.02 * h * (1 - e)
            a = cv2.warpAffine(np.ones((h, w), np.float32), m, (w, h), flags=cv2.INTER_LINEAR) * come
            out += cv2.blendLinear(cv2.warpAffine(new, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), back, a, 1 - a)
        return (out / 3 + 0.5).astype(np.uint8) if k < 0.998 else new.copy()
    if kind == "iris":                                      # a breath: the old clip goes dark, the new one opens up like an eye
        if u < 0.5:                                         # black at once, and it stays black for a moment
            return cv2.convertScaleAbs(old, alpha=1 - ease(u / 0.1))
        y, x = np.mgrid[-1:1:(h // 4) * 1j, -1:1:(w // 4) * 1j].astype(np.float32)
        q = (u - 0.5) / 0.5                                 # wide open after a few pictures, then the edges clear slowly
        r = 0.95 * ease(q / 0.16) + 0.95 * ease(q)
        a = np.clip((r - np.hypot(x, y * 0.8)) / 0.5, 0, 1)
        return cv2.multiply(new, cv2.merge([cv2.resize(a, (w, h))] * 3), dtype=cv2.CV_8U) if u < 0.995 else new.copy()
    if kind in ("circle", "clock", "blocks", "blinds"):     # the new clip grows out of the middle, like a clock hand, in blocks or in strips
        y, x = np.mgrid[-1:1:(h // 2) * 1j, -1:1:(w // 2) * 1j].astype(np.float32)
        x = x * w / h
        if kind == "circle":
            order, soft = np.sqrt(x * x + y * y) / math.hypot(w / h, 1), 0.03
        elif kind == "clock":
            order, soft = (np.arctan2(x, -y) / (2 * math.pi)) % 1.0, 0.015
        elif kind == "blocks":
            n = max(6, h // 2 // 9)
            order, soft = cv2.resize(np.random.default_rng(3).random((9, 16)).astype(np.float32), (w // 2, h // 2), interpolation=cv2.INTER_NEAREST), 0.12
        else:
            order, soft = ((x / (w / h) + 1) * 4) % 1.0, 0.06
        a = cv2.resize(np.clip((ease(u) * (1 + soft) - order) / soft, 0, 1).astype(np.float32), (w, h))
        return cv2.blendLinear(np.ascontiguousarray(new), np.ascontiguousarray(old), a, 1 - a)
    if kind == "flip3d":                                    # the picture turns around like a card, the next clip is on its back
        a = math.pi * ease(u)
        im, c, z = (old, math.cos(a), math.sin(a)) if a < math.pi / 2 else (new, -math.cos(a), -math.sin(a))
        k, far = max(c, 0.01) * w / 2 * (1 - 0.18 * abs(z)), 0.16 * z * h
        q = np.float32([[w / 2 - k, far], [w / 2 + k, -far], [w / 2 + k, h + far], [w / 2 - k, h - far]])
        return cv2.warpPerspective(im, cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q), (w, h), borderMode=cv2.BORDER_CONSTANT)
    if kind == "luma":                                      # the old clip falls apart: its dark parts go first, its brightest last
        small = cv2.resize(old, (max(w // 4, 2), max(h // 4, 2)), interpolation=cv2.INTER_AREA)
        lum = cv2.resize(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), max(h / 720, 0.5)), (w, h), interpolation=cv2.INTER_LINEAR)
        soft = 0.3
        table = np.clip((ease(u) * (1 + soft) - np.arange(256) / 255) / soft, 0, 1).astype(np.float32)
        a = cv2.LUT(lum, table)
        return cv2.blendLinear(np.ascontiguousarray(new), np.ascontiguousarray(old), a, 1 - a)
    if kind.startswith("wipe"):                             # a soft edge runs across, in the direction of the camera
        x, soft = np.linspace(0, 1, w, dtype=np.float32), 0.22
        x = x if kind.endswith("right") else x[::-1]
        a = np.clip((ease(u) * (1 + soft) - x) / soft, 0, 1)
        a = np.repeat((a * a * (3 - 2 * a))[None], h, 0).astype(np.float32)
        return cv2.blendLinear(np.ascontiguousarray(new), np.ascontiguousarray(old), a, 1 - a)
    e = ease(u) ** 1.2
    out = old.copy()
    if kind == "window":                                    # the next clip as a small picture that grows out of the centre
        k = 0.10 + 0.90 * e
        a, b = max(8, int(w * k) // 2 * 2), max(8, int(h * k) // 2 * 2)
        x, y = (w - a) // 2, (h - b) // 2
        out[y:y + b, x:x + a] = cv2.resize(new, (a, b), interpolation=cv2.INTER_AREA)
        cv2.rectangle(out, (x, y), (x + a - 1, y + b - 1), (225, 225, 225), max(1, h // 400))      # keeps two similar places apart
    else:                                                   # a slit that opens up and down
        b = max(2, int(h * (0.03 + 0.97 * e)) // 2 * 2)
        y, half = (h - b) // 2, int(w * min(1.0, 0.18 + 1.5 * e)) // 2
        out[y:y + b, w // 2 - half:w // 2 + half] = new[y:y + b, w // 2 - half:w // 2 + half]
        cv2.rectangle(out, (w // 2 - half, y), (w // 2 + half - 1, y + b - 1), (225, 225, 225), max(1, h // 400))
    return out


class Smear:
    """Melting cut: the old picture is dragged by the movement of the new shot, then breaks up."""

    def __init__(self, old, span, power):
        self.old, self.span, self.power, self.prev = old, span, power, None
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        h, w = old.shape[:2]
        self.grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), 2).astype(np.float32)
        cells = np.random.default_rng(3).random((max(2, h // 40), max(2, w // 40))).astype(np.float32)
        self.cells = cv2.resize(cells, (w, h), interpolation=cv2.INTER_NEAREST)

    def step(self, new, d):
        h, w = new.shape[:2]
        g = cv2.resize(cv2.cvtColor(new, cv2.COLOR_BGR2GRAY), (w // 6, h // 6), interpolation=cv2.INTER_AREA)
        if self.prev is not None:
            f = cv2.resize(self.flow.calc(g, self.prev, None), (w, h)) * 6
            self.old = cv2.remap(self.old, self.grid + f, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        self.prev = g
        gone = ease(d / self.span) * 1.02 + (1 - self.power) * 0.3
        return np.where((self.cells < gone)[..., None], new, self.old)
