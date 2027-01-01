"""Learn an editing style from finished edits. Their footage is never reused, only measured.

Shots are told apart by comparing the half second before and after every moment: the place and the hotbar change
together at a cut, but not when a player turns. Camera effects are read from the hotbar, which the game itself never
moves: when it moves, the editor moved it."""
import re

import cv2
import numpy as np

from . import crystal, hotbar, music, templates
from .media import MediaError, frames, load_audio

FPS, W, H = 60, 640, 360


def _strip_shift(strips, a, b):
    """How far the hotbar moves from its resting place in one shot, in shares of the picture width and height."""
    box = strips[a:b, 40:92, 200:440]
    ref = np.median(box[::max(1, len(box) // 24)], 0).astype(np.uint8)
    if ref.std() < 14:
        return None
    ref, out = ref[8:44, 24:216], []
    for g in box:
        r = cv2.matchTemplate(g, ref, cv2.TM_CCOEFF_NORMED)
        _, v, _, (x, y) = cv2.minMaxLoc(r)
        out.append((x - 24, y - 8, v))
    return np.array(out, float)


def collect(info, cancel=None, progress=None, hw=False):
    light, hists, bars, strips = [], [], [], []
    vf = f"split[a][c];[a]scale={W}:{H}:flags=area[s];[c]{hotbar.crop()}[u];[s][u]vstack"
    total = max(1, info["duration"] * FPS)
    sat, lo, hi = [], [], []
    for i, f in enumerate(frames(info, 0, info["duration"], FPS, (W, H + hotbar.HOT_H), hw, cancel, vf)):
        pic, strip = f[:H], cv2.cvtColor(f[H:], cv2.COLOR_BGR2GRAY)
        g = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
        light.append(float(g.mean()))
        lab = cv2.cvtColor(cv2.resize(pic[:250], (64, 25), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2Lab)
        h = cv2.calcHist([lab], [0, 1, 2], None, [6, 8, 8], [0, 256, 96, 160, 96, 160]).ravel()
        hists.append(h / max(h.sum(), 1))
        bars.append(cv2.resize(strip[40:, 140:500], (105, 19), interpolation=cv2.INTER_AREA))
        strips.append(strip)
        if i % 10 == 0 and light[-1] > 20:
            sat.append(cv2.cvtColor(pic, cv2.COLOR_BGR2HSV)[..., 1].mean())
            lo.append(np.percentile(g, 2)); hi.append(np.percentile(g, 98))
        if progress and i % 60 == 0:
            progress(0.6 * min(1, i / total))
    n = len(light)
    if n < 5 * FPS:
        raise ValueError("The reference is too short. Use an edit of at least five seconds.")
    return (np.array(light), np.array(hists, np.float32), np.array(bars, np.float32), np.array(strips), sat, np.subtract(hi, lo))


def measure(info, cancel=None, progress=None, hw=False, need=0.95):
    light, hists, bars, strips, sat, contrast = collect(info, cancel, progress, hw)
    n = len(light)

    def unlike(a, b):
        a, b = a - a.mean(), b - b.mean()
        return 1 - float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
    score = np.zeros(n)
    for k in range(30, n - 30, 3):
        a, b = slice(max(0, k - 50), k - 10), slice(k + 10, min(n, k + 50))
        if light[a].max() < 14 or light[b].max() < 14:
            continue
        x, y = np.median(hists[a], 0), np.median(hists[b], 0)
        place = 1 - np.minimum(x, y).sum() / max(x.sum(), y.sum(), 1e-6)
        score[k] = min(place, 0.9) + min(unlike(np.median(bars[a], 0), np.median(bars[b], 0)), 0.8)
    dark = light < 14
    dips = [k for k in range(1, n) if dark[k] and not dark[k - 1]]
    cuts = []
    for k in np.argsort(-score):
        if score[k] < need:
            break
        if all(abs(k - c) > 1.1 * FPS for c in cuts):
            cuts.append(int(k))
    out = []
    # colours change at once in a cut, and little by little in a whip; plain camera movement keeps them
    jump = np.abs(np.diff(hists, axis=0)).sum(1) + 0.004 * np.abs(np.diff(bars, axis=0)).mean((1, 2))
    for k in sorted(cuts):
        near = [d for d in dips if abs(d - k) < 0.9 * FPS]
        a, b = max(1, k - 14), min(n - 2, k + 15)
        if near:
            if (near[0], "dip") not in out:
                out.append((near[0], "dip"))
            continue
        j = a + int(jump[a:b].argmax())
        around = np.sort(jump[max(0, j - 7):j + 8])[::-1]
        if max(light[a:b]) - np.median(light[max(0, k - 50):k + 50]) > 55:
            kind = "flash"
        elif around[4] > 0.45 * around[0]:                  # many frames of movement instead of one jump
            kind = "whip"
        else:
            kind = "cut"
        out.append((j + 1, kind))
    out = [c for i, c in enumerate(out) if not i or c[0] - out[i - 1][0] > 30]
    lit = np.flatnonzero(~dark)
    edges = [int(lit[0])] + [k for k, _ in out if lit[0] + 30 < k < lit[-1] - 30] + [int(lit[-1])]
    return dict(n=n, light=light, cuts=out, edges=edges, strips=strips, sat=sat, contrast=contrast)


def bursts(light):
    """Moments where the picture jumps to far more than its normal brightness and settles again, and how it got there:
    straight from the game, or out of a fall to black. Returns (time, seconds of darkening or 0, strength, seconds to settle)."""
    out, k, n = [], 1, len(light)
    while k < n - 8:
        top = light[k:k + 6].max()
        if top - light[k - 1] < 28 or top < 1.45 * max(light[k - 1], 8):
            k += 1
            continue
        peak = k + int(light[k:k + 10].argmax())
        usual = float(np.median(light[max(0, k - 80):max(1, k - 40)]))
        after = float(np.median(light[min(n - 1, peak + 42):min(n, peak + 66)]))
        half = next((j for j in range(peak, min(n, peak + 90)) if light[j] < after + .5 * (light[peak] - after)), peak)
        j = k - 1
        while j > 0 and k - j < 100 and light[j - 1] > light[j] + .05 and light[j] < .93 * usual:
            j -= 1
        fall = (k - 1 - j) / FPS if light[k - 1] < .3 * max(usual, 1) else 0.0
        if light[peak] > 1.3 * max(after, 8) and half - peak > 1 and usual > 14:      # not a cut to a brighter place
            jump = k + int(np.diff(light[k - 1:k + 6]).argmax())
            out.append((round(jump / FPS, 3), round(fall, 2), round(float(light[peak]) / max(after, 8), 2), round((half - peak) / FPS, 2)))
        k = peak + 20
    return out


def camera(m):
    """Zoom pulses and shake per shot, read from the hotbar."""
    zoom, shake, pulses = [], [], 0
    for a, b in zip(m["edges"], m["edges"][1:]):
        if b - a < 40:
            continue
        s = _strip_shift(m["strips"], a + 8, b - 8)
        if s is None or (s[:, 2] > 0.55).mean() < 0.5:
            continue
        s = s[s[:, 2] > 0.55]
        dx, dy = np.abs(s[:, 0]) / 800, s[:, 1] / 1080 * 1.25    # strip pixels to shares of the picture
        fast = np.abs(np.diff(s[:, :2], axis=0)).sum(1)
        still = float((fast < 0.5).mean())
        zoom.append(max(0.0, float(np.percentile(dy, 97))) / 0.45)
        shake.append(float(np.percentile(dx, 95)) * (still < 0.97))
        pulses += int((np.diff((dy > 0.006).astype(int)) > 0).sum())
    if not zoom:
        return None
    return {"zoom": float(np.median(zoom)), "shake": float(np.median(shake)), "pulses": pulses}


def on_time(times, marks, window):
    """Share of moments that land on a mark, compared with moving everything by a random amount."""
    if len(times) < 4 or len(marks) < 4:
        return None
    t, marks = np.asarray(times), np.sort(np.asarray(marks))
    hit = lambda x: float((np.abs(marks[np.clip(np.searchsorted(marks, x), 1, len(marks) - 1)[:, None] + np.array([[-1, 0]])] - x[:, None]).min(1) < window).mean())
    r = np.random.default_rng(1).uniform(0.1, 3, 40)
    return hit(t), float(np.mean([hit(t + d) for d in r]))


def analyse(info, cancel=None, progress=None, hw=False):
    tell = progress or (lambda x: None)
    m = measure(info, cancel, tell, hw)
    if cancel and cancel.is_set():
        return None
    play = crystal.analyse(info, cancel, lambda x: tell(0.6 + 0.35 * x), hw)
    if cancel and cancel.is_set():
        return None
    hits = [e for e in (play or {}).get("events", []) if e["type"] != "own totem pop"]
    t_hit = np.array([e["t"] for e in hits])
    edges = np.array(m["edges"]) / FPS
    lengths = np.diff(edges)
    lead, tail, busy = [], [], []
    for a, b in zip(edges, edges[1:]):
        x = t_hit[(t_hit > a) & (t_hit < b)]
        if len(x):
            lead.append(x[0] - a); tail.append(b - x[-1]); busy.append(len(x) / (b - a))
    song = None
    try:
        song = music.analyse(info["path"])
    except (MediaError, ValueError):
        pass
    sync, cutsync, listen, game = None, None, {}, None
    if song:
        beats = [b["t"] for b in song["beats"]]
        sync, cutsync = on_time(t_hit, beats, 0.05), on_time(edges[1:-1], beats, 0.07)
        for band in ("kick", "snare", "hat"):
            r = on_time(np.concatenate([t_hit, edges[1:-1]]), [o["t"] for o in song["onsets"] if o["band"] == band and o["s"] > 0.4], 0.045)
            listen[band] = round(r[0] / max(r[1], 0.05), 2) if r else 1.0
        if len(t_hit) > 5:                                  # do explosions stand out of the sound?
            y = load_audio(info["path"], sr=22050, channels=1)[:, 0]
            e = np.log10(np.sqrt(np.convolve(y ** 2, np.ones(900) / 900, "same"))[::110] + 1e-4) * 20
            at = lambda t: e[np.clip((np.asarray(t) * 22050 / 110).astype(int), 0, len(e) - 1)]
            rise = lambda t: float(np.mean(np.maximum(at(t + 0.06), at(t + 0.1)) - at(t - 0.03)))
            r = np.random.default_rng(2).uniform(0.2, 2, 20)
            game = rise(t_hit) - float(np.mean([rise(t_hit + d) for d in r]))
    cam = camera(m)
    up = np.diff(m["light"])
    flashes = sum(1 for k in np.flatnonzero(up > 28) if m["light"][max(0, k - 4):k + 1].mean() > 25
                  and m["light"][min(k + 14, m["n"] - 1)] < m["light"][k + 1] - 14
                  and all(abs(k / FPS - c / FPS) > 0.25 for c, _ in m["cuts"]))
    kinds = [k for _, k in m["cuts"]]
    q = lambda x, p, d: float(np.percentile(x, p)) if len(x) else d
    seconds = float(edges[-1] - edges[0])
    facts = {"seconds": round(seconds, 1), "shots": len(lengths), "shot_length": round(q(lengths, 50, 4), 2),
             "lengths": [round(float(x), 2) for x in lengths], "hits": len(hits), "hits_per_second": round(len(hits) / max(seconds, 1), 2),
             "lead": round(q(lead, 50, .8), 2), "tail": round(q(tail, 50, .7), 2),
             "cuts": {k: kinds.count(k) for k in ("cut", "dip", "whip", "flash")},
             "retotems": sum(u["type"] == "retotem" for u in (play or {}).get("uses", [])),
             "zoom": round(cam["zoom"], 4) if cam else None, "shake": round(cam["shake"], 4) if cam else None,
             "zoom_pulses": cam["pulses"] if cam else None, "flashes": flashes, "bursts": bursts(m["light"]), "bpm": song["bpm"] if song else None,
             "hits_on_beat": [round(x, 2) for x in sync] if sync else None, "cuts_on_beat": [round(x, 2) for x in cutsync] if cutsync else None,
             "listens": listen, "game_sound_db": round(game, 1) if game is not None else None,
             "saturation": round(q(m["sat"], 50, 90), 1), "contrast": round(q(m["contrast"], 50, 170), 1)}
    return {"name": info["name"], "path": info["path"], "facts": facts, "values": learn(facts)}


def learn(f):
    """Turn measurements into the rules the planner and the painter follow."""
    clip = lambda x, a, b: round(float(min(max(x, a), b)), 4)
    lengths = np.array([x for x in f["lengths"] if x > 0.7] or [4.0])
    n = max(sum(f["cuts"].values()), 1)
    kinds = [k for k in ("dip", "whip", "flash") if f["cuts"][k] >= max(1, 0.12 * n)]
    x = f["listens"]
    v = {"open": "strong", "close": "kill", "zoom_shape": "punch", "shake_shape": "blast", "look": "none", "sound": "boom",
         "p_kill": 1.4, "p_chain": 1.2, "p_single": 0.7, "gap": 1.1,
         "longest": clip(np.percentile(lengths, 80), 3.5, 9), "shortest": clip(np.percentile(lengths, 8), 1.0, 2.5),
         "setup": clip(f["lead"], 0.6, 1.6), "tail": clip(f["tail"], 0.5, 1.4),
         "w_idle": clip(0.35 + 0.35 * f["hits_per_second"], 0.4, 1.4), "flow": 0.8 if f["cuts"]["whip"] else 0.4, "arc": 0.4,
         "w_beat": 1.0, "w_kick": clip(x.get("kick", 1), 0.6, 1.8), "w_snare": clip(x.get("snare", 1), 0.6, 1.8), "w_hat": clip(x.get("hat", 1) * 0.4, 0.1, 0.8),
         # effects stay restrained even when the reference is not
         "zoom": clip(0.6 * (f["zoom"] or 0), 0.012, 0.06), "shake": clip(0.5 * (f["shake"] or 0), 0, 0.008),
         "flash": clip(0.6 * f["flashes"] / max(f["seconds"], 1), 0, 0.10), "bloom": 0.15, "ca": 0,
         "transitions": ["cut"] + [{"flash": "flash"}.get(k, k) for k in kinds], "cuts": clip(f["cuts"]["cut"] / n, 0.15, 1),
         "trans": 1.0 if kinds else 0.0, "span": 0.14,
         "sat": clip(1 + (f["saturation"] - 90) / 400, 0.9, 1.15), "contrast": clip((f["contrast"] - 170) / 500, -0.03, 0.12), "sfx": 0.2, "duck": 0.15}
    lit = f.get("bursts") or []
    if len(lit) >= 2:                                       # the kills of this edit are staged with light
        falls = [x[1] for x in lit if .15 < x[1] < 1.3]
        v.update(burst=clip(.45 * (np.median([x[2] for x in lit]) - 1) + .35, .4, 1), burst_len=clip(np.median([x[3] for x in lit]), .06, .5), build="none")
        if len(falls) >= max(1, .35 * len(lit)):
            v.update(build="dark", build_len=clip(np.median(falls) + .08, .25, .9))
    if f["zoom"] is None:                                   # no steady hotbar to read the camera from
        v.update(zoom=0.03, shake=0.003)
    return v


def template(items, name, ident):
    """One permanent template from one or several measured edits."""
    vs = [i["values"] for i in items]
    out = {}
    whole = {**{k: d for k, (d, _, _) in templates.NUMBERS.items() if k in ("burst", "burst_len", "build_len")}, "build": "none"}
    vs = [{**{k: x for k, x in whole.items() if any(k in v for v in vs)}, **v} for v in vs]
    for k in vs[0]:
        if isinstance(vs[0][k], (int, float)):
            out[k] = round(float(np.median([v[k] for v in vs])), 4)
        elif isinstance(vs[0][k], str):
            out[k] = max((v[k] for v in vs), key=[v[k] for v in vs].count)
    share = {k: sum(k in v["transitions"] for v in vs) for k in ("dip", "whip", "flash")}
    out["transitions"] = ["cut"] + [k for k, c in share.items() if c * 2 >= len(vs)]
    f = [i["facts"] for i in items]
    med = lambda k: float(np.median([x[k] for x in f]))
    about = (f"Learned from {len(items)} edits" if len(items) > 1 else f"Learned from {title(items[0]['name'])}") + \
        f": shots around {med('shot_length'):.1f} s, {med('hits_per_second'):.1f} hits per second, " + \
        f"{'mostly clean cuts' if out['cuts'] > .6 else 'cuts with ' + ' and '.join(out['transitions'][1:]) if len(out['transitions']) > 1 else 'clean cuts'}."
    return {"id": ident, "name": name, "version": 1, "category": "Learned", "about": about, "music": "", "gameplay": "Long exchanges, chains and kills",
            "research": ["measured"], "values": out}


def title(name):
    s = re.sub(r"\.\w+$", "", name)
    s = re.sub(r"(?i)^YTSave_to_YouTube_Media_[\w-]{11}_", "", s)      # names given by a common downloader
    s = re.sub(r"(_\d{3})?_\d{3,4}p(_\d)?$|\(\d+\)$", "", s)
    return re.sub(r"[\s_-]+", " ", s).strip()[:46] or "Reference"
