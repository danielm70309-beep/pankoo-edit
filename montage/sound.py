"""Mix the song and a few synthesised effects. The recordings' own sound is only added when its volume is raised."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt

from . import planner, templates
from .media import SR, load_audio


def _fade(n, i, o):
    e = np.ones(n)
    i, o = min(i, n // 2), min(o, n // 2)
    if i:
        e[:i] = np.sin(np.linspace(0, np.pi / 2, i)) ** 2
    if o:
        e[-o:] = np.cos(np.linspace(0, np.pi / 2, o)) ** 2
    return e[:, None]


def _stereo(y, peak):
    y = y if y.ndim == 2 else np.repeat(y[:, None], 2, 1)
    return y / max(np.abs(y).max(), 1e-9) * peak


def _band(x, a, b):
    return sosfilt(butter(2, [a, b], "band", fs=SR, output="sos"), x)


def cut_sound(kind, k):
    """A short sound for a cut. k changes length, pitch and direction, so no two are the same."""
    r = np.random.default_rng(k * 7 + 1)
    if kind == "zap":
        t = np.arange(int(SR * r.uniform(.06, .12))) / SR
        y = np.sign(np.sin(2 * np.pi * np.cumsum(r.uniform(180, 900, len(t) // 400 + 1).repeat(400)[:len(t)]) / SR))
        return _stereo(_band(y + r.normal(0, .4, len(t)), 300, 6000) * np.exp(-t / .05), .22)
    dur = r.uniform(.30, .55) * (1.5 if kind == "air" else 1)
    n = int(SR * dur)
    x, t, peak = r.normal(0, 1, n), np.linspace(0, 1, n), r.uniform(.42, .6)
    lo = r.uniform(180, 420) * (.7 if kind == "air" else 1)
    y = _band(x, lo, lo * 4) * (1 - .5 * t) + _band(x, lo * 5, min(lo * 18, 9000)) * np.sin(np.pi * t) * r.uniform(.3, .7)
    y *= np.where(t < peak, (t / peak) ** 2.4, ((1 - t) / (1 - peak)) ** 1.6)
    if kind == "tape":
        y *= 1 + .5 * np.sin(2 * np.pi * 7 * t)
    pan = np.linspace(.3, .7, n)[::1 if k % 2 else -1]
    return _stereo(np.stack([y * np.sqrt(1 - pan), y * np.sqrt(pan)], 1), .32)


def hit_sound(kind, k):
    if kind == "air":
        t = np.arange(int(SR * 1.4)) / SR
        y = sum(np.sin(2 * np.pi * f * t) for f in (55, 82.4, 110)) * np.exp(-t / .5) * np.minimum(t / .02, 1)
        return _stereo(y, .28)
    if kind == "zap":
        t = np.arange(int(SR * .25)) / SR
        return _stereo(np.sin(2 * np.pi * np.cumsum(60 + 500 * np.exp(-t / .02)) / SR) * np.exp(-t / .07), .42)
    t = np.arange(int(SR * .9)) / SR                        # sub drop, a body you can hear on a phone, and a crack
    r = np.random.default_rng(k * 11 + 3)
    deep = (38, 43, 35, 47)[k % 4]
    sub = np.sin(2 * np.pi * np.cumsum(deep + (90 - 8 * (k % 3)) * np.exp(-t / .05)) / SR) * np.exp(-t / .22)
    body = np.tanh(3 * np.sin(2 * np.pi * np.cumsum(95 + 10 * (k % 3) + 160 * np.exp(-t / .02)) / SR)) * np.exp(-t / .07)
    x = r.normal(0, 1, len(t))
    crack, dust = _band(x, 1800, 9000) * np.exp(-t / .018), _band(x, 250, 1400) * np.exp(-t / .16)
    y = (sub + .55 * body + .35 * crack / 1.2 + .3 * dust) * np.minimum(t / .001, 1)
    return _stereo(y, .75)


def tick(k):
    """A dry knock for the hits that lead to the kill."""
    t = np.arange(int(SR * .12)) / SR
    x = np.random.default_rng(k * 5 + 2).normal(0, 1, len(t))
    return _stereo(np.sin(2 * np.pi * (150 + 14 * (k % 4)) * t) * np.exp(-t / .025) + .5 * _band(x, 1200, 6000) * np.exp(-t / .01), .3)


def draw_in(k, dur=.38):
    """Air pulled in just before the kill."""
    n = int(SR * dur)
    x, t = np.random.default_rng(k * 3 + 9).normal(0, 1, n), np.linspace(0, 1, n)
    return _stereo(_band(x, 500, 5200) * t ** 3.2 * np.minimum((1 - t) * dur / .012, 1), .26)


def riser(dur=1.8):
    n = int(SR * dur)
    x, t = np.random.default_rng(5).normal(0, 1, n), np.linspace(0, 1, n)
    y = (_band(x, 400, 2500) * (1 - t) + sosfilt(butter(2, 2500, "high", fs=SR, output="sos"), x) * t) * t ** 3
    return _stereo(y * np.minimum((1 - t) * dur / .03, 1), .26)


def limit(y, ceiling=0.89):
    """Look-ahead limiter: turns loud moments down instead of clipping them."""
    peak = np.abs(y).max(1)
    n = int(SR * 0.005)
    need = np.minimum(1, ceiling / np.maximum(maximum_filter1d(peak, 2 * n + 1), 1e-9))
    held = -maximum_filter1d(-need, 2 * n + 1)
    gain = np.minimum(uniform_filter1d(held, 2 * n + 1), need)
    return np.clip(y * gain[:, None], -ceiling, ceiling)


def loudness(y):
    """RMS of the louder half second blocks."""
    n = SR // 2
    if len(y) < n:
        return float(np.sqrt((y ** 2).mean() + 1e-12))
    b = np.sqrt((y[:len(y) // n * n].reshape(-1, n * y.shape[1]) ** 2).mean(1))
    return float(np.percentile(b, 80)) + 1e-6


def breathe(song, kills):
    """Sound design made from the song itself: it is pulled under for a moment before a kill, and comes back with
    full weight exactly on it. Nothing is added, so it also works with hit sounds at 0."""
    if not kills or not len(song):
        return song
    n, t = len(song), np.arange(len(song)) / SR
    low = sosfilt(butter(2, 420, "low", fs=SR, output="sos"), song, axis=0)
    deep = sosfilt(butter(2, 110, "low", fs=SR, output="sos"), song, axis=0)
    under, push = np.zeros(n), np.zeros(n)
    for k, p in kills:
        d = t - k
        a = (d >= -0.42) & (d < 0)
        under[a] = np.maximum(under[a], p * np.minimum(((d[a] + 0.42) / 0.30) ** 1.4, 1) * np.minimum(-d[a] / 0.006, 1))
        b = (d >= 0) & (d < 0.9)
        push[b] = np.maximum(push[b], p * np.exp(-d[b] / 0.28))
    under, push = under[:, None], push[:, None]
    return song * (1 - 0.92 * under) + low * 0.85 * under + (0.18 * song + 0.7 * deep) * push


def mix(plan, media, music, look, cancel=None):
    start, length = plan["music_start"], plan["length"]
    n = int(round(length * SR))
    song, fx = np.zeros((n, 2)), np.zeros((n, 2))
    duck, level = np.zeros(n), np.ones(n)
    raw = load_audio(music["path"], start, length)[:n]
    song[:len(raw)] = raw
    last_hit = plan["shots"][-1]["impacts"][-1]["t"] - start
    out = max(0.6, min(2.0, length - last_hit))             # the song leaves together with the last play
    song *= _fade(n, int(SR * (0.01 if start < 0.05 else 0.06)), int(SR * out)) * np.clip(0.17 / loudness(song), 0.2, 2.5)

    def put(bus, clip, at, gain):
        i = int(round((at - start) * SR))
        a, b = max(0, i), min(n, i + len(clip))
        if b > a:
            bus[a:b] += clip[a - i:b - i] * gain

    by_id, game = {m["id"]: m for m in media}, np.zeros((n, 2))
    last_boom, booms = -9.0, 0
    for k, s in enumerate(plan["shots"]):
        if cancel and cancel.is_set():
            return None
        style = templates.at(look, (s["start"] - start) / length, k)
        a, b = int((s["start"] - start) * SR), int((s["end"] - start) * SR)
        level[a:b] = style["music"]
        info = by_id.get(s["media"])
        if style.get("game", 0) > 0.01 and info and info.get("audio_tracks"):
            first, last = planner.src_start(s), planner.src_end(s)
            clip = load_audio(info["path"], first, last - first + 0.05)
            if s.get("rate") and len(clip) > 1:             # follows the picture; where time stands still, so does the sound
                want = (planner.source_time(s, s["start"] + np.arange(int((s["end"] - s["start"]) * SR)) / SR) - first) * SR
                clip = np.stack([np.interp(want, np.arange(len(clip)), clip[:, c]) for c in (0, 1)], 1) * np.clip(planner.speed_at(s, s["start"] + np.arange(len(want)) / SR) * 2, 0, 1)[:, None]
            clip = clip[:int((s["end"] - s["start"]) * SR)]
            clip *= _fade(len(clip), int(SR * 0.012), int(SR * 0.03)) * np.clip(0.10 / loudness(clip), 0.1, 4)
            put(game, clip, s["start"], style["game"])
        for i in s["impacts"]:
            if i["tier"] >= 2:
                a = int((i["t"] - start) * SR)
                t = np.arange(max(0, min(int(SR * 0.6), n - a))) / SR
                if a >= 0 and len(t):
                    # the song only makes room when there is a sound to make room for
                    d = min(1, 2 * style["sfx"]) * (0.55 if i["tier"] == 2 else 1) * style["duck"] * np.exp(-t / 0.16) * np.minimum(t / 0.004, 1)
                    duck[a:a + len(t)] = np.maximum(duck[a:a + len(t)], d)
            loud = style["sfx"] > 0.02 and style["sound"] != "none"
            if loud and i["tier"] < 3 and "kill" in s["impacts"][-1]["type"] and style["sound"] == "boom":
                put(fx, tick(booms + int(i["chain"])), i["t"], style["sfx"] * 0.5)
            if loud and "kill" in i["type"] and i["t"] - s["start"] > 0.5:
                put(fx, draw_in(booms), i["t"] - 0.385, style["sfx"] * 0.7)
            if i["tier"] == 3 and style["sfx"] > 0.02 and style["sound"] != "none" and i["t"] - last_boom > 0.9:
                put(fx, hit_sound(style["sound"], booms), i["t"], style["sfx"] * 0.75)
                last_boom, booms = i["t"], booms + 1
        if s["drop"] and style["riser"] > 0.05 and s["main"] - start > 2.5 and style["sfx"] > 0.02:
            put(fx, riser(), s["main"] - 1.8, style["sfx"] * style["riser"])
        if k and s["trans"]["kind"] != "cut" and style["sfx"] > 0.02 and style["sound"] != "none":
            c = cut_sound(style["sound"], k)
            put(fx, c, s["start"] - len(c) / SR / 2, style["sfx"] * 0.6 * s["trans"]["power"])
    song = breathe(song, [(i["t"] - start, templates.at(look, (s["start"] - start) / length, k)["breath"]) for k, s in enumerate(plan["shots"])
                          for i in s["impacts"] if i["tier"] == 3 and i.get("act") == "big" and i["t"] - s["start"] > 0.45])      # once, like the big effect
    level = uniform_filter1d(level, int(SR * 0.05))
    all_ = song * (level * (1 - duck))[:, None] + fx + game
    all_ *= _fade(n, 0, int(SR * 0.45))
    return limit(all_).astype(np.float32)
