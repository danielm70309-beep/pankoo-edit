"""Find gameplay events by combining sound transients with image evidence.

These are measured signals, not a trained model: it can tell that something hit hard
and roughly what kind, not that a play was clever. Confidence says how well the
sound and the picture agree, and every event can be corrected in the app."""
import base64

import cv2
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from . import crystal, feed
from .media import MediaError, frames, load_audio, whole

AW, AH, AFPS = 320, 180, 30
ASR = 22050
AHOP = 128


def _robust(x):
    """Scale so typical values are near 0 and strong peaks near 1."""
    if not len(x):
        return x
    med = np.median(x)
    top = np.percentile(x, 99.7)
    return np.clip((x - med) / max(top - med, 1e-6), 0, 1.2)


def audio_features(info):
    if not info["audio_tracks"]:
        return None
    try:
        y = load_audio(info["path"], sr=ASR, channels=1)[:, 0]
    except MediaError:
        return None
    if len(y) < ASR // 2 or np.abs(y).max() < 1e-4:
        return None
    n = len(y) // AHOP
    rms = lambda s: np.sqrt((s[:n * AHOP].reshape(n, AHOP) ** 2).mean(1) + 1e-12)
    low = rms(sosfiltfilt(butter(4, 220, "low", fs=ASR, output="sos"), y))
    full = rms(y)
    log = 20 * np.log10(full + 1e-4)
    k = 6                                                   # ~35 ms before versus after
    before = uniform_filter1d(np.pad(log, (k, 0), "edge")[:n], k, origin=k // 2 - 1)
    jump = np.maximum(log - before, 0) * np.clip(full / (np.percentile(full, 99.5) + 1e-9), 0, 1) ** 0.5
    return {"dt": AHOP / ASR, "onset": _robust(jump), "low": low / (full + 1e-9),
            "level": np.clip(full / (np.percentile(full, 99.8) + 1e-9), 0, 1)}


def video_features(info, game, cancel=None, progress=None, hw=False, note=None):
    rows, prev, prev_small, sig = [], None, None, []
    hann = cv2.createHanningWindow((160, 90), cv2.CV_32F)
    total = max(1, info["duration"] * AFPS)
    for i, f in enumerate(whole(info, AFPS, (AW, AH), hw, cancel, None, note)):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        g = f.mean(2).astype(np.float32)
        small = cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        totem = ((h > 18) & (h < 48) & (s > 120) & (v > 170))[20:160, 40:280].mean()
        flash = diff = dx = dy = 0.0
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev_small, small, hann)
            moved = cv2.warpAffine(prev, np.float32([[1, 0, dx * 2], [0, 1, dy * 2]]), (AW, AH),
                                   borderMode=cv2.BORDER_REPLICATE)
            d = g - moved                                   # camera motion removed
            flash = float((d[20:160, 40:280] > 45).mean())
            diff = float(np.abs(d).mean())
        rows.append((g.mean(), flash, diff, dx / 160, dy / 90, totem, np.percentile(g, 1),
                     np.percentile(g, 99), s.mean()))
        prev, prev_small = g, small
        if i % 3 == 0:
            sig.append(crystal.fingerprint(cv2.resize(g, (640, 360))))
        if progress and i % 60 == 0:
            progress(min(i / total, 1))
    if len(rows) < 5:
        raise MediaError(f"{info['name']} could not be decoded.")
    keys = "bright flash diff dx dy totem p1 p99 sat".split()
    out = {k: np.array(c, float) for k, c in zip(keys, zip(*rows))}
    out["sig"] = base64.b64encode(np.array(sig).tobytes()).decode()
    return out


def _at(x, t, dt, radius=0.1):
    a, b = int(max(0, (t - radius) / dt)), int((t + radius) / dt) + 1
    return float(x[a:b].max()) if a < len(x) and b > a else 0.0


def refine(info, t, hw=False):
    """Exact frame of the visual hit, searched at the clip's own frame rate."""
    fps, prev, best, when = info["grid_fps"], None, 0.0, t
    start = int(max(0, t - 0.1) * fps) / fps                # stay on the clip's own frame grid
    diffs = []
    for i, f in enumerate(frames(info, start, 0.24, size=(AW, AH), hw=hw)):
        g = f[20:160, 40:280].mean(2)
        if prev is not None:
            diffs.append((float(np.maximum(g - prev, 0).mean()), start + i / fps))
        prev = g
    if diffs:
        best, when = max(diffs)
        rest = np.median([d for d, _ in diffs])
        if best > 3 * rest + 1.0:
            return when, True
    return t, False


def analyse(info, game="minecraft", cancel=None, progress=None, hw=False):
    if game == "minecraft":
        found = crystal.analyse(info, cancel, progress, hw)
        if cancel and cancel.is_set():
            return {"events": []}
        if found and (found["crystals"] >= 2 or found["kills"] or found["deaths"]):
            if found["crystals"] < 2 and found["kills"]:    # a fight with anchors only: the blasts before the kill come from sound and light
                last, menus = max(e["t"] for e in found["events"] if "kill" in e["type"]), found["inventory"] + found["blocked"]
                more = [e for e in generic(info, game, cancel, None, hw)["events"] if e["t"] < last - 0.3 and not any(a <= e["t"] <= b for a, b in menus)
                        and not any(abs(e["t"] - x["t"]) < 0.3 for x in found["events"])]
                found["events"] = [{**e, "id": k} for k, e in enumerate(sorted(found["events"] + more, key=lambda e: e["t"]))]
            return {**found, "has_audio": bool(info["audio_tracks"]), "detector": "crystal"}
        rest = generic(info, game, cancel, progress, hw)
        return {**rest, "checks": found["checks"] if found else []}
    return generic(info, game, cancel, progress, hw)


def generic(info, game, cancel=None, progress=None, hw=False):
    """Sound and flashes only: Valorant, and Minecraft clips without visible crystals."""
    own = feed.analyse(info, hw, cancel, progress and (lambda p: progress(0.6 * p))) if game == "valorant" else {"kills": [], "deaths": [], "blocked": []}
    note = {}
    v = video_features(info, game, cancel, progress and (lambda p: progress(0.6 + 0.4 * p) if game == "valorant" else progress(p)), hw, note)
    if note.get("missing"):
        own["blocked"] = own["blocked"] + [note["missing"]]
    a = audio_features(info)
    dt = 1 / AFPS
    flash, diff = _robust(v["flash"]), _robust(v["diff"])
    visual = 0.65 * flash + 0.35 * diff
    speed = np.hypot(v["dx"], v["dy"]) * AFPS               # screen widths per second
    rise = lambda x, n: np.maximum(x - median_filter(np.pad(x, (n, 0), "edge")[:len(x)], 2 * n + 1), 0)
    totem = rise(v["totem"], 12)

    candidates = {}
    if a:
        for p in find_peaks(a["onset"], height=0.35, distance=int(0.09 / a["dt"]))[0]:
            candidates[round(p * a["dt"], 3)] = float(a["onset"][p])
    for p in find_peaks(visual, height=0.55, distance=3)[0]:
        t = p * dt
        if all(abs(t - c) > 0.12 for c in candidates):
            candidates[round(t, 3)] = 0.0

    events = []
    for t, snd in sorted(candidates.items()):
        vis = _at(visual, t, dt, 0.08)
        low = _at(a["low"], t + 0.05, a["dt"], 0.05) if a else 0
        loud = _at(a["level"], t + 0.03, a["dt"], 0.05) if a else 0
        tot = _at(totem, t + 0.15, dt, 0.25)
        before = _at(speed, t - 0.15, dt, 0.12)
        settled = float(np.median(speed[int(t / dt):int(t / dt) + 4])) if int(t / dt) < len(speed) else 0
        flick = before > 1.2 and settled < 0.5 * before
        strength = 0.45 * snd + 0.35 * vis + 0.2 * loud if a else vis
        conf = np.sqrt(max(snd, .05) * max(vis, .05)) if a else 0.6 * vis
        kind = "impact"
        if game == "minecraft":
            if tot > 0.02:
                kind, strength, conf = "totem pop", strength + .3, conf + .15
            elif low > 0.45 and vis > 0.25 and snd > 0.3:
                kind, strength = "explosion", strength + .1
        else:
            if snd > 0.45:                                  # kills come from the feed alone, a flash is no proof
                kind = "shot"
            if flick:
                kind, strength = "flick " + kind, strength + .15
        if strength < 0.38:
            continue
        events.append({"t": t, "type": kind, "strength": round(float(min(strength, 1.2)), 3),
                       "conf": round(float(min(conf, 1)), 3), "flick": bool(flick)})

    # Two explosions close together are the interesting case, not a single one
    for x, y in zip(events, events[1:]):
        if game == "minecraft" and y["type"] == "explosion" and "explosion" in x["type"] \
                and 0.12 <= y["t"] - x["t"] <= 0.75:
            y["type"], y["strength"] = "chained explosion", round(min(y["strength"] + .2, 1.2), 3)
            y["chain"] = x.get("chain", 1) + 1

    keep = sorted(sorted(events, key=lambda e: -e["strength"])[:max(12, int(info["duration"] * 1.5))],
                  key=lambda e: e["t"])
    for n, e in enumerate(keep):
        if cancel and cancel.is_set():
            break
        e["t"], e["visual_lock"] = refine(info, e["t"], hw)
        e["t"], e["id"], e["on"] = round(float(e["t"]), 4), n, True
    if own["kills"]:
        onsets = [(p * a["dt"], float(a["onset"][p])) for p in find_peaks(a["onset"], height=0.2, distance=int(0.05 / a["dt"]))[0]] if a else []
        kills = feed.events(own["kills"], onsets)
        keep = [e for e in keep if all(abs(e["t"] - k["t"]) > 0.09 for k in kills)]
        keep += [{**k, "id": 500 + n, "on": True, "t": round(k["t"], 4)} for n, k in enumerate(kills)]
    keep = [e for e in keep if not any(p <= e["t"] <= q for p, q in own["blocked"])]
    final = []
    for e in sorted(keep, key=lambda e: e["t"]):            # refinement can merge neighbours
        if final and e["t"] - final[-1]["t"] < 0.06:
            if e["strength"] > final[-1]["strength"]:
                final[-1] = e
            continue
        final.append(e)
    return {"events": final, "motion_dt": dt,
            "dx": np.round(v["dx"] * AFPS, 2).tolist(), "dy": np.round(v["dy"] * AFPS, 2).tolist(),
            "levels": [float(np.median(v["p1"])), float(np.median(v["p99"])), float(np.median(v["bright"])),
                       float(np.median(v["sat"]))],
            "has_audio": a is not None, "blocked": own["blocked"], "deaths": own["deaths"], "inventory": [], "hidden": [], "sig": v["sig"], "sig_dt": 3 / AFPS,
            "detector": "feed" if own["kills"] else "generic", "feed": game == "valorant",
            "checks": [], "unread": note.get("missing"), "unread_why": note.get("why", "")}
