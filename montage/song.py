"""What a song does over time: sections, and how much every beat matters.

music.py measures beats, drums, drops and loudness. This file reads that like an editor would: where it is quiet, where it
builds, where it drops, where it breathes, and which single beats are worth a big moment. It only uses stored
measurements, so songs that were analysed before need no new analysis. Sections are named by loudness and drums alone:
a chorus that is not louder than its verse is not recognised, and vocals are not either."""
import bisect

import numpy as np

QUIET = ("intro", "quiet", "breakdown", "outro")
MINOR, BEAT, MAJOR, DROP = 0, 1, 2, 3
_known = {}


def _energy(music):
    e = np.array(music["energy"], float)
    return e if len(e) else np.zeros(1)


def structure(music):
    """{"sections": [...], "beats": [...]}: cached, because planning asks many times."""
    key = (music.get("path"), len(music["beats"]), music["beats"][0]["t"] if music["beats"] else 0, music.get("bpm"),
           tuple(d["t"] for d in music["drops"]), len(music["onsets"]), round(float(np.sum(music["energy"])), 3))
    if key not in _known:
        if len(_known) > 12:
            _known.clear()
        _known[key] = _read(music)
    return _known[key]


def _read(music):
    e, dt = _energy(music), music["energy_dt"]
    end = float(music["duration"])
    level = lambda a, b: float(e[max(0, int(a / dt)):max(int(a / dt) + 1, int(b / dt))].mean()) if a < end else 0.0
    beats = [dict(t=b["t"], s=b["s"], down=b["down"], kick=0.0, snare=0.0) for b in music["beats"]]
    times = [b["t"] for b in beats]
    drums = [o for o in music["onsets"] if o["band"] != "hat"]
    for o in drums:
        if not beats:
            break
        j = bisect.bisect(times, o["t"])
        j = min((k for k in (j - 1, j) if 0 <= k < len(times)), key=lambda k: abs(times[k] - o["t"]))
        if abs(times[j] - o["t"]) < 0.07:
            beats[j][o["band"]] = max(beats[j][o["band"]], o["s"])
    drop_times = [d["t"] for d in music["drops"]]

    # borders: drops, and places where the next two bars are clearly louder or calmer than the last two
    bar = 4 * 60 / max(music.get("bpm") or 120, 60)
    downs = [b["t"] for b in beats if b["down"]] or times
    marks = [(9.0, t) for t in drop_times]
    for t in downs:
        if bar < t < end - bar:
            step = level(t, t + 2 * bar) - level(t - 2 * bar, t)
            if abs(step) > 0.12:
                marks.append((abs(step), t))
    borders = [0.0]
    for _, t in sorted(marks, key=lambda x: -x[0]):
        if all(abs(t - b) > 1.8 * bar for b in borders + [end]):
            borders.append(t)
    borders = sorted(borders) + [end]
    lo, hi = np.percentile(e, 15), max(np.percentile(e, 92), 1e-6)
    sections = []
    for a, b in zip(borders, borders[1:]):
        x = level(a, b)
        third = (b - a) / 3
        inside = [o["s"] for o in drums if a <= o["t"] < b]
        sections.append({"a": a, "b": b, "energy": round(x, 3), "rel": round(float(np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)), 3),
                         "slope": round(level(b - third, b) - level(a, a + third), 3), "busy": round(sum(inside) / max(b - a, 0.5), 2)})
    for i, s in enumerate(sections):
        before, after = sections[i - 1] if i else None, sections[i + 1] if i + 1 < len(sections) else None
        dropped = any(abs(s["a"] - t) < 0.2 for t in drop_times)
        if dropped:
            kind = "drop"
        elif after and any(abs(after["a"] - t) < 0.2 for t in drop_times) and (s["slope"] > 0.05 or s["rel"] < 0.75):
            kind = "build"                                  # whatever leads into a drop is heard as tension
        elif after and s["slope"] > 0.16 and after["energy"] > s["energy"] + 0.08:
            kind = "build"
        elif s["rel"] < 0.38:
            kind = "intro" if not i else "outro" if not after else "breakdown" if before["rel"] > 0.55 else "quiet"
        else:
            kind = "high" if s["rel"] > 0.68 else "groove"
        s["kind"] = kind
    # how much every beat matters
    force = np.array([0.45 * b["s"] + 0.8 * b["kick"] + 0.7 * b["snare"] + 0.15 * b["down"] for b in beats]) if beats else np.zeros(0)
    for i, b in enumerate(beats):
        near = force[max(0, i - 12):i + 13]
        b["grade"] = MAJOR if force[i] >= np.percentile(near, 72) and force[i] > 0.55 else BEAT if force[i] >= np.percentile(near, 35) else MINOR
        if any(abs(b["t"] - t) < 0.09 for t in drop_times):
            b["grade"] = DROP
        first = min((abs(b["t"] - s["a"]) for s in sections[1:]), default=9)
        b["turn"] = first < 0.09                            # a new part of the song starts here
        if b["turn"]:
            b["grade"] = max(b["grade"], MAJOR)
        b["drum"] = "kick" if b["kick"] >= max(b["snare"], 0.25) else "snare" if b["snare"] > 0.25 else ""
    return {"sections": sections, "beats": beats, "times": times, "bar": bar}


def section(music, t):
    s = structure(music)["sections"]
    return next((x for x in s if x["a"] <= t < x["b"]), s[-1])


def accent(music, t, tolerance=0.075):
    """The beat at t: {"grade", "drum", "turn", "off"}. Between two beats the grade is -1."""
    st = structure(music)
    if not st["times"]:
        return {"grade": -1, "drum": "", "turn": False, "off": 9.0}
    j = bisect.bisect(st["times"], t)
    j = min((k for k in (j - 1, j) if 0 <= k < len(st["times"])), key=lambda k: abs(st["times"][k] - t))
    b, off = st["beats"][j], t - st["times"][j]
    if abs(off) > tolerance:
        for o in music["onsets"]:                           # a loud drum off the grid is still a drum
            if o["band"] != "hat" and abs(o["t"] - t) < 0.05 and o["s"] > 0.6:
                return {"grade": BEAT, "drum": o["band"], "turn": False, "off": t - o["t"]}
        return {"grade": -1, "drum": "", "turn": False, "off": off}
    return {"grade": b["grade"], "drum": b["drum"], "turn": b["turn"], "off": off}


def story(music, a, b):
    """One line about the part of the song an edit uses."""
    parts = [s["kind"] for s in structure(music)["sections"] if s["b"] > a + 0.4 and s["a"] < b - 0.4]
    return ", ".join(k for i, k in enumerate(parts) if not i or parts[i - 1] != k)
