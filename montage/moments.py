"""What happens in the shots, and how much each moment is worth.

The detectors give single hits. An editor sees "a double tap", "the third pop in a row", "the kill that ends a long chain".
This file makes that step. A weight from 0 to 1 says how much attention a moment deserves; the detector's own confidence
lowers it, so a guess never gets the treatment of a proven kill."""
import numpy as np

from . import song

# (word in the event type, base weight), first match wins
DEATH = "player death"                                      # you died: the moment counts like a kill, but it is shown without any effect
KINDS = {"kill": 0.80, "death": 0.10, "chain": 0.52, "triple": 0.48, "double": 0.38, "anchor": 0.30, "totem": 0.34, "explosion": 0.26,
         "crystal": 0.15, "marked": 0.66, "flick": 0.24, "shot": 0.08}


def decisive(e):
    """What a shot is built around: a kill, or your own death."""
    return "kill" in e["type"] or e["type"] == DEATH


def name(e):
    t = e["type"]
    if t == DEATH:
        return "death"
    if "kill" in t:
        return "kill"
    if "marked" in t:
        return "marked"
    if "pop" in t:
        return "totem"
    if e.get("chain", 1) >= 4:
        return "chain"
    if "anchor chain" in t:                                 # two anchors are worth a double tap, three a triple
        return {2: "double", 3: "triple"}.get(e.get("chain", 1), "anchor")
    return next((k for k in KINDS if k in t), "crystal" if "hit" in t else "shot")


def path(m, src, x, y, seconds=0.7, step=1 / 30):
    """Where a point of the world is on the screen while the camera turns, or None once it leaves the picture.
    Uses the measured camera movement. Good for about half a second, which is all the masked effects need."""
    dt, dx, dy = m.get("motion_dt") or 1 / 60, m.get("dx") or [], m.get("dy") or []
    out, k = [[round(x, 3), round(y, 3)]], int(src / dt)
    for i in range(1, int(seconds / step) + 1):
        a, b = k + int((i - 1) * step / dt), k + int(i * step / dt)
        if b >= len(dx):
            break
        x += sum(dx[a:b]) * dt
        y += sum(dy[a:b]) * dt
        if not (-0.05 < x < 1.05 and -0.05 < y < 1.0):
            break
        out.append([round(x, 3), round(y, 3)])
    return out


def camera(m, src, span=0.16):
    """Turning speed (screen widths per second) just before a moment. Its direction makes a natural direction for a knock."""
    dt, dx, dy = m.get("motion_dt") or 1 / 60, m.get("dx") or [], m.get("dy") or []
    a, b = int(max(0, src - span) / dt), int(src / dt) + 1
    if a >= len(dx):
        return 0.0, 0.0
    return float(np.mean(dx[a:b])), float(np.mean(dy[a:b]))


def around(m, src):
    """(brightness just before the hit, how much the game itself lights up on it, was it measured). One number for a whole
    recording cannot tell a dark pit from the sky, and a totem or lava burst needs no second flash on top."""
    usual, lum, dt = (m.get("levels") or [0, 255, 110, 80])[2], m.get("lum"), m.get("motion_dt") or 1 / 60
    if not lum:
        return usual, 0.0, False
    part = lambda a, b: [v for v in lum[max(0, int(round((src + a) / dt))):max(0, int(round((src + b) / dt)) + 1)] if v >= 0]
    before, after = part(-0.25, -0.08), part(-0.03, 0.10)
    if len(before) < 4 or len(after) < 3:
        return usual, 0.0, False
    base = float(np.median(before))
    return base, max(0.0, float(np.percentile(after, 85)) - base), True


def menu(m, a, b):
    """Is an inventory open at any time between a and b (recording time)?"""
    return any(x < b and y > a for x, y in m.get("inventory") or [])


def read(shots, media, music):
    """One entry per hit of the edit, in time order."""
    by_id, out = {m["id"]: m for m in media}, []
    for i, s in enumerate(shots):
        m, hits = by_id[s["media"]], s["impacts"]
        events = {round(e["t"], 3): e for e in m.get("events") or []}
        kills = [h for h in hits if "kill" in h["type"]]
        fell = [h["t"] for h in hits if h["type"] == DEATH]
        for k, h in enumerate(hits):
            e = events.get(round(h["src"], 3), {})
            kind, chain = name(h), h.get("chain", 1)
            follow = k + 1 < len(hits) and hits[k + 1].get("chain", 1) > chain       # the chain goes on after this hit
            w = KINDS[kind]
            if kind == "kill":
                w += 0.05 * min(chain - 1, 3) + 0.05 * ("clutch" in s["tags"]) + 0.05 * bool((e.get("signs") or {}).get("body"))
                w += 0.07 * (len(kills) > 1 and h is kills[-1])                       # two or more in one shot: the last one counts most
                w += 0.04 * bool(h.get("flick") or e.get("flick"))
            elif kind == "chain":
                w += 0.05 * min(chain - 4, 3) if chain > 4 else 0
            if e.get("pop"):
                w += 0.14
            if kind == "kill" and k and hits[k - 1].get("chain", 1) == chain - 1 and events.get(round(hits[k - 1]["src"], 3), {}).get("pop"):
                w += 0.08                                   # popped and killed in one combo: what a double tap is for
            if follow and kind != "kill":
                w *= 0.8 if e.get("pop") else 0.55                                   # only the end of a chain is the statement
            sure = float(e.get("conf", 0.8))
            w *= 0.55 + 0.45 * min(sure, 1)
            acc, sec = song.accent(music, h["t"]), song.section(music, h["t"])
            lit = around(m, h["src"])
            seen = "x" in e and sure > 0.8                  # a crystal that was really located on the screen
            aim = m.get("detector") == "feed" and kind == "kill"
            x, y = (e["x"], e["y"]) if seen else (0.5, 0.5) if aim else (h.get("x", 0.5), h.get("y", 0.42))
            out.append({"shot": i, "n": k, "t": h["t"], "src": h["src"], "kind": kind, "chain": chain, "follow": follow, "pop": bool(e.get("pop")),
                        "w": round(float(min(w, 1.0)), 3), "sure": sure, "grade": acc["grade"], "drum": acc["drum"], "turn": acc["turn"],
                        "section": sec["kind"], "rel": sec["rel"], "seen": seen or aim, "x": x, "y": y,
                        "cam": camera(m, h["src"]), "last": h is hits[-1], "since": h["t"] - (hits[k - 1]["t"] if k else s["start"]),
                        "open": h["t"] - max([q["t"] for q in hits[:k] if "kill" in q["type"]] + [s["start"]]),      # room for a build-up
                        "menu": menu(m, h["src"] - 0.05, h["src"] + 0.7),      # an inventory opens over the outcome
                        "calm": any(-1.5 < h["t"] - t for t in fell),      # nothing is added around your own death; the combo before it may have effects
                        "bright": lit[0], "burst": lit[1]})
    # the best moments of this edit, best first: they get the room, the others support them
    order = sorted((x for x in out if not x["calm"] and (x["kind"] in ("kill", "marked") or x["w"] >= 0.5)), key=lambda x: -(x["w"] + 0.05 * x["grade"] + 0.1 * (x["grade"] == song.DROP)))
    if not order:                                           # clips without a kill: the hit every shot was placed on the music with
        best = {}
        for x in out:
            if x["calm"]:
                continue
            off = abs(x["t"] - shots[x["shot"]]["main"])
            if x["shot"] not in best or off < best[x["shot"]][0]:
                best[x["shot"]] = (off, x)
        order = sorted((x for _, x in best.values()), key=lambda x: -(x["w"] + 0.05 * x["grade"]))
    for r, x in enumerate(order):
        x["rank"] = r
    return out
