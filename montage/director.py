"""Plans what happens on top of the cuts, for the whole edit at once, before anything is rendered.

1. moments.py says what happens and what it is worth; song.py says what the music does there.
2. Attention is shared out: one best moment, some kills that earned a treatment, small accents, and moments that are left
   alone on purpose. How much of each is the approach of the style.
3. Every treatment is chosen by weighing: does this style like it, does it suit the moment and the music, how long ago and
   how often was it used, does it differ from the one before, and is it affordable right now.
4. Time: slow motion and freeze frames, only after the action is over (or before it begins). Never faster than recorded.
5. review.py checks the finished timeline and corrects it.

The same project, style and seed always give the same edit. Another seed gives another one, and remembers what the last
versions looked like so that it does something else."""
import itertools
import math
import random
import zlib

from . import approach, effects, fx, moments, song

BURST = 14                                                  # so much brighter (0 to 255, whole picture) a hit has to make the recording to count as a flash
HIDES = {"blackout", "dim", "outline_build", "lens"}        # build-ups that cover the fight: they wait until the hit before is over
COVERS = {"veil", "defocus", "overburn", "flash", "slices", "lens", "radial", "echo", "mono_hold", "flicker", "smash", "mosaic", "mirror", "stutter", "heat", "tile", "shatter", "vhs", "rgbtime", "solar", "vortex"}      # nobody can read the next hit through these
GUARD = 0.04                                                # slow motion begins on the last hit: its own picture is still at real speed
CLEAR = 0.28                                                # real speed must be back this long before the first hit
SOFT = {"build": 0.75, "intro": 0.7, "quiet": 0.6, "breakdown": 0.6, "outro": 0.7, "groove": 0.9, "high": 1.0, "drop": 1.1}


def philosophy(style):
    """How this style thinks. Auto thinks the same way, but says less: good fight edits leave nearly every hit alone."""
    ph = approach.ALL[style["approach"]]
    if style.get("spare"):
        ph = {**ph, "density": min(1.0, 1.1 * ph["density"]), "small": 0.2 * ph["small"], "rest": 1.1 * ph["rest"], "pulse": 0.0}
    much = style.get("amount", 1)                           # what you said about the number of effects, see taste.py
    return ph if much == 1 else {**ph, "density": min(1.0, much * ph["density"]), "small": min(1.0, much * ph["small"]), "rest": ph["rest"] / much}


def spare(cues, level):
    """One clear thing per kill. Only the best moment may combine a few."""
    if level == "hero":
        return cues[:3]
    hit = [c for c in cues if c["fx"] not in fx.BEFORE and c["fx"] != "drift"]
    return (hit or cues)[:1]


# ---------- time ----------

def quiet_after(s, m, end):
    """No hit, totem or item use between the last hit of the shot and `end` (recording time)."""
    last = s["impacts"][-1]["src"]
    return not any(last + 0.05 < e["t"] < end for e in m.get("events") or [] if e.get("on", True))


def slowest(m):
    """How slow a recording may get before it looks like lag: it depends on how many real pictures there are."""
    g = m.get("grid_fps", 60)
    return 0.25 if g >= 200 else 0.45 if g >= 100 else 0.6


def pace(m):
    """Average speed of a slowed ending at its slowest: this much of the song time is needed as footage."""
    return 0.14 + 0.86 * slowest(m)


def glide(t0, t1, v0, v1):
    """Speed keys from v0 to v1 without a kink at either end."""
    return [[t0 + u * (t1 - t0), v0 + (v1 - v0) * u * u * (3 - 2 * u)] for u in (0, 0.25, 0.5, 0.75, 1)]


def slow_out(kind, g, end, depth):
    """Speed keys [song time, speed] from g to the end of a shot. All shapes start at real speed and never exceed it."""
    n = end - g
    if kind == "settle":                                    # slows down and stays slow
        x = g + min(0.28, 0.4 * n)
        return glide(g, x, 1.0, depth) + [[end, depth]]
    if kind == "brake":                                     # loses speed until the very end, for a fade or a melt
        return glide(g, end, 1.0, depth)
    if kind == "breath":                                    # slow for a moment, back to real speed for the cut
        return glide(g, g + 0.4 * n, 1.0, depth) + glide(g + 0.6 * n, end, depth, 1.0)
    stop, on = min(0.36, 0.45 * n), max(depth, 0.45)        # freeze: stands still, then moves on slowly
    return [[g, 1.0], [g + 0.035, 0.0], [g + stop, 0.0]] + glide(g + stop + 0.01, min(end, g + stop + 0.35), 0.0, on)[1:] + ([[end, on]] if end > g + stop + 0.36 else [])


def travelled(keys, a, b):
    """Seconds of recording that pass between song times a and b."""
    from . import planner
    return float(planner.elapsed(keys, b) - planner.elapsed(keys, a))


def sinks(shots, media, music, want):
    """The kill in front of sliding clips gets time to sink into slow motion: the cut moves to a later drum. All hits stay where they are."""
    from . import planner
    by_id = {m["id"]: m for m in media}
    for p, s in zip(shots, shots[1:]):
        g = p["impacts"][-1]["t"] + GUARD
        m, done = by_id[p["media"]], p["impacts"][-1]["src"] + GUARD
        walls = [a - 0.04 for a, b in (m.get("inventory") or []) + (m.get("blocked") or []) if b > done] + [d - 0.05 for d in m.get("deaths") or [] if d > done]
        have = min([p.get("limit", 9e9), m["duration"] - 0.06] + walls) - done
        if s["trans"]["kind"] != "stack" or p.get("calm") or p.get("locked") or s.get("locked") or s["end"] and p["end"] - g >= 0.55 or have < 0.3:
            continue
        ways = [t for t, _ in planner.drums(music, 0.3) if g + 0.42 <= t <= min(g + 0.95, g + have / 0.55, s["impacts"][0]["t"] - 1.4)]
        if ways:
            t = min(ways, key=lambda t: abs(t - g - want))
            s["src"], s["start"], p["end"] = round(s["src"] + t - s["start"], 5), t, t


def timing(shots, media, music, styles, found, seed, sink=None):
    """Choose where time slows down. A shot whose outcome is longer than its footage has to; the others may."""
    by_id, rng = {m["id"]: m for m in media}, random.Random(seed * 101 + 7)
    last_kind, freezes, last_freeze, deep = None, 0, -99.0, bool(seed % 2)
    allowed = max(1, round(len(shots) / 6))
    best = min((x for x in found if "rank" in x and not x["calm"]), key=lambda x: x["rank"], default={"shot": None})["shot"]      # some styles slow down for this kill only
    for i, s in enumerate(shots):
        if s.get("calm") and not s["ov"].get("tempo"):
            continue                                        # your own death: at the speed it was recorded, from start to end
        m, ph, wish = by_id[s["media"]], philosophy(styles[i]), s["ov"].get("tempo")
        amount, nxt = 0.0 if wish == "real" else styles[i]["velocity"], shots[i + 1] if i + 1 < len(shots) else None
        wish, plain = (None, True) if wish == "real" else (wish, False)
        g, end, dice, dice_in = s["impacts"][-1]["t"] + GUARD, s["end"], rng.random(), rng.random()
        tilt = {k: rng.uniform(0.8, 1.25) for k in ("settle", "breath", "brake", "freeze")}
        room, done = end - g, s["impacts"][-1]["src"] + GUARD
        have = min(s.get("limit", 9e9), m["duration"] - 0.06) - done       # footage that may still be shown
        blend = s_blend(nxt, styles[i + 1]) if nxt else 0.0
        slides = bool(nxt) and nxt["trans"]["kind"] == "stack" and amount > 0.05      # the kill sinks into slow motion, then the other clips slide in
        need = room > have + 1e-3                           # the plan counts on slow motion here
        if need or (amount > 0.05 or wish) and room > (0.15 if wish else 0.75 if not slides else 0.3 if sink else 0.4) and (slides or quiet_after(s, m, done + min(have, room))):
            top = max((x for x in found if x["shot"] == i), key=lambda x: x["w"])
            want = amount * (ph["time"]["out"] + styles[i].get("patience", 0)) * (1.15 if top.get("rank", 9) < 2 else 1.0) * (0.7 if i and shots[i - 1].get("tempo") else 1.0)
            if need or wish or slides or (i == best if ph["time"].get("best") else nxt is None and amount > 0.2 or (i * 0.618 + dice) % 1 < want):
                kinds = {"settle": 1.0, "breath": 0.7 if nxt and room > 0.9 else 0, "brake": 1.6 if nxt is None or blend else 0.4, "freeze": 0.0}
                if styles[i]["freeze"] and ph["time"]["freeze"] >= 0.3 and freezes < allowed and room > 0.62 and nxt and top["section"] not in song.QUIET and g - last_freeze > 7 and top["w"] > 0.7:
                    kinds["freeze"] = 3.0 * ph["time"]["freeze"] * amount
                if last_kind in kinds:
                    kinds[last_kind] *= 0.3
                kind = wish if wish in kinds else max(kinds, key=lambda k: kinds[k] * tilt[k])
                depth = min(0.9, ph["time"]["depth"] ** min(max(amount, 0.5), 1.4))
                if not wish:
                    deep = not deep
                    depth = depth * (0.82 if deep else 1.28)
                low = slowest(m)
                depth, gone = min(0.6, max(low, depth)), end        # milder than this does not read as slow motion
                for n in range(60):                         # slow enough for the footage that is left
                    keys = slow_out(kind, g, gone, depth)
                    if travelled(keys, g, gone + blend) <= have or depth <= low + 1e-3 and travelled(keys, g, gone) <= have:
                        break
                    if depth > low + 1e-3:
                        depth = max(low, depth * 0.92)
                    elif kind != "settle" and not wish:     # the shape that needs the least footage
                        kind = "settle"
                    elif nxt is None and gone > g + 0.3:    # nothing left to show: the picture leaves early, the song ends on black
                        gone = max(g + 0.3, gone - 0.04)
                    else:
                        depth *= 0.9
                if gone < end:
                    keys, s["dark"] = keys + [[gone + 0.01, 0.0], [end, 0.0]], round(gone, 5)
                s["rate"], s["tempo"] = [[round(t, 5), round(max(v, 0.0), 4)] for t, v in keys], kind
                last_kind = kind
                if kind == "freeze":
                    freezes, last_freeze = freezes + 1, g
        # a clip may glide in, if there is time before its first hit
        free = s["impacts"][0]["t"] - CLEAR - s["start"]
        if i and amount > 0.05 and not wish and not plain and s["trans"]["kind"] not in ("cut", "dip") and free > 0.3 and (i * 0.382 + dice_in) % 1 < amount * ph["time"]["in"]:
            n = min(0.45, free)
            s["rate"] = [[round(t, 5), round(v, 4)] for t, v in glide(s["start"], s["start"] + n, max(0.5, slowest(m)), 1.0)] + s.get("rate", [])
            s["glide"] = True


def s_blend(nxt, style):
    return style["melt"] if nxt and nxt["trans"]["kind"].split()[0] in OVERLAP else 0.0


# ---------- transitions ----------

OVERLAP = effects.OVERLAP
MOVES = ("whip", "slide", "wipe", "push", "warp")


def joins(shots, media, music, styles, seed, avoid, past=()):
    """How every clip hands over to the next. The answer comes from both pictures, the song and what was used before."""
    from . import planner
    by_id, rng = {m["id"]: m for m in media}, random.Random(seed * 977 + 3)
    used, last, last_way = {}, None, None
    since = 9
    if shots:
        shots[0]["trans"] = {"kind": "cut", "power": 0, "why": "opening"}
    for i in range(1, len(shots)):
        p, s, style = shots[i - 1], shots[i], styles[i]
        ph = philosophy(style)
        a, b = by_id[p["media"]], by_id[s["media"]]
        ax, ay = planner.motion(a, planner.src_end(p) - 0.18, 0.18)
        bx, by = planner.motion(b, planner.src_start(s), 0.18)
        fa, fb = math.hypot(ax, ay), math.hypot(bx, by)
        along = (ax * bx + ay * by) / (fa * fb) if fa > 0.3 and fb > 0.3 else 0
        x, y = (ax + bx, ay + by) if max(fa, fb) > 0.2 else ((1, 0) if (i + seed) % 2 else (-1, 0))
        way = ("left" if x < 0 else "right") if abs(x) >= abs(y) else ("up" if y < 0 else "down")
        if way == last_way and along < 0.6:
            way = {"left": "right", "right": "left", "up": "down", "down": "up"}[way]
        here, before = song.section(music, s["start"] + 0.1), song.section(music, s["start"] - 0.4)
        beat = song.accent(music, s["start"], 0.1)
        change = here is not before
        first = s["impacts"][0]["t"] - s["start"]
        mine = style["transitions"]                         # what the template names counts most, then the taste of its approach
        taste = {k: v * (1.0 if k in mine or k == "cut" else 0.7) for k, v in ph["joins"].items()}
        for k in mine:
            if k != "cut":
                taste.setdefault(k, 0.8)
        lead = mine[0] if mine[0] != "cut" else None        # the first one a template names is its handwriting
        if lead:
            taste[lead] *= 1.8
        if style["trans"] < 0.05:
            taste = {"cut": 1.0}
        elif p.get("calm"):                                 # out of your own death: a clean cut or a quiet blend
            taste = {"cut": 1.0, "dissolve": 0.5, "dip": 0.4, **({"iris": 1.6} if "iris" in ph["joins"] else {})}
        else:
            taste["cut"] = taste.get("cut", 0.5) * (0.5 + 1.1 * style["cuts"])
        taste = {k: v * (1 if k == "cut" else style["often"]) for k, v in taste.items() if k not in style["no_joins"] and (k == "cut" or style["often"] > 0.02)}
        taste = {k: v * style.get("likes_join", {}).get(k, 1) for k, v in taste.items()}
        if "stack" in taste and ph.get("slides"):           # once in an edit, where there is time for two other fights in it
            taste["stack"] *= 4 if first >= 1.3 and not used.get("stack") else 0
        for back, e in enumerate(past[:3]):                 # the arrangements before this one: something else now
            for k in set(taste) & set(e.get("joins") or ()) - {"cut", "stack"}:
                taste[k] *= 1 - 0.5 * 0.6 ** back
        score = {}
        for k, v in taste.items():
            if k != "cut" and first < max(style["span"], 0.12) + 0.06:       # it would still be running on the first hit
                continue
            w = v * ((0.65 if k == lead else 0.45) ** used.get(k, 0) if k != "cut" else 0.8 ** max(0, 3 - since)) * (0.12 if k == last and k != "cut" else 1)
            if k in ("whip", "slide", "wipe", "warp"):
                w *= 1.9 if along > 0.6 else 0.5 if along < -0.4 else 1.0 if max(fa, fb) > 0.35 else 0.45
            if k in ("dissolve", "dip", "flare"):
                w *= 1.7 if here["kind"] in song.QUIET or here["kind"] == "build" else 0.65 if here["kind"] in ("drop", "high") else 1
            if k in ("zoom", "spin", "flash", "whip", "warp", "rgb", "glitch", "blink"):
                w *= 1.4 if beat["grade"] >= song.MAJOR else 0.55 if here["kind"] in song.QUIET else 1
            if k in ("zoom", "spin") and used.get("zoom", 0) + used.get("spin", 0) >= max(1, round(len(shots) / 6)):
                w *= 0.1                                    # a zoom between two clips stays something special
            if k in ("dip", "iris"):
                w *= 1.8 if change and here["energy"] < before["energy"] else 0.5
            if k in ("flash", "flare"):
                w *= 1.5 if change and here["energy"] > before["energy"] else 0.7
            if k != "cut" and first < 0.35:                  # the next hit comes at once: get out of its way
                w *= 0.25
            if k == "ring" and first < 0.72:
                continue
            if k == "stack" and first < 1.1:                # one small picture for a blink is no slide
                continue
            if k in ("dip", "dissolve", "iris") and first < 0.55:
                w *= 0.3
            if k == "cut" and since >= 3:
                w *= 0.55 if "cut" in mine else 0.3         # four hard cuts in a row are enough, unless the style asks for them
            if avoid and i < len(avoid) and avoid[i] == k and k != "cut":
                w *= 0.45                                   # the version before did exactly this here
            score[k] = w * rng.uniform(0.75, 1.3)
        k = max(score, key=score.get)
        chosen = s["ov"].get("transition")
        if chosen:
            s["trans"] = {"kind": chosen, "power": 0 if chosen == "cut" else 0.9, "why": "your choice"}
            k = chosen.split()[0]
        elif k == "cut":
            s["trans"] = {"kind": "cut", "power": 0, "why": "the song turns here, a hard cut says it" if change else "clean cut on the beat"}
        else:
            why = "both cameras turn the same way" if along > 0.6 and k in MOVES else "a new part of the song" if change else \
                "calm passage" if here["kind"] in song.QUIET else "strong beat" if beat["grade"] >= song.MAJOR else "taste of the style"
            if k == "wipe" and way in ("up", "down"):
                way = "left" if x < 0 else "right"
            if k == "warp":                                 # goes the way the camera turns, also across
                way = f"{'up' if y < 0 else 'down'} {'left' if x < 0 else 'right'}" if min(abs(x), abs(y)) > 0.5 * max(abs(x), abs(y), 1e-6) else way
            s["trans"] = {"kind": f"{k} {way}" if k in MOVES else k, "power": 1.0, "why": why}
            last_way = way
        used[k] = used.get(k, 0) + 1
        since = since + 1 if k == "cut" else 0
        last = k


def overlaps(shots, media, styles, music):
    """Blends need footage behind the end of the old clip, and have to be over before the next hit builds up."""
    from . import planner
    by_id, taken = {m["id"]: m for m in media}, []
    for i in sorted(range(1, len(shots)), key=lambda i: shots[i]["trans"].get("why") != "your choice"):      # yours first: they get the best looks into other fights
        p, s = shots[i - 1], shots[i]
        if s["trans"]["kind"].split()[0] not in OVERLAP:
            continue
        most = behind(p, by_id)
        kind, lead = s["trans"]["kind"], s["impacts"][0]["t"] - s["start"]
        d = min({"frame": 0.46, "iris": 1.25}.get(kind, styles[i]["melt"]), most, (lead - 0.05) / 0.62 if kind == "iris" else lead - (0.08 if kind in ("frame", "stack") else 0.22))      # the first hit is inside the open circle
        if kind == "stack":
            for least in (0.55, 0.3):                       # in a quiet part of the song the soft drums count too
                enters, grow = stages([t - s["start"] for t, _ in planner.drums(music, least)], lead)
                if len(enters) > 1:
                    break
            extra = spares(shots, media, i, enters, taken) if most >= 0.25 and len(enters) > 1 else []
            if extra and len(extra) < len(enters) - 1:
                enters = enters[:len(extra)] + enters[-1:]
                extra = [{**x, "t": round(t, 4), "len": round(e - t + 0.4, 4)} for x, t, e in zip(extra, enters, enters[1:])]
            if most < 0.25 or grow < 0.28 or not extra and "why" in s["trans"] and s["trans"]["why"] != "your choice":                  # the old clip is pulled away early: a little footage is enough. Too short to be seen as small pictures: no
                s["trans"]["kind"], d = "push up", min(styles[i]["melt"], most, lead - 0.22)
            else:
                taken += extra
                s["trans"].update(grow=round(grow, 4), last=round(enters[-1], 4) if extra else 0.0, slides=extra)
                d = grow + 0.3
        if kind == "ring":                                  # the camera is through on a drum
            last = min(lead - 0.06, 1.3)
            d = min([t - s["start"] for t, _ in planner.drums(music, 0.55) if 0.64 <= t - s["start"] <= last] or [min(last, 1.15)], key=lambda t: abs(t - 1.15)) if most >= 0.25 and last >= 0.64 else 0
        if s["trans"].get("why") == "your choice" and kind not in ("iris", "stack", "ring", "portal") and most >= 0.2 and d < 0.42:      # you want to see it: the old clip runs out slower behind it
            d = max(d, min(0.42, lead - 0.12))
            s["trans"]["hold"] = round(min(most, d), 4)
        if d < 0.1:
            s["trans"] = {"kind": "cut", "power": 0, "why": "no room to blend the two clips"}
        else:
            s["trans"]["span"] = round(d, 4)
            if s["trans"]["kind"] in ("stack", "ring"):
                s["trans"]["hold"] = round(min(most, d), 4)


def stages(heard, lead):
    """Sliding clips: ([when a clip slides in], when the last one starts to fill the screen), all on drums, over before the first hit. heard: drums, counted from the cut."""
    want = min(lead - 0.24, 2.2)
    grow = min([t for t in heard if 0.28 <= t <= min(lead - 0.18, 2.3) and abs(t - want) < 0.3] or [want], key=lambda t: abs(t - want))
    for n in range(min(2, int(grow / 0.42) - 1), 0, -1):    # as many clips as have the time to stop and play for a moment
        want = [grow * x for x in {1: (0.55,), 2: (0.45, 0.69)}[n]]      # the first one stays longest, the clip itself is the third
        fits = [c for c in itertools.combinations(sorted(t for t in heard if 0.38 <= t <= grow - 0.38), n)
                if all(b - a >= 0.38 for a, b in zip(c, c[1:])) and all(abs(t - x) < 0.3 for t, x in zip(c, want))]
        if fits:
            return [0.0, *min(fits, key=lambda c: sum(abs(t - x) for t, x in zip(c, want)))], grow
    return [0.0], grow


def spares(shots, media, i, enters, taken):
    """Short looks into other fights for the sliding clips: hits of your recordings that the edit does not show anywhere else. Never a kill, that would give it away."""
    from . import planner, shape
    who = {m["id"]: m.get("same_as", m["id"]) for m in media}
    shown = {}
    for s in shots:
        shown.setdefault(who[s["media"]], []).append((s["media"], planner.src_start(s) - 0.15, planner.src_end(s) + 1.05))
    near, found = {who[s["media"]] for s in shots[max(i - 1, 0):i + 1]}, []
    need = max(b - a for a, b in zip(enters, enters[1:])) + 0.4
    for m in media:
        mine = shown.get(who[m["id"]], [])
        if not m.get("path") or any(o != m["id"] for o, _, _ in mine) or who[m["id"]] != m["id"] and not mine:
            continue                                        # another copy of this recording is in the edit
        walls = [tuple(x) for x in (m.get("blocked") or []) + (m.get("inventory") or [])] + [(d - 0.1, 9e9) for d in m.get("deaths") or []] + [(a, b) for _, a, b in mine]
        walls += [(x["src"], x["src"] + x["len"]) for x in taken if x["media"] == m["id"]]
        hits = [e for e in m.get("events") or [] if e.get("on", True) and e["type"] != "own totem pop"]
        for e in hits:
            a = e["t"] - 0.14
            quick = [x for x in hits if 0 <= x["t"] - e["t"] < 0.75 and x["type"] not in ("impact", "totem pop")]
            fast = [x for x in quick if "anchor" not in x["type"]]
            if len(fast) < 2 and len(quick) < 3:
                continue                                    # one hit by itself, or an anchor placed somewhere, is not worth a look: a combo is
            if moments.decisive(e) or a < 0.05 or a + need > m["duration"] - 0.1 or any(p < a + need and q > a for p, q in walls):
                continue
            if any(moments.decisive(k) and a < k["t"] < a + need for k in m["events"]):
                continue
            found.append((who[m["id"]] in near, -0.5 * (len(quick) + len(fast)), m["id"], a))
    from concurrent.futures import ThreadPoolExecutor
    path, tries, out = {m["id"]: m.get("path") for m in media}, [], []
    for x in sorted(found):                                 # the strongest moments of every recording are looked at
        if sum(x[2] == y[2] for y in tries) < 3 and len(tries) < 24:
            tries.append(x)
    edge = [(shots[i - 1]["media"], max(planner.src_end(shots[i - 1]) - 0.5, 0.0), 0.45), (shots[i]["media"], planner.src_start(shots[i]), 0.45)]
    with ThreadPoolExecutor(3) as pool:
        looks = list(pool.map(lambda x: shape.glance(path[x[0]] or "", x[1], x[2]), [(k, a, 0.9) for _, _, k, a in tries] + edge))
    before, after = looks[-2][2], looks[-1][2]
    apart = lambda p, q: min(math.dist(p, q) / 30, 1.0)
    for n in range(len(enters) - 1):                        # the enemy in clear view, no wall of obsidian, another place than in the pictures next to it, and another recording
        can = [(look[0] - 5 * max(look[1] - 0.2, 0) + 0.8 * apart(look[2], before) + 0.5 * apart(look[2], after) * (n == len(enters) - 2) - 0.6 * x[1] - 0.4 * x[0], x, look)
               for x, look in zip(tries, looks) if all(x[2] != y["media"] for y in out)]
        if not can:
            break
        _, x, look = max(can, key=lambda c: c[0])
        out.append({"media": x[2], "src": round(x[3], 4)})
        before = look[2]
    return [{**x, "t": round(t, 4), "len": round(e - t + 0.4, 4)} for x, t, e in zip(out, enters, enters[1:])]


# ---------- treatments ----------

class Memory:
    """What the edit has already shown."""

    def __init__(self, avoid, recent=None):
        self.recent = recent                                # what your last edits looked like, newest first. None: not asked to care
        self.ideas, self.effects, self.families, self.spent = [], [], [], []
        self.looks, self.curve = [], None                   # what was seen, and the last curve of a movement
        self.lean = {}                                      # what this version of this style likes to show, see character
        self.zoomed = set()                                 # shots that zoom already, see treat
        self.avoid = avoid or {}

    def count(self, k):
        return sum(e == k for _, e in self.effects)

    def last(self, k):
        return max((t for t, e in self.effects if e == k), default=-99.0)

    def load(self, t, span=4.0):
        return sum(c for at, c in self.spent if t - span < at <= t)

    def add(self, t, idea, parts):
        self.ideas.append((t, idea))
        self.families.append({fx.FAMILY[f] for f, _, _ in parts})
        self.looks.append((t, fx.look(parts)))
        for f, _, _ in parts:
            self.effects.append((t, f))
            self.spent.append((t, fx.FX[f][1]))


def weigh(idea, x, ph, memory, level, style, rng, freeze):
    """How well an idea suits this moment right now, 0 if it is out of the question."""
    kind, parts = fx.IDEAS[idea]
    if kind != level:
        return 0.0
    like = [ph["like"].get(f, 0) * style["taste"].get(f, 1) for f, _, _ in parts]
    if min(like) <= 0.0 and level != "hero":
        return 0.0
    v = 0.65 * max(like) + 0.35 * sum(like) / len(like)
    for f, _, _ in parts:
        family, cost, rest, located = fx.FX[f]
        if located and not x["seen"]:
            return 0.0                                      # no mask without a position that was really measured
        ago = x["t"] - memory.last(f)
        if ago < rest:
            return 0.0
        n = memory.count(f)
        v *= 0.62 ** n if family != "release" else 0.85 ** n        # every use makes the next one less likely
        v *= 0.55 + 0.45 * min((ago - rest) / 6, 1)
    names = [i for _, i in memory.ideas]
    v *= 0.18 ** names.count(idea)
    now = {fx.FAMILY[f] for f, _, _ in parts}
    mine = fx.look(parts)                                   # a viewer sees looks, not names: three kinds of zoom are the same thing
    near = sorted(memory.looks, key=lambda q: abs(q[0] - x["t"]))
    for back, (_, seen) in enumerate(near):
        v *= 1 - 0.9 * max(0.0, fx.alike(mine, seen) - 0.12) / 0.88 * 0.72 ** back
    if memory.lean and mine:
        v *= math.exp(sum(memory.lean.get(k, 0) * q for k, q in mine.items()) / sum(mine.values()))
    if x.get("join") and x["t"] - x["join"][1] < 2.0:       # the transition just did the same thing
        v *= 1 - 0.6 * fx.alike(mine, fx.JOINS.get(x["join"][0], {}))
        v *= 0.4 if any(x["join"][0] in fx.KNOWN[f]["not_after"] for f, _, _ in parts) else 1
    if "target" in x:                                       # small moments get small ideas, the peak a large one
        v *= math.exp(-((sum(fx.FX[f][1] for f, _, _ in parts) - (0.5 + 1.5 * x["target"])) / 1.1) ** 2) if level == "major" else 1
    if memory.recent is not None:                           # Automatic: something else than in your last edits
        mine = {f for f, _, _ in parts if f != "drift"}
        for back, e in enumerate(memory.recent[:6]):
            if idea in e["ideas"]:
                v *= 1 - 0.75 * 0.78 ** back
            if mine and back < 3:
                v *= 1 - 0.4 * 0.6 ** back * len(mine & set(e["effects"])) / len(mine)
        if mine & {"drain", "mono_hold"}:                   # taking the colours away is a rare thing
            v *= 0.55
    quiet = x["section"] in song.QUIET
    soft = {"release", "tension", "glow", "frame"}
    if quiet:
        v *= 1.35 if now <= soft | {"zoom", "light"} else 0.6
    part = "quiet" if quiet else x["section"]
    fits = [fx.KNOWN[f]["sections"].get(part, 1.0) * fx.KNOWN[f]["drums"].get(x["drum"], 1.0) for f, _, _ in parts]
    v *= 0.6 * max(fits) + 0.4 * sum(fits) / len(fits)      # knowledge/effects.json
    if x["section"] == "build" and "tension" not in now:
        v *= 0.8
    if x["bright"] > 120 and now & {"light"}:
        v *= 0.6                                            # sand and sky have no headroom for more light
    if x["bright"] < 60 and now & {"tension"} and any(f in ("dim", "blackout") for f, _, _ in parts):
        v *= 0.7                                            # a dark arena is dark already
    if x["bright"] < 70 and any(f == "spotlight" for f, _, _ in parts):
        v *= 0.12                                           # darkening a dark arena only hides what is left of them
    if math.hypot(*x["cam"]) > 1.2 and any(f in ("kick", "radial", "echo") for f, _, _ in parts):
        v *= 1.3                                            # the camera is moving fast: go with it
    lights = now & {"light", "glow"}
    if lights and x["burst"] > BURST:                       # the game flashes by itself here: movement or nothing, no second light
        v *= 0.25
    elif lights and x["pop"]:
        v *= 1.3
    if idea == "steps":
        v *= 2.2 if x["chain"] >= 3 else 0.9 if x["chain"] == 2 else 0
    for f, _, o in parts:
        if f in fx.BEFORE:                                  # is there time to build it up? Darkness may not swallow an earlier hit
            n, room = o.get("len", fx.LENGTH[f]), x["since"] - 0.05 if f in HIDES else x["open"] - 0.1
            if idea == "zayy_drain" and f == "drain":       # without colour a hit can still be seen
                room = 9.0
            if f == "blackout" and o.get("v") == 1:        # gets dark evenly: an earlier hit in its first half is still seen well
                room = 1.6 * x["since"]
            if f == "close_in":                             # the light is still wide open in its first half: the hit before may lie there
                n, room = 0.1, 1.0 if 2 * x["since"] >= 0.27 else 0.0
            v *= 1.0 if room > 0.8 * n else 0.35 if room > 0.4 * n else 0.0
    if (idea in fx.FREEZES) != bool(freeze) and level == "hero":
        v *= 0.5
    if memory.avoid.get(x["key"]) == idea:
        v *= 0.25                                           # the last version did this here
    return v * rng.uniform(0.82, 1.22)


def stands(idea, st):
    """False for an idea that lives from its shake, where shaking is turned down: only its dark moment would be left."""
    return st["force_shake"] >= 0.45 or any(fx.FAMILY[f] != "shake" and f not in fx.BEFORE and f != "after" for f, _, _ in fx.IDEAS[idea][1])


def cues_for(idea, x, shot, m, strength, style, memory, rng):
    """The idea, written out for one moment: directions from the camera, positions from the hit, lengths that fit the shot."""
    from . import planner
    out, parts = [], fx.IDEAS[idea][1]
    cx, cy = x["cam"]
    fast = math.hypot(cx, cy)
    away = math.atan2(cy, cx) if fast > 0.25 else math.atan2(x["y"] - 0.5, x["x"] - 0.5) if x["seen"] and abs(x["x"] - 0.5) + abs(x["y"] - 0.5) > 0.08 else rng.choice((0, math.pi, math.pi / 2, -math.pi / 2, 0.8, 2.4))
    sign = 1 if (cx if abs(cx) > 0.1 else x["x"] - 0.5 or rng.uniform(-1, 1)) > 0 else -1
    walk = moments.path(m, x["src"], x["x"], x["y"]) if x["seen"] else None
    before, after = x["t"] - shot["start"], shot["end"] - x["t"]
    if shot.get("calm"):                                    # over before you die
        after = min(after, shot["impacts"][-1]["t"] - 0.4 - x["t"])
    for f, p, o in parts:
        family = fx.FAMILY[f]
        if f in style["off"]:
            continue
        gain = style["force_shake"] * style["g_shake"] if family == "shake" else style["force"] * style["paint"] if family in ("colour", "glow", "graphic") and f not in ("wave", "slices", "impact_frame") \
            else style["force"] * style["g_zoom"] * style["force_zoom"] if family == "zoom" or f in ("creep", "drift") \
            else style["force"] * (style["force_light"] if family == "light" else 1)
        p = p * strength * gain * rng.uniform(0.92, 1.1)
        if family in ("light", "glow") and x["burst"] > BURST:
            p *= max(0.3, 1 - (x["burst"] - BURST) / 50)    # inside a combined idea too
        if p < 0.04 or family == "shake" and p < 0.4:       # a nudge that small only looks like a mistake
            continue
        n = o.get("len", fx.LENGTH[f]) * rng.uniform(0.88, 1.14) * (1.25 if x["section"] in song.QUIET else 0.88 if x["drum"] == "kick" and family != "release" else 1) * (0.88 if fast > 1.2 else 1)
        if idea == signature(style) and f in ("blackout", "outline_build", "drain", "lens"):
            n = min(style["build_len"], 0.45 if f == "blackout" else 1.2)
        if f == "overburn" and style["burst"] > 0.1:
            n = 1.1 * style["burst_len"]
        if f in fx.BEFORE:
            n = min(n, before - 0.05) if idea == "zayy_drain" and f == "drain" else min(n, max(0.0, min(before - 0.05, 2 * x["since"] if 2 * x["since"] >= 0.27 else 0.0) if f == "close_in" else min(before - 0.05, 1.6 * x["since"]) if f == "blackout" and o.get("v") == 1 else min(before - 0.05, x["since"] - 0.05) if f in HIDES else min(before - 0.05, x["open"] - 0.1)))
            if n < 0.12:
                continue
        else:
            n = min(n, max(0.12, after - 0.03)) if f != "drift" else max(0.4, after)
            over = "kill" in shot["impacts"][x["n"]]["type"]      # after a kill only another kill counts, not a crystal that was still on its way
            follow = min((h["t"] - x["t"] for h in shot["impacts"] if h["t"] > x["t"] + 0.02 and (not over or "kill" in h["type"])), default=9.0)
            if f in COVERS and n > follow - 0.02:           # the fight goes on: out of the way before the next hit, or not at all
                n = follow - 0.02
                if n < 0.07:
                    continue
        c = {"fx": f, "t": round(x["t"], 5), "p": round(p, 3), "len": round(n, 3), "v": o.get("v", 0), "idea": idea}
        curves = fx.KNOWN[f]["curves"]
        if curves:                                          # the drum and the song decide how a movement ends
            wish = "sine" if x["section"] in song.QUIET else "expo" if x["drum"] == "kick" else "back" if x["drum"] == "snare" else "cubic"
            pool = [e for e in curves if e != memory.curve] or curves
            c["ease"] = wish if wish in pool else rng.choice(pool)
            memory.curve = c["ease"]
        if f == "kick":
            c["dir"], c["v"] = round(away, 2), rng.randrange(3)
        if f == "flicker":
            c["dir"], c["axis"] = round(away, 2), memory.count("flicker") % 3
        if f in ("flicker", "smash"):                       # how hard the picture is pushed by it
            c["push"] = 0.0 if style["force_shake"] < 0.4 else round(min(style["force_shake"], 1.2), 2)
        if f == "smash":
            c["v"] = 1 if abs(math.cos(away)) > 0.85 else 0
        if f in ("twist", "tilt", "swing"):
            c["sign"] = sign
        if x["seen"] or f in ("snap_zoom", "pull_out", "creep", "step_in", "drift"):
            c["x"], c["y"] = round(x["x"], 3), round(x["y"], 3)
        if f in ("wave", "spotlight", "outline_trace") and walk:
            c["path"] = walk
        if f == "step_in":                                  # one step for every hit of this chain
            hits = [h["t"] for h in shot["impacts"][max(0, x["n"] - x["chain"] + 1):x["n"] + 1]]
            c["gaps"] = [round(b - a, 4) for a, b in zip(hits, hits[1:])]
        out.append(c)
    if idea.startswith("zayy") and "kill" in shot["impacts"][x["n"]]["type"] and "flicker" not in style["off"] and all(c["fx"] in fx.BEFORE or c["fx"] == "after" for c in out):
        out.append({"fx": "flicker", "t": round(x["t"], 5), "p": round(min(0.95 * strength * style["force"] * style["force_light"], 1.1), 3), "len": round(min(0.34, max(0.12, after - 0.03)), 3), "v": 1,
                    "idea": idea, "dir": round(away, 2), "axis": memory.count("flicker") % 3, "push": 0.0})      # its main part had no room or is turned down: a kill never goes by without its hit
    return out


def level_out(found, ph, style, music, seed):
    """Share out the attention. Returns {index: "hero" | "major" | "minor"}; everything else stays clean."""
    out, last = {}, -99.0
    big = sorted((i for i, x in enumerate(found) if "rank" in x), key=lambda i: found[i]["rank"])
    if ph.get("only"):
        big = [i for i in big if found[i]["kind"] in (ph["only"], "marked")] or big
    if not big or ph["density"] <= 0:
        return out
    # the best moment: worth a lot, on a strong place in the song, not as the very first thing if that can be avoided
    span = max(found[-1]["t"] - found[0]["t"], 1)
    worth = lambda i: found[i]["w"] + 0.09 * max(found[i]["grade"], 0) + 0.14 * (found[i]["section"] == "drop") + 0.1 * found[i]["turn"] - 0.4 * found[i].get("menu", False) \
        + 0.1 * math.sin(math.pi * min(max((found[i]["t"] - found[0]["t"]) / span, 0), 1) ** 1.6) - (0.7 if style["build"] == "dark" else 0.12) * (found[i]["since"] < 0.5) + 0.04 * ((i * 7 + seed * 5) % 4) * (seed > 1)
    heroes = [max(big, key=worth)]
    if span > (70 if style.get("spare") else 26):                                           # a long edit has room for a second one, far away from the first
        far = [i for i in big if abs(found[i]["t"] - found[heroes[0]]["t"]) > 0.4 * span]
        heroes += [max(far, key=worth)] if far else []
    for i in heroes:
        out[i] = "hero"
    rest = [i for i in big if i not in out]
    keep = round(ph["density"] * len(big))
    for i in sorted(rest, key=lambda i: -(found[i]["w"] * SOFT[found[i]["section"]] + 0.07 * max(found[i]["grade"], 0))):
        if sum(v == "major" for v in out.values()) >= max(keep - len(heroes), 1 if len(big) > 2 else 0):
            break
        near = [abs(found[i]["t"] - found[k]["t"]) for k, v in out.items()]
        hero = [abs(found[i]["t"] - found[k]["t"]) for k in heroes]
        if min(near) < ph["rest"] or min(hero) < 1.15 * ph["rest"]:       # recovery between two statements
            continue
        out[i] = "major"
    # the last kill closes the edit: it is never thrown away
    end = max(big, key=lambda i: found[i]["t"])
    if end not in out and min(abs(found[end]["t"] - found[k]["t"]) for k in out) > 0.8 * ph["rest"]:
        out[end] = "major"
    # some hits always speak for themselves, also when every hit is a kill
    while len(out) > max(1, int(0.7 * len(found))) and any(v == "major" and i != end for i, v in out.items()):
        out.pop(min((i for i, v in out.items() if v == "major" and i != end), key=lambda i: found[i]["w"] * SOFT[found[i]["section"]] + 0.07 * max(found[i]["grade"], 0)))
    # small accents: ends of chains, pops, and the kills that got nothing big
    small = [i for i, x in enumerate(found) if i not in out and not x["calm"] and not x["follow"] and (x["w"] >= (0.2 if ph.get("ticks") else 0.3) or "rank" in x) and (x["grade"] >= song.BEAT or "rank" in x)]
    small.sort(key=lambda i: -(found[i]["w"] + 0.08 * max(found[i]["grade"], 0)))
    n = min(round(ph["small"] * (1 - style.get("fewer", 0)) * len(small)), int(0.7 * len(found)) - len(out))      # some hits always speak for themselves
    for i in small:
        if n <= 0:
            break
        if min([abs(found[i]["t"] - found[k]["t"]) for k, v in out.items() if v != "minor"] or [9]) < 0.5:
            continue
        out[i], n = "minor", n - 1
    return out


def signature(style):
    return approach.SIGNATURE.get(style["build"])


def direct(plan, media, music, look):
    """Fill a plan with transitions, speed and cues. Can be called again after any change to the shots."""
    from . import planner, review, templates
    shots, seed = plan["shots"], int(plan.get("seed") or 1)
    avoid = plan.get("avoid") or {}
    old = shots[-1].pop("front", None)                      # comes again when the edit is done, see closing
    if old:
        shots[-1]["end"], plan["length"] = round(shots[-1]["end"] - old["added"], 5), round(plan["length"] - old["added"], 5)
    total = max(plan["length"], 1)
    styles = [ready(templates.at(look, (s["start"] - plan["music_start"]) / total, i)) for i, s in enumerate(shots)]
    for s in shots:
        for k in ("rate", "tempo", "glide", "dark"):
            s.pop(k, None)
        s["cues"] = []
        s["calm"] = s["impacts"][-1]["type"] == moments.DEATH and "effects" not in s["ov"]
    force, own = list(look.get("force") or []), [s["ov"] for s in shots]
    wide = [s["impacts"][0]["t"] - s["start"] >= 1.5 for s in shots[1:]]      # a cut with time for sliding clips: a style that is made of them uses it
    slid = ["stack"] if "stack" not in force and any(wide) and philosophy(styles[-1]).get("slides") and "stack" not in styles[-1]["no_joins"] else []
    missing = placed(shots, media, styles, slid + force)           # for this pass they count as chosen by you for that shot
    past = avoid.get("past") or []
    joins(shots, media, music, styles, seed, avoid.get("joins"), past)
    found = moments.read(shots, media, music)
    for x in found:
        x["key"] = f"{shots[x['shot']]['media']}:{x['kind']}:{x['src']:.1f}"
    if plan.get("sink"):
        sinks(shots, media, music, plan["sink"])
    timing(shots, media, music, styles, found, seed, plan.get("sink"))
    swipes(shots, music, styles)
    overlaps(shots, media, styles, music)
    portals(shots, media, styles, music, "portal" in force)
    exchange = treat(plan, media, music, styles, found, avoid.get("ideas") or {}, seed, avoid.get("recent"), past)
    chased(shots, media)
    floating(shots, music, styles, found)
    for k, c in enumerate(sorted((c for s in shots for c in s["cues"] if c["fx"] == "tone"), key=lambda c: c["t"])):
        c["v"] = k % 2                                      # blue, then rose, then blue again
    pulses(shots, music, styles, seed)
    plan["review"] = review.correct(plan, media, music, styles, found, exchange)
    between(shots, music, styles, seed)
    for s in shots:                                         # the jump out of the player ends in a bright hit: inside its light the clip begins to move
        if s["trans"]["kind"] == "portal" and s["trans"].get("looked") and not s["calm"]:
            first, land = s["impacts"][0]["t"], s["start"] + s["trans"]["span"]
            t = land if first - land >= 0.28 else first
            s["cues"] = [c for c in s["cues"] if not (c.get("idea") == "pulse" and abs(c["t"] - t) < 0.5)]
            if not any(abs(c["t"] - t) < 0.25 for c in s["cues"]):
                s["cues"].append({"fx": "exposure", "t": round(t, 5), "p": 1.0, "len": 0.4, "v": 0, "sign": 1, "idea": "pulse"})
    for s in shots:                                         # the last slide is full size again exactly for a hit, and the hit has to be felt
        T = s["trans"]
        land = next((h["t"] for h in s["impacts"] if 0.1 <= h["t"] - s["start"] - T["grow"] <= 0.6), None) if T["kind"] == "stack" and T.get("slides") and not s["calm"] else None
        if land and "smash" not in styles[shots.index(s)]["off"] and not any(abs(c["t"] - land) < 0.3 and c.get("idea") != "pulse" for c in s["cues"]):
            s["cues"] = [c for c in s["cues"] if abs(c["t"] - land) > 1.0 or c.get("idea") != "pulse"]
            s["cues"].append({"fx": "smash", "t": round(land, 5), "p": 0.85, "len": 0.36, "v": 0, "sign": 1, "push": 0.5, "idea": "pulse"})
    missing += struck(shots, found, force)
    yours(shots, media, styles, found, seed)
    for k, c in enumerate(sorted((c for s in shots for c in s["cues"] if c["fx"] == "prism"), key=lambda c: c["t"])):
        c["v"] = k % 2                                      # violet, then rainbow
    gentle(shots, media)
    for s, ov in zip(shots, own):
        s["ov"] = ov
    there = {s["trans"]["kind"].split()[0] for s in shots}
    missing += [k for k in force if k in templates.CUTS and k not in ("portal", "cut", *missing) and k not in there]      # chosen, but the cut had no room for it after all
    missing = [k for k in missing if k not in slid]
    plan["missing"] = missing + ["portal"] * ("portal" in force and not any(s["trans"].get("looked") for s in shots))
    for s, st in zip(shots, styles):
        sec, ph = song.section(music, s["main"]), philosophy(st)
        calm, hard = ph["grade"]
        w = min(max((SOFT[sec["kind"]] - 0.6) / 0.5, 0), 1)
        s["grade"] = [round(calm[0] + (hard[0] - calm[0]) * w, 3), round(calm[1] + (hard[1] - calm[1]) * w, 3)]
    marks(shots, found)
    plan["ideas"] = {x["key"]: x["idea"] for x in found if x.get("idea")}
    plan["joins"] = [s["trans"]["kind"].split()[0] for s in shots]
    return plan


LIVE, OUT = 0.45, 0.3                                       # the last picture: seconds it still moves, seconds it needs to leave


def closing(plan, media, music, look):
    """The very end: an enemy in clear view, the picture freezes and steps back, the enemy stands in front of it. Then the picture leaves to the left,
    the enemy to the right, and half a second of black. From a moment that the edit does not show. If nobody stands well there it is one still
    picture out of a fight that was shown: no second of gameplay comes twice. Every step falls on a drum if there is one."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    import numpy as np
    from . import planner, shape, templates
    shots, must = plan["shots"], "front" in (look.get("force") or [])
    style = ready(templates.at(look, 1.0, len(shots) - 1))
    last = shots[-1]
    plan["missing"] = [k for k in plan.get("missing") or [] if k != "front"]
    if last.get("front") or not must and (not philosophy(style).get("front") or "front" in style["no_joins"] or last.get("calm")):
        return plan
    gone = last.get("dark", last["end"])
    heard = [t for t, _ in planner.drums(music, 0.6)]
    near = lambda a, b, want: min([t for t in heard if a <= t <= b] or [want], key=lambda t: abs(t - want))
    begin = near(max(last["impacts"][-1]["t"] + 0.7, gone - 0.5), gone, gone)
    still = near(begin + 0.3, begin + 0.7, begin + LIVE)
    out = near(still + 0.45, still + 0.85, still + 0.6)
    end, got = out + OUT + 0.5, None
    if end <= music["duration"] - 0.05:
        who, by_id = {m["id"]: m.get("same_as", m["id"]) for m in media}, {m["id"]: m for m in media}
        live, shown = still - begin, {}
        for s in shots:
            shown.setdefault(s["media"], []).append((planner.src_start(s) - 0.1, planner.src_end(s) + 0.5))
            for x in s["trans"].get("slides") or []:
                shown.setdefault(x["media"], []).append((x["src"] - 0.1, x["src"] + x["len"] + 0.1))
        inside = {who[k] for k in shown} - {who[k] for k in shown if k == who[k]}      # a copy of it is in the edit: the times are not the same

        def free(m):
            """Times of a recording nobody has seen, without inventory, death or kill."""
            walls = [tuple(x) for x in (m.get("blocked") or []) + (m.get("inventory") or [])] + [(d - 0.1, 9e9) for d in m.get("deaths") or []] + shown.get(m["id"], [])
            walls += [(e["t"] - 0.05, e["t"] + 1.0) for e in m.get("events") or [] if moments.decisive(e)]
            a = 0.1
            for p, q in sorted(walls) + [(m["duration"] - 0.15, 9e9)]:
                if p - a > live + 0.5:
                    yield a, p
                a = max(a, q + 0.05)
        kept, jobs, stills = plan.get("closing"), [], []
        for m in media:
            if not m.get("path") or who[m["id"]] != m["id"] and m["id"] not in shown or m["id"] in inside:
                continue
            for a, b in free(m):
                if kept and kept["media"] == m["id"] and a + live <= kept["at"] <= b:
                    got = (1.0, kept["at"], m["id"], False)
                hits = [e["t"] for e in m.get("events") or [] if a < e["t"] < b]
                for h in hits[-2:]:                         # somebody stands there shortly before they are hit
                    x = (max(a, h - 1.9), min(b, h + 0.2))
                    if x[1] - x[0] > live + 0.3 and not any(j[0] is m and abs(j[1] - x[0]) < 1.5 for j in jobs):
                        jobs.append((m, *x))
        for s in shots:                                     # shortly before the hits of every fight that was shown
            m, a, b = by_id[s["media"]], planner.src_start(s), s["impacts"][-1]["src"] - 0.1
            if s.get("calm") or not m.get("path"):
                continue
            if kept and kept.get("still") and kept["media"] == m["id"] and a <= kept["at"] <= b:
                got = got or (1.0, kept["at"], m["id"], True)
            for h in [b, b - 2.0]:
                x = (max(a, h - 1.9), h)
                if x[1] - x[0] > 0.5 and not moments.menu(m, *x):
                    stills.append((m, x[0] - live, x[1], True))
        turn = lambda j: sum(o[0] is j[0] and o[1] > j[1] for o in jobs + stills)      # the clip of the ending first, then one window of every recording after the other
        rank = lambda j: (j[0]["id"] != last["media"], turn(j), j[0]["id"])
        jobs, seen = sorted(jobs, key=rank)[:12] + sorted(stills, key=rank)[:16], []
        with ThreadPoolExecutor(4) as pool:
            for k in range(0, 0 if got else len(jobs), 4):
                planner.halt.get()()
                for j, found in zip(jobs[k:k + 4], pool.map(lambda j: shape.stands(str(j[0]["path"]), round(j[1] + live, 3), round(j[2], 3)), jobs[k:k + 4])):
                    for q, t in found:                      # somebody close is better than somebody far away
                        form = shape.stood(str(j[0]["path"]), t, t)
                        rows = np.flatnonzero(form[1].any(1)) if form else ()
                        if not len(rows) or (rows[-1] - rows[0]) < 0.2 * form[1].shape[0]:
                            continue
                        whole = shape.pose(cv2.resize((form[1] > 0).astype(np.uint8), (shape.W, shape.H), interpolation=cv2.INTER_NEAREST))
                        if whole >= 0.8:                    # the whole figure, upright: this picture stands still for a while
                            seen.append((round(q * whole * (0.5 + 0.5 * min((rows[-1] - rows[0]) / (0.4 * form[1].shape[0]), 1)), 3), t, j[0]["id"], len(j) > 3))
                if seen and max(seen)[0] > 0.6:
                    break
        got = got or max(seen, default=None)
    if not got:                                             # nobody stands well in what is left of the recordings
        plan["missing"] += ["front"] if must else []
        return plan
    plan["closing"] = {"media": got[2], "at": got[1], "still": got[3]}
    keys = [[t, v] for t, v in last.get("rate") or [] if t < begin - 1e-3] + [[round(begin, 5), round(float(planner.speed_at(last, begin)), 4)], [round(begin + 0.01, 5), 0.0], [round(end, 5), 0.0]]
    added = round(end - last["end"], 5)
    last.update(rate=keys, dark=round(begin, 5), end=round(end, 5))
    last["front"] = {"media": got[2], "src": round(got[1] - (0 if got[3] else live), 4), "at": got[1], "one": got[3], "t": round(begin, 5), "still": round(still, 5), "out": round(out, 5), "added": added}
    plan["length"] = round(plan["length"] + added, 5)
    return plan


def behind(p, media):
    """Seconds of footage that can go on after a shot has ended."""
    from . import planner
    m, end = media[p["media"]], planner.src_end(p)
    stops = [m["duration"] - 0.06, max(p.get("limit", 9e9), end)] + \
        [a - 0.03 for a, b in m.get("blocked", []) + m.get("inventory", []) if b > end] + [d - 0.05 for d in m.get("deaths", []) if d > end]
    return (min(stops) - end) / max(p["rate"][-1][1] if p.get("rate") else 1.0, 0.05)


def placed(shots, media, styles, force):
    """Transitions that must be in the edit go to the cuts with the most room for them. Gives back those that found none."""
    from .templates import CUTS
    by_id, free, missing = {m["id"]: m for m in media}, {}, []
    for i in range(1, len(shots)):
        p, s = shots[i - 1], shots[i]
        lead = s["impacts"][0]["t"] - s["start"]
        if not p["calm"] and not s["calm"] and not s["ov"].get("transition") and lead >= 0.35 and not ("portal" in force and by_id[s["media"]].get("show")):      # that clip starts where the enemy stands well: kept for the jump
            free[i] = (min(lead, 2.4), min(behind(p, by_id), 1.0), p["end"] - p["impacts"][-1]["t"])

    def later(i):                                           # the picture is black in the middle of a swipe, so this cut may move to make room for the kill before it
        a, b, c = shots[i]["impacts"][0]["t"] - shots[i]["start"], free[i][1], free[i][2]
        d = max(min(0.5, a + c - 0.3) - c, 0.0)
        return round(d, 4) if c + d >= 0.42 and a - d >= 0.3 and (d < 0.001 or b >= d + 0.02 and not shots[i].get("locked") and not shots[i - 1].get("locked")) else None
    want, likes, at = sorted((k for k in force if k in CUTS and k != "portal"), key=lambda k: {"stack": 0, "ring": 1, "swipe": 2}.get(k, 3 if k in OVERLAP else 4)), {}, {}
    for k in want:                                          # who needs the most time chooses first
        fits = {i: a + 0.5 * min(b, 0.8) if k == "stack" else min(a, b) if k in OVERLAP else a for i, (a, b, c) in free.items() if (b > 0.2 and a > 0.45 or k not in OVERLAP or k == "stack") and (k != "swipe" or later(i) is not None) and (k != "stack" or a >= 0.4 and b >= 0.25) and (k != "ring" or a >= 0.72 and b >= 0.27)}
        likes[k] = sorted(fits, key=lambda i: (min(free[i][2], 0.5) if k == "swipe" else 0, min(fits[i], 0.6) if k == "swipe" else fits[i] if k in OVERLAP else min(fits[i], 0.6) - 0.1 * free[i][1]), reverse=True)
        if k == "stack":                                    # with time for other clips in it, if there is such a cut
            likes[k] = [i for i in likes[k] if free[i][0] >= 1.3] or likes[k]

    def seat(k, asked):                                     # a cut that is taken is given up if the other one finds another place
        for i in [i for i in likes[k] if i not in at] + [i for i in likes[k] if i in at]:
            if i not in asked:
                asked.add(i)
                if i not in at or seat(at[i], asked):
                    at[i] = k
                    return True
        return False
    missing += [k for k in want if not seat(k, set())]
    for i, k in at.items():
        if k == "swipe" and later(i):
            p, s, d = shots[i - 1], shots[i], later(i)
            s["start"], s["src"] = round(s["start"] + d, 4), round(s["src"] + d, 4)
            p["end"] = s["start"]
        shots[i]["ov"] = {**shots[i]["ov"], "transition": f"{k} {('left', 'right')[want.index(k) % 2]}" if k in MOVES or k == "swipe" else k}
    return missing


def struck(shots, found, force):
    """Effects that must be in the edit and are not there yet, spread over the kills. Gives back those without a kill left."""
    want = [k for k in force if k in fx.PICKS]
    there = {x.get("idea") for x in found}
    free = {}
    for x in found:
        s = shots[x["shot"]]
        if x["kind"] != moments.DEATH and not s["calm"] and not s["ov"].get("effect") and s["ov"].get("effects", 1) > 0.05:
            free.setdefault(x["shot"], []).append(x)
    for i in [i for i, xs in free.items() if any(x.get("idea") in want for x in xs)]:
        free.pop(i)
    left, missing = sorted(free, key=lambda i: (any(x.get("level") == "hero" for x in free[i]), i)), []      # the big moment keeps its own look if it can
    todo = [k for k in want if k not in there]
    step = max(len(left) / max(len(todo), 1), 1)
    for n, k in enumerate(todo):
        if n >= len(left):
            missing.append(k)
            continue
        s = shots[left[min(int(n * step), len(left) - 1)]]
        s["ov"] = {**s["ov"], "effect": k}
    return missing


def portals(shots, media, styles, music=None, must=False):
    """Out of the player: where the next clip starts with the enemy in clear view, the camera comes back out of them while the clip before plays on inside.
    The new clip stands still meanwhile, on the very picture it then goes on with: nothing is shifted against the song.
    Where the enemy stands well only a moment too early, the cut moves to an earlier drum: the hits stay where they are."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    import numpy as np
    from . import planner, shape
    by_id, longest = {m["id"]: m for m in media}, 0.9
    can, hold, looks, exact = [], {}, {}, {}

    def enough(p, e):                                       # footage of the clip before that can go on inside
        m = by_id[p["media"]]
        stop = min([m["duration"] - 0.06] + [a - 0.04 for a, b in (m.get("inventory") or []) + (m.get("blocked") or []) if b > e] + [d - 0.05 for d in m.get("deaths") or [] if d > e])
        return stop - e

    def steps(span):
        return [round(span - 0.05 * k, 3) for k in range(14) if span - 0.05 * k > 0.285][::-1]

    for i in range(1, len(shots)):
        p, s, v = shots[i - 1], shots[i], styles[i]
        own = s["ov"].get("transition") == "portal" or must and not s["ov"].get("transition") and not p.get("calm") and not s["trans"]["kind"].startswith("swipe")      # you want it: in any style
        if not own and (not philosophy(v).get("portal") or "portal" in v["no_joins"] or s["trans"]["kind"].startswith("swipe") or v["trans"] < 0.05 or s["ov"].get("transition") or p.get("calm")) or s["impacts"][0]["t"] - s["start"] < 0.47:
            continue
        span = min(1.0 if by_id[s["media"]].get("show") else longest, s["impacts"][0]["t"] - s["start"] - 0.12)          # the fight runs again before the first hit
        if p.get("rate") or s.get("rate") and s["rate"][0][0] < s["start"] + span or not by_id[s["media"]].get("path") or moments.menu(by_id[s["media"]], planner.src_start(s), planner.src_start(s) + span):
            continue
        hold[i] = round(max(min(enough(p, planner.src_end(p)), span), 0.0), 4)   # 0: the last picture of the clip stays inside
        looks[i] = steps(span)
        at = by_id[s["media"]].get("show") or s.get("still")                  # the moment is known: every picture around it
        if at:
            got = shape.stood(by_id[s["media"]]["path"], planner.src_start(s), at)
            if got and 0.285 < got[0] <= span:
                exact[i] = got
                s["still"] = at
        can.append(i)
    if not can:
        return
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda i: exact.get(i) or shape.spot(by_id[shots[i]["media"]]["path"], planner.src_start(shots[i]), looks[i]), can))
        longer = lambda o: 0.4 + 0.6 * min(o / 0.65, 1)     # the whole movement needs time to be seen

        def apart(i, colour):
            """Two places of the same colour: nobody can read the outline."""
            p = shots[i - 1]
            seen = shape.read(by_id[p["media"]]["path"], planner.src_end(p) - 0.05, 1)
            if not seen:
                return 1.0
            h, w = seen[0].shape[:2]
            inside = cv2.cvtColor(seen[0][h // 5:4 * h // 5, w // 4:3 * w // 4], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32).mean(0)
            return 0.6 + 0.4 * min(max((float(np.linalg.norm(inside - colour)) - 10) / 35, 0), 1)
        good = [(g[2] * longer(g[0]) * apart(i, g[3]), i) for g, i in zip(got, can) if g is not None]
        where = {i: g[0] for g, i in zip(got, can) if g is not None}
        early, moved = [], {}
        for i in can if music else ():
            p, s = shots[i - 1], shots[i]
            if where.get(i, 0) >= 0.6 or p.get("locked") or s.get("locked"):      # a short one is looked for again, with more time before it
                continue
            m, src, last = by_id[s["media"]], planner.src_start(s), p["impacts"][-1]["t"] + 0.34      # the clip before plays on inside
            for t, _ in [x for x in planner.drums(music, 0.7) if max(last, s["start"] - 0.6) <= x[0] <= s["start"] - 0.12][::-1][:5]:
                if early and early[-1][0] == i and s["start"] - t - early[-1][1] < 0.07:
                    continue
                d, span = s["start"] - t, min(longest, s["impacts"][0]["t"] - t - 0.12)
                if src - d > 0.1 and not moments.menu(m, src - d, src) and not any(a < src and b > src - d for a, b in m.get("blocked") or []):
                    early.append((i, d, steps(span)))
        for (i, d, look), g in zip(early, list(pool.map(lambda x: shape.spot(by_id[shots[x[0]]["media"]]["path"], planner.src_start(shots[x[0]]) - x[1], x[2]), early))):
            if g is not None and (i not in moved or g[2] * longer(g[0]) * apart(i, g[3]) > moved[i][1]):
                moved[i] = (d, g[2] * longer(g[0]) * apart(i, g[3]), look, g[0])
        was = {i: q for q, i in good}
        moved = {i: x for i, x in moved.items() if x[1] - 0.05 > was.get(i, 0)}
        good = [(q, i) for q, i in good if i not in moved] + [(x[1] - 0.1, i) for i, x in moved.items()]
        for i, (_, _, look, o) in moved.items():
            looks[i], where[i] = look, o
            exact.pop(i, None)
    taken = set()
    asked = {i for i in can if shots[i]["ov"].get("transition") == "portal"}
    for _, i in sorted(good, key=lambda x: (x[1] in asked, x), reverse=True):
        if i in asked or len(taken) < (max(1, math.ceil(len(shots) / 3)) if philosophy(styles[i]).get("portal") else 1) and not {i - 1, i + 1} & taken:
            taken.add(i)
            if i in moved:
                p, s, d = shots[i - 1], shots[i], moved[i][0]
                s["start"], s["src"] = round(s["start"] - d, 4), round(s["src"] - d, 4)
                p["end"] = s["start"]
                hold[i] = round(max(min(enough(p, planner.src_end(p)), where[i]), 0.0), 4)
            s = shots[i]                                    # it lands on a drum, if the enemy stands as well at that moment
            most = min(longest, s["impacts"][0]["t"] - s["start"] - 0.12)
            for o in sorted([t - s["start"] for t, _ in planner.drums(music, 0.55)] if music else (), key=lambda o: abs(o - where[i])):
                if not max(0.5, where[i] - 0.15) <= o <= min(most, where[i] + 0.3):
                    continue
                if abs(o - where[i]) < 0.012:
                    break
                o = round(o, 3)
                if shape.spot(by_id[s["media"]]["path"], planner.src_start(s), [o]):
                    where[i], looks[i] = o, [o]
                    exact.pop(i, None)
                    hold[i] = round(max(min(enough(shots[i - 1], planner.src_end(shots[i - 1])), o), 0.0), 4)
                    break
            shots[i]["trans"] = {"kind": "portal", "power": 0.95, "span": where[i], "hold": min(hold[i], where[i]), "looked": looks[i], **({"at": shots[i]["still"]} if shots[i].get("still") and i in exact else {}), "why": "the enemy stands in clear view: the camera comes out of them, the clip before goes on inside"}


def chased(shots, media):
    """The closing light follows the enemy. Where they cannot be found for sure it closes on the explosion."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from . import planner, shape
    by_id = {m["id"]: m for m in media}
    real = lambda s, t: planner.speed_at(s, np.linspace(t - 0.4, t - 0.02, 9)).min() > 0.98       # slow motion after the kill does not matter
    jobs = [(c, by_id[s["media"]].get("path"), float(planner.source_time(s, c["t"]))) for s in shots for c in s["cues"] if c["fx"] == "close_in" and real(s, c["t"])]
    jobs = [j for j in jobs if j[1]]
    if jobs:
        with ThreadPoolExecutor(3) as pool:
            for (c, _, _), got in zip(jobs, list(pool.map(lambda j: shape.chase(j[1], j[2], max(j[0]["len"], 0.42)), jobs))):
                if got:
                    c["who"], c["size"], c["forms"] = [*got, []][:3]


def swipes(shots, music, styles):
    """One or two cuts of the edit become a swipe: the picture gets small, shoots out, the next one shoots in and is full again for its first hit."""
    from . import planner
    found = []
    for i in range(1, len(shots)):
        p, s, v = shots[i - 1], shots[i], styles[i]
        own = s["trans"]["kind"].startswith("swipe")        # chosen by you
        room, first = p["end"] - p["impacts"][-1]["t"], s["impacts"][0]["t"] - s["start"]
        if own or philosophy(v).get("swipe") and "swipe" not in v["no_joins"] and v["trans"] >= 0.05 and not s["ov"].get("transition") and not p.get("calm") and not s.get("calm") and room >= 0.5 and first >= 0.3:
            here, before = song.section(music, s["start"] + 0.1), song.section(music, p["main"])
            found.append((own, 0.6 * (here is not before) + 0.8 * song.accent(music, s["start"], 0.1)["grade"] + 1.5 * min(room, 1.0) + 0.2 * min(first, 1.0), i, room, first))
    taken, most = [], max(1, round(len(shots) / 5)) if len(shots) >= 4 else 0
    for own, _, i, room, first in sorted(found, reverse=True):
        if not own and (len(taken) >= most or any(abs(i - k) < 3 for k in taken)):
            continue
        taken.append(i)
        way = shots[i]["trans"]["kind"].split()[-1] if own else "right" if len(taken) % 2 else "left"
        heard = [t for t, _ in planner.drums(music, 0.55)]
        spare = min(0.4, max(room - 0.3, 0.15))               # first the kill is seen, then the picture leaves
        span, hold = min(effects.SWIPE[0], max(room - spare, 0.3)), min(max(first - 0.1, 0.2), 0.5)
        end, here = shots[i - 1]["end"], shots[i]["start"]
        span = end - min([t for t in heard if 0.29 <= end - t <= max(min(room - spare, 0.85), 0.3)] or [end - span], key=lambda t: abs(end - t - span))      # it gets small on a drum
        hold = max([t - here for t in heard if 0.25 <= t - here <= min(max(first - 0.1, 0.2), 0.62)] or [hold])                                            # and large again on one
        small = end - span
        lead = min([small - t for t in heard if 0.15 <= small - t <= 0.45 and t > shots[i - 1]["impacts"][-1]["t"] + 0.12] or [0.25], key=lambda q: abs(q - 0.25))      # the push before it as well
        shots[i]["trans"] = {"kind": f"swipe {way}", "power": 1.0, "lead": round(lead, 4), "why": shots[i]["trans"]["why"] if own else "the picture shoots out, the next one shoots in",
                             "span": round(span, 4), "hold": round(hold, 4)}


def floating(shots, music, styles, found):
    """One clip of the edit starts as a small picture on black and takes the whole screen on a hit."""
    best = None
    for i, (s, v) in enumerate(zip(shots, styles)):
        if not philosophy(v).get("card") or "card" in v["off"] or not 0 < i < len(shots) - 1 or s.get("calm") or s["ov"].get("effects", 1) < 0.3 or any(x["shot"] == i and x.get("level") == "hero" for x in found):
            continue
        hits = [h["t"] for h in s["impacts"] if 1.1 <= h["t"] - s["start"] <= 2.2]
        if hits:
            at = max(hits, key=lambda t: (song.accent(music, t, 0.09)["grade"], t))
            worth = (song.section(music, s["start"] + 0.1)["kind"] in song.QUIET, -abs(i / len(shots) - 0.55))
            best = max(best or (worth, i, at), (worth, i, at))
    if best:
        _, i, at = best
        s = shots[i]
        s["cues"] = [c for c in s["cues"] if c["t"] > at - 0.02]
        s["cues"].append({"fx": "card", "t": round(at, 5), "p": 1.0, "len": round(at - s["start"], 4), "v": 0, "sign": 1 if i % 2 else -1, "idea": "pulse"})
        if "transition" not in s["ov"]:
            s["trans"] = {"kind": "cut", "power": 0, "why": "the next clip slides in as a small picture"}


def gentle(shots, media):
    """A hit flashes twice. Hits that follow within a second flash once, and so do hits next to a cut into a brighter place, so there are never more than three flashes in a second."""
    last, tone, near = -9.0, {m["id"]: (m.get("levels") or [0, 255, 110, 80])[2] for m in media}, []
    for p, s in zip(shots, shots[1:]):
        T, old = s["trans"], tone[p["media"]]
        if T["kind"].split()[0] in ("flash", "flare", "blink"):
            near.append(s["start"])
        for x in [(s["start"] + y["t"], y["media"]) for y in T.get("slides") or []] + [(s["start"] + T.get("last", 0.0), s["media"])]:
            if tone[x[1]] - old > 15 or tone[x[1]] > 105:    # a bright place: the game itself may flicker there
                near.append(x[0])
            old = tone[x[1]]
        if T.get("looked"):
            near.append(s["start"] + T["span"])
    for c in sorted((c for s in shots for c in s["cues"] if c["fx"] in ("flicker", "defocus", "flip", "tone", "prism", "smash")), key=lambda c: c["t"]):
        c.pop("once", None)
        if 0.002 < c["t"] - last < 1.0:
            c["once"] = True
        elif c["t"] - last >= 1.0:
            last = c["t"]
            if any(-0.5 < t - last < 1.05 for t in near):
                c["once"] = True


def yours(shots, media, styles, found, seed):
    """What you picked for a kill yourself comes last, so nothing takes it away again."""
    by_id = {m["id"]: m for m in media}
    for i, s in enumerate(shots):
        pick = s["ov"].get("effect")
        here = [x for x in found if x["shot"] == i and x["kind"] != moments.DEATH]
        if not pick or not here:
            continue
        x = max(here, key=lambda x: ("kill" in x["kind"], x["t"]))
        s["cues"] = [c for c in s["cues"] if abs(c["t"] - x["t"]) > 0.002 or c["fx"] == "card"]
        x.pop("idea", None); x.pop("level", None)
        if pick in fx.IDEAS:
            st = {**styles[i], "off": [], "force": max(styles[i]["force"], 0.8), "force_shake": max(styles[i]["force_shake"], 0.8), "force_light": max(styles[i]["force_light"], 0.8), "force_zoom": max(styles[i]["force_zoom"], 0.8), "paint": max(styles[i]["paint"], 0.8)}
            s["cues"] += cues_for(pick, x, s, by_id[s["media"]], s["ov"].get("effects", 1.0), st, Memory({}), random.Random(seed * 31 + i))
            x["idea"], x["level"] = pick, "major"


def ready(v):
    """Values of a template as strengths around 1."""
    f, k = max(v["force"], 0.05), max(v["force_shake"], 0.05)
    p = max(v["paint"], 0.05) * f
    taste = {"wave": 0.6 + 0.8 * v["wave"] / f, "crystal_glow": 0.6 + 1.2 * v["bloom"] / p, "outline_trace": 0.8 + 0.5 * v["glow"] / p, "impact_frame": 0.8 + 0.7 * v["invert"] / p,
             "split": 0.5 + v["ca"] / p / 0.006, "slices": 0.7 + 0.6 * v["slices"] / f, "overburn": 0.7 + 0.6 * v["burst"] / f, "drain": 0.8 + 0.5 * v["drain"] / f,
             "echo": 0.8 + v["echo"] / f, "flash": 0.5 + v["flash"] / f / 0.12}
    taste = {a: min(max(b, 0.4), 1.8) for a, b in taste.items()}
    for a, b in v.get("likes", {}).items():
        taste[a] = taste.get(a, 1) * b
    return {**v, "taste": taste, "g_zoom": 0.7 + 0.5 * min(v["zoom"] / f / 0.22, 1.2), "g_shake": 0.65 + 0.55 * min(v["shake"] / k / 0.022, 1.2)}


def character(style, seed):
    """Two versions of an edit, and two styles that think alike, still prefer different things. Always the same for the same
    style and version: a direction for the whole edit, not a dice roll on every hit."""
    looks = sorted({k for e in fx.KNOWN.values() for k in e["look"]})
    rng = random.Random(zlib.crc32(f"{style.get('sound')} {style.get('approach')} {style.get('look')} {seed}".encode()))
    rng.shuffle(looks)
    much = 0.45 if seed == 1 else 0.85
    n = len(looks) - 1
    return {k: much * (1 - 2 * i / n) for i, k in enumerate(looks)}


def treat(plan, media, music, styles, found, avoid, seed, recent=None, past=()):
    by_id, shots = {m["id"]: m for m in media}, plan["shots"]
    memory, rng = Memory(avoid, recent), random.Random(seed * 7919 + len(found) + zlib.crc32(str(styles[0].get("sound")).encode()) % 7907)      # two related styles do not make the same choices
    if not found:
        return
    memory.lean = character(styles[0], seed)
    base = philosophy(styles[0])
    levels = level_out(found, base, styles[0], music, seed)
    order = sorted(levels, key=lambda i: found[i]["t"])
    heroes = [i for i in order if levels[i] == "hero"]
    for i, x in enumerate(found):
        tr = shots[x["shot"]]["trans"]["kind"].split()[0]
        x["join"] = (tr, shots[x["shot"]]["start"]) if tr != "cut" else None
    arc(found, levels, order, heroes)
    kept, staged = {}, Memory(avoid, recent)
    staged.lean = memory.lean
    for n, i in enumerate(heroes):                          # the best moment chooses first, the others work around it
        x = found[i]
        shot, st = shots[x["shot"]], styles[x["shot"]]
        ph = philosophy(st)
        wish = [w for w in [signature(st)] + ph["heroes"] if w and fx.left(w, st["off"]) and stands(w, st)]
        wish = [w for k, w in enumerate(wish) if w not in wish[:k] and w not in kept.values()]
        if seed > 1 and wish:                               # another version stages its best moment in another way
            k = (seed - 1) % len(wish)
            wish = wish[k:] + wish[:k]
        freeze = shot.get("tempo") == "freeze"
        best = None
        for r, w in enumerate(wish):
            v = weigh(w, x, ph, staged, "hero", st, rng, freeze) * (1.0 - (0.13 if recent is None else 0.06) * r)
            if signature(st) == w and seed == 1 and recent is None:
                v *= 1.8
            if seed > 1:
                v *= (1.0 if r else 1.8) * rng.uniform(0.8, 1.2)
            if best is None or v > best[0]:
                best = (v, w)
        if best and best[0] > 0:
            kept[i] = best[1]
            staged.add(x["t"], best[1], fx.IDEAS[best[1]][1])      # a second one has to look different
    # A zoom only means something if most clips do without one: a third of them at most, and never two in a row
    zooms = lambda w: fx.push(w) >= 0.4                     # by how much is really seen of it, a slow drift is no zoom
    memory.zoomed = {found[i]["shot"] for i, w in kept.items() if zooms(w)} | {k for k, s in enumerate(shots) if s["trans"]["kind"] in ("zoom", "spin")}
    most = max(1, math.ceil(len(shots) / 3))
    future = [(found[i]["t"], f) for i, w in kept.items() for f, _, _ in fx.IDEAS[w][1]]
    pushed = {}                                             # and the small movements may not add up to one on every clip either

    def choose(x, level, shot, st, ph, memory, ban=()):
        reserved = {f for t, f in future if 0 < t - x["t"] < 7 or fx.FX[f][2] > 8}       # do not give the best effect away early
        score = {}
        budget = (3.4 if ph["density"] > 0.65 else 2.6) * SOFT[x["section"]] * (0.7 if level == "minor" else 1)
        for w, (k, parts) in fx.IDEAS.items():
            if k != level or w in ban or not fx.left(w, st["off"]) or not stands(w, st) or any(f in reserved and fx.FAMILY[f] in ("graphic", "tension", "colour") for f, _, _ in parts):
                continue
            if zooms(w) and x["shot"] not in memory.zoomed and (len(memory.zoomed) >= most or {x["shot"] - 1, x["shot"] + 1} & memory.zoomed):
                continue
            if 0 < fx.push(w) and sum(pushed.values()) + fx.push(w) > 0.55 * len(shots) + 0.5:
                continue
            if memory.load(x["t"]) + sum(fx.FX[f][1] for f, _, _ in parts) > budget + 1.0:
                continue
            score[w] = weigh(w, x, ph, memory, level, st, rng, shot.get("tempo") == "freeze")
        idea = max(score, key=score.get) if score else None
        return idea if idea and score[idea] > 0.02 else None      # None: nothing fits, leave the gameplay alone
    def turn(ph, level, x, st, memory):
        """A style with its own handwriting: its kills take turns, and so do its small hits."""
        pool = (ph.get("motifs") or ([ph["motif"]] if ph.get("motif") else [])) if level == "major" else ph.get("ticks") or [] if level == "minor" else []
        pool = [w for w in pool if fx.left(w, st["off"]) and stands(w, st) and all(x["t"] - memory.last(f) >= 0.9 for f, _, _ in fx.IDEAS[w][1])]
        if not pool:
            return ph["motif"] if level == "major" and ph.get("motif") and fx.left(ph["motif"], st["off"]) else None
        names = [w for _, w in memory.ideas]
        if level == "major":                                # the looks of the style first, and with every new arrangement what you have not seen for the longest time
            more = [w for w in ph.get("more") or [] if fx.left(w, st["off"]) and stands(w, st) and (x["seen"] or not any(fx.FX[f][3] for f, _, _ in fx.IDEAS[w][1]))]
            seen = {w: round(sum(0.7 ** b for b, e in enumerate(past) if w in e["ideas"]), 3) for w in pool + more}
            order = random.Random(seed * 131 + len(past)).sample(sorted(seen), len(seen)) if seed > 1 or past else pool + more
            return min(order, key=lambda w: (names.count(w), w == (names or [None])[-1], seen[w], w not in pool))
        k = seed % len(pool)
        return min(pool[k:] + pool[:k] if seed > 1 else pool, key=lambda w: (names.count(w), w == (names or [None])[-1]))

    for i in order:
        x, level = found[i], levels[i]
        shot, st = shots[x["shot"]], styles[x["shot"]]
        ph = philosophy(st)
        if st["force"] < 0.02 and st["force_shake"] < 0.02:
            continue
        if ph.get("calm") and "kill" not in x["kind"] and any("kill" in y["kind"] and -ph["calm"][0] < x["t"] - y["t"] < ph["calm"][1] for y in found):
            continue                                        # the calm before a kill makes it big, and after it the eye needs a moment
        if level == "hero" and i in kept:
            idea = kept[i]
        else:
            level = "major" if level == "hero" else level
            idea = turn(ph, level, x, st, memory) or choose(x, level, shot, st, ph, memory)
            if not idea:
                continue
        strength = {"hero": 1.1, "major": 0.5 + 0.5 * x["target"], "minor": 0.4 + 0.4 * x["target"]}[level] * (0.82 + 0.18 * SOFT[x["section"]]) * (0.9 + 0.05 * max(x["grade"], 0)) * shot["ov"].get("effects", 1.0)
        if idea in approach.MOTIFS or idea in (ph.get("ticks") or ()):
            strength = max(strength, 0.98 * shot["ov"].get("effects", 1.0))
        cues = cues_for(idea, x, shot, by_id[shot["media"]], strength, st, memory, rng)
        if st.get("spare"):
            cues = spare(cues, level)
        if not cues:
            continue
        shot["cues"] += cues
        if zooms(idea):
            memory.zoomed.add(x["shot"])
        x["idea"], x["level"] = idea, level
        memory.add(x["t"], idea, fx.IDEAS[idea][1])
        pushed[i] = fx.push(idea)

    def exchange(t, k, names):
        """For the check: something else at this moment that does not look like the rest, or False."""
        i = next((i for i in order if found[i]["shot"] == k and round(found[i]["t"], 3) == t and found[i].get("idea")), None)
        if i is None:
            return False
        x, shot, st = found[i], shots[k], styles[k]
        rest = Memory(avoid, recent)
        rest.lean = memory.lean
        rest.zoomed = {found[j]["shot"] for j in order if j != i and found[j].get("idea") and zooms(found[j]["idea"])}
        for j in order:
            if j != i and found[j].get("idea"):
                rest.add(found[j]["t"], found[j]["idea"], fx.IDEAS[found[j]["idea"]][1])
        rest.effects = [(q, f) for q, f in rest.effects if q <= x["t"]] + [(2 * x["t"] - q, f) for q, f in rest.effects if q > x["t"]]      # what comes later counts like what came before
        pushed.pop(i, None)
        level = "major" if x["level"] == "hero" else x["level"]
        new = choose(x, level, shot, st, philosophy(st), rest, names)
        if not new:
            return False
        cues = cues_for(new, x, shot, by_id[shot["media"]], (0.5 + 0.5 * x["target"]) * shot["ov"].get("effects", 1.0), st, memory, rng)
        shot["cues"] = [c for c in shot["cues"] if c["idea"] == "pulse" or round(c["t"], 3) != t] + cues
        x["idea"], x["level"], pushed[i] = new, level, fx.push(new)
        return bool(cues)
    return exchange


def arc(found, levels, order, heroes):
    """How large every chosen moment may be, over the whole edit: a restrained opening, a rise, one peak, a breath, a firm ending."""
    if not order:
        return
    a, first, top, end = fx.ARC, found[order[0]]["t"], found[heroes[0]]["t"] if heroes else found[order[-1]]["t"], order[-1]
    for i in order:
        x = found[i]
        if i in heroes:
            x["target"] = 1.0
            continue
        if x["t"] < top:
            v = a["opening"] + (a["before_hero"] - a["opening"]) * (x["t"] - first) / max(top - first, 1)
        else:
            v = a["after_hero"] + (a["ending"] - a["after_hero"]) * min((x["t"] - top) / 8, 1)
        v = max(v, a["ending"]) if i == end else v
        v += {"drop": 0.1, "high": 0.05, "build": 0.0}.get(x["section"], 0.0) - 0.12 * (x["section"] in song.QUIET) + 0.1 * (x["w"] - 0.8)
        x["target"] = round(min(max(v, 0.3), 0.97), 3)


def pulses(shots, music, styles, seed):
    """Small movements with the drums where nothing happens in the fight. In groups, with pauses, never next to a hit."""
    st = song.structure(music)
    for i, (s, v) in enumerate(zip(shots, styles)):
        amount = max(philosophy(v)["pulse"], 0.5 * v["every"]) * v["force"] * v["force_pulse"] * ("breathe" not in v["off"]) * s["ov"].get("effects", 1.0)
        if amount < 0.04 or s.get("calm") or (i + seed) % 3 == 2:            # every third shot is left alone
            continue
        n = 0
        for b in st["beats"]:
            if not s["start"] + 0.3 < b["t"] < s["end"] - 0.25 or b["grade"] < song.MAJOR or n >= 3:
                continue
            if any(-0.55 < b["t"] - h["t"] < 0.45 for h in s["impacts"]) or any(-fx.reach(c)[0] - 0.1 < b["t"] - c["t"] < fx.reach(c)[1] for c in s["cues"]):
                continue
            slow = s.get("rate") and any(b["t"] >= k[0] and k[1] < 0.9 for k in s["rate"])
            if slow or song.section(music, b["t"])["kind"] in song.QUIET:
                continue
            s["cues"].append({"fx": "breathe", "t": round(b["t"], 5), "p": round(min(1.0, amount * (1.6 if b["drum"] == "kick" else 1.1)), 3), "len": 0.28 if b["drum"] == "kick" else 0.2,
                              "v": 0, "sign": 0 if b["drum"] == "kick" else (1 if n % 2 else -1), "idea": "pulse"})
            n += 1


def between(shots, music, styles, seed):
    """Where a fight goes on for long without a treated hit, one short move lands on a strong drum. It never shakes: that belongs to the kills."""
    bright = [c["t"] for s in shots for c in s["cues"] if c["fx"] in ("flicker", "tone", "smash", "flash", "veil", "defocus", "solar")]
    last = []
    for i, (s, v) in enumerate(zip(shots, styles)):
        moves = [m for m in philosophy(v).get("between") or () if not {m[0], next((k for k, names in fx.KINDS.items() if m[0] in names), "")} & set(v["off"])]
        force = v["force"] * s["ov"].get("effects", 1.0)
        if not moves or force < 0.15 or v.get("fewer", 0) > 0.5:
            continue
        kills = [h["t"] for h in s["impacts"] if "kill" in h["type"] or h["type"] == moments.DEATH]
        stop = s["impacts"][-1]["t"] - 1.5 if s.get("calm") else s["end"] - 0.3      # your own death and what leads to it stay as recorded
        drums = [b["t"] for b in song.structure(music)["beats"] if b["grade"] >= song.BEAT and b["drum"] in ("kick", "snare")]
        drums += [o["t"] for o in music["onsets"] if o["band"] != "hat" and o["s"] > 0.6 and all(abs(o["t"] - q) > 0.06 for q in drums)]
        for t in sorted(drums):
            lazy = song.section(music, t)["kind"] in song.QUIET
            if not s["start"] + 0.5 < t < stop:
                continue
            if last and t - last[-1][0] < (7.0 if lazy else 4.5) or any(abs(c["t"] - t) < 1.5 for c in s["cues"]) or s.get("rate") and t > s["rate"][0][0] - 0.3:
                continue
            after = min([h - t for h in kills if h > t - 0.02] + [s["end"] - t + 0.1])
            if any(-0.02 <= t - h < 0.3 for h in kills) or any(c["t"] - fx.reach(c)[0] - 0.05 < t < c["t"] + 0.85 * c["len"] + 0.04 for c in s["cues"]):
                continue
            coming = min([c["t"] - fx.reach(c)[0] - t for c in s["cues"] if c["t"] > t] + [9.0])      # a build-up needs its own room
            can = [m for m in moves if m[2] + 0.1 < min(after, coming) and not (m[0] == "tone" and any(abs(t - q) < 1.0 for q in bright)) and m[0] not in [n for _, n in last[-2:]] and not (m[0] == "window" and any(-0.02 < h["t"] - t < 0.75 * m[2] for h in s["impacts"]))]      # no hit happens in a small picture
            if not can:
                continue
            m = min(can[seed % len(can):] + can[:seed % len(can)], key=lambda m: (sum(n == m[0] for _, n in last), -m[2]))
            s["cues"].append({"fx": m[0], "t": round(t, 5), "p": round(min(m[1] * min(force, 1.2), 1.2), 3), "len": m[2], "v": len(last) % 2, "sign": 1 if len(last) % 2 else -1, "dir": 1.57 * (len(last) % 4), "idea": "pulse"})
            last.append((t, m[0]))
            if m[0] == "tone":
                bright.append(t)


def marks(shots, found):
    """How strong each hit is treated, for the sound and for the checks."""
    for x in found:
        h = shots[x["shot"]]["impacts"][x["n"]]
        level = x.get("level")
        h["tier"] = 3 if level in ("hero", "major") else 2 if level == "minor" or "kill" in h["type"] else 1
        h.pop("act", None); h.pop("idea", None)
        if level:
            h["act"], h["idea"] = "big" if level == "hero" else level, x["idea"]
        h["drum"], h["section"] = x["drum"], x["section"]

