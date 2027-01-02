"""Looks at the finished timeline the way a second editor would, and corrects it before anything is rendered.

Every finding names a problem of the whole edit, not of one effect: the same idea too often, too much light in a few
seconds, no recovery after a big moment, the hit itself hidden, nothing on the drop. Each has a repair. The repairs only
remove, soften or exchange cues, so correcting always ends."""
import math

import numpy as np

from . import approach, fx, song

LIGHT = {"veil": 0.9, "defocus": 0.9, "flicker": 0.9, "smash": 0.5, "tone": 0.8, "ink": 0.5, "prism": 0.9, "solar": 0.8, "bolt": 0.6, "flash": 1.0, "overburn": 1.2, "exposure": 0.5, "impact_frame": 0.9, "blackout": 0.8, "slices": 0.4}
SHAKE = {"kick": 0.7, "twist": 0.8, "rumble": 1.0, "smash": 0.8, "swing": 0.6, "breathe": 0.1}
GLOW = {"crystal_glow": 0.6, "outline_trace": 0.9, "outline_build": 1.2, "overburn": 0.6, "rays": 0.8, "glint": 0.6, "aura": 0.8}


def everything(shots):
    return sorted(((c, i) for i, s in enumerate(shots) for c in s["cues"]), key=lambda x: x[0]["t"])


def groups(shots):
    """Cues that belong to one treatment: [(time, idea, shot, cues)]."""
    out = {}
    for c, i in everything(shots):
        if c["idea"] != "pulse":
            out.setdefault((i, round(c["t"], 3)), []).append(c)
    return sorted(((t, cs[0]["idea"], i, cs) for (i, t), cs in out.items()), key=lambda x: x[0])


def seen(cues):
    return fx.look([(c["fx"], c["p"], None) for c in cues if c["fx"] in fx.FX])


def alike(a, b):
    return fx.alike(seen(a[3]), seen(b[3]))


def drop(shots, i, cues):
    ids = {id(c) for c in cues}
    shots[i]["cues"] = [c for c in shots[i]["cues"] if id(c) not in ids]


def soften(cues, k):
    for c in cues:
        c["p"] = round(c["p"] * k, 3)


def window(shots, table, span):
    """The busiest `span` seconds for one kind of effect: (load, [(cue, shot)])."""
    cs = [(c, i) for c, i in everything(shots) if c["fx"] in table]
    best = (0.0, [])
    for k, (c, _) in enumerate(cs):
        some = [x for x in cs[k:] if x[0]["t"] - c["t"] <= span]
        load = sum(table[x["fx"]] * x["p"] for x, _ in some)
        if load > best[0]:
            best = (load, some)
    return best


def belongs(c, style):
    """Does this style use the effect? What it names as its own ideas always does, with every part of it."""
    ph = approach.ALL[style["approach"]]
    own = {*ph["heroes"], approach.SIGNATURE.get(style["build"]), ph.get("motif"), *ph.get("motifs", []), *ph.get("more", []), *ph.get("ticks", []), "pulse"}
    return c["idea"] in own or ph["like"].get(c["fx"], 0) > 0


def correct(plan, media, music, styles, found, exchange=None):
    """Check, repair, check again. Returns what was wrong and what was done, and a score from 0 to 100."""
    shots, fixed = plan["shots"], []
    note = lambda what: fixed.append(what) if what not in fixed else None
    ph = approach.ALL[styles[0]["approach"]] if styles else approach.ALL["raw"]
    seconds = max(plan["length"], 1)

    # effects this style never uses
    for i, s in enumerate(shots):
        odd = [c for c in s["cues"] if not belongs(c, styles[i])]
        if odd:
            drop(shots, i, odd); note("removed an effect that does not belong to this style")

    # the hit itself has to be visible
    for i, s in enumerate(shots):
        for c in s["cues"]:
            a, b = fx.reach(c)
            for h in s["impacts"]:
                d = h["t"] - c["t"]
                kill = "kill" in h["type"]
                if -a + 0.02 < d < -0.02 and (c["fx"] == "blackout" and (c.get("v") != 1 or d > -0.38 * a) or kill and c["fx"] in ("outline_build", "lens")):
                    n = round(-d - 0.05, 3)                 # an earlier hit would happen in the dark
                    c["len"] = 0.0 if n < 0.12 else min(c["len"], n)
                    note("shortened a dark or drawn moment so that no hit is hidden")
        s["cues"] = [c for c in s["cues"] if c["len"] > 0]
        wild = [c for c in s["cues"] if c["fx"] in ("snap_zoom", "pull_out") and c["p"] > 1.5]
        if wild:
            for c in wild:
                c["p"] = 1.5
            note("limited a zoom that cut off the fight")

    # the same idea, or the same combination, too often
    tried = set()

    def another(t, i, idea, what):
        """Something different instead of the repetition. Only if nothing fits, the gameplay stays clean."""
        if exchange and (t, i) not in tried:
            tried.add((t, i))
            if exchange(round(t, 3), i, [x[1] for x in groups(shots)]):
                note(what); return True
        return False
    for _ in range(3 * len(groups(shots))):
        g = groups(shots)
        names = [x[1] for x in g]
        small = {"steps", "tick_glow", "tick_kick", "tick_zoom", "tick_twist", "tick_split", "tick_light", "tick_crush", "tick_tear", "tick_echo", "tick_flicker", "tick_smash", "tick_bulge", "tick_tone", "tick_surge", "tick_window"}
        limit = lambda n: 99 if n in (ph.get("ticks") or ()) else max(2, math.ceil(len(names) * 0.34)) if n in small else 1 if seconds < 25 else 2
        worst = next((n for n in sorted(set(names)) if names.count(n) > limit(n) and n not in approach.MOTIFS), None)
        twin = next((k for k in range(1, len(g)) if g[k][1] == g[k - 1][1] and g[k][1] not in small and g[k][1] not in approach.MOTIFS), None)
        if worst is None and twin is None:
            break
        t, idea, i, cues = g[twin] if twin is not None else [x for x in g if x[1] == worst][-1]
        if not another(t, i, idea, "replaced a treatment that had been seen before"):
            drop(shots, i, cues); note("took out a treatment that had been seen before")
    for _ in range(6):                                      # other names, but the same thing to a viewer
        g = [x for x in groups(shots) if fx.IDEAS.get(x[1], ("",))[0] in ("hero", "major")]
        k = next((k for k in range(1, len(g)) if alike(g[k - 1], g[k]) > 0.8 and (g[k][0], g[k][2]) not in tried and fx.IDEAS[g[k][1]][0] != "hero" and g[k][1] not in approach.MOTIFS), None)
        if k is None or not exchange:
            break
        another(g[k][0], g[k][2], g[k][1], "replaced a treatment that looked like the one before it")

    # too much of one thing in a short time
    for table, span, most, what in ((LIGHT, 2.0, ph.get("light", 1.9), "light and flashes"), (SHAKE, 2.0, 2.1, "camera shake"), (GLOW, 3.0, 1.9, "glow")):
        for _ in range(10):
            load, some = window(shots, table, span)
            if load <= most:
                break
            kill = lambda c, i: c["idea"] in approach.MOTIFS and any("kill" in h["type"] and abs(h["t"] - c["t"]) < 0.01 for h in shots[i]["impacts"])
            c, i = min(some, key=lambda x: (kill(*x), x[0]["p"]))      # a real kill keeps its signature, the hit before it gives way
            if c["idea"] in approach.MOTIFS:                # a signature is shown whole or not at all: black without the white after it is a mistake
                drop(shots, i, [q for q in shots[i]["cues"] if q["idea"] == c["idea"] and round(q["t"], 3) == round(c["t"], 3)])
                note("left out a signature where two kills are close together")
                continue
            if c["p"] > 0.45:
                soften([c], 0.7)
            else:
                drop(shots, i, [c])
            note(f"reduced {what} in a crowded moment")

    # big moments need recovery
    for _ in range(10):
        big = [x for x in groups(shots) if len(x[3]) > 1 or fx.IDEAS.get(x[1], ("",))[0] == "major"]
        close = next(((a, b) for a, b in zip(big, big[1:]) if b[0] - a[0] < 0.75 * ph["rest"]), None)
        if not close:
            break
        weak = min(close, key=lambda x: sum(fx.FX[c["fx"]][1] * c["p"] for c in x[3]))
        drop(shots, weak[2], weak[3]); note("gave a big moment room to breathe")

    # total amount
    per = lambda: sum(fx.FX[c["fx"]][1] for c, _ in everything(shots)) / seconds
    most = 0.5 + 0.9 * ph["density"]
    while per() > most:
        g = [x for x in groups(shots) if fx.IDEAS.get(x[1], ("",))[0] == "minor"] or groups(shots)[:-1]
        if not g:
            break
        x = min(g, key=lambda x: sum(c["p"] for c in x[3]))
        drop(shots, x[2], x[3]); note("removed small effects that only made it busy")

    # speed: never above real time, real speed around every hit
    for s in shots:
        r = s.get("rate")
        if not r:
            continue
        a, b = s["impacts"][0]["t"], s["impacts"][-1]["t"]
        if any(k[1] > 1 or k[1] < 0 for k in r) or any(k[1] < 1 and a - 0.2 < k[0] < b + 0.03 for k in r):
            s.pop("rate"); s.pop("tempo", None); note("took back slow motion that touched the fight")
    # what is really there now
    alive = {(i, round(t, 3)): idea for t, idea, i, _ in groups(shots)}
    for x in found:
        if x.get("idea") and (x["shot"], round(x["t"], 3)) not in alive:
            x.pop("idea"); x.pop("level", None)
    items = judge(plan, music, ph, found)
    return {"fixed": fixed, "items": items, "score": round(100 * sum(i["score"] for i in items) / max(len(items), 1))}


def judge(plan, music, ph, found):
    """The finished timeline in numbers. Every item has a score from 0 to 1 and says what was measured."""
    shots, items = plan["shots"], []
    add = lambda name, score, note, least=0.5: items.append({"name": name, "score": round(float(min(max(score, 0), 1)), 2), "ok": score >= least, "note": note})
    seconds, g = max(plan["length"], 1), groups(shots)
    names = [x[1] for x in g]
    big = [x for x in g if fx.IDEAS.get(x[1], ("",))[0] in ("hero", "major")]
    different = len({x[1] for x in big})
    if ph.get("motif"):
        add("One signature", sum(x[1] in approach.MOTIFS for x in big) / max(len(big), 1) if big else 1, f"{len(big)} kills are staged the same way, as this style wants it")
    elif ph["density"] > 0:
        add("Effects do not repeat", different / max(len(big), 1) if big else 1, f"{len(big)} staged moments, {different} different ideas, {len(names) - len(big)} small accents", 0.75)
        same = sum(alike(a, b) > 0.8 for a, b in zip(big, big[1:]))
        add("Neighbours look different", 1 - same / max(len(big) - 1, 1), f"{same} of {max(len(big) - 1, 0)} neighbouring moments look alike")
        total = {}
        for x in big:
            q = seen(x[3])
            top = max(q, key=q.get) if q else None
            total[top] = total.get(top, 0) + 1
        most = max(total.values(), default=0) / max(len(big), 1)
        add("No look takes over", 1 if len(big) < 4 or most <= 0.4 else 1 - (most - 0.4) / 0.5, f"the most common look leads {most * 100:.0f}% of the staged moments")
        weight = lambda x: sum(fx.FX[c["fx"]][1] * c["p"] for c in x[3])
        peak = next((x for x in big if fx.IDEAS[x[1]][0] == "hero"), None)
        if peak and len(big) > 2:
            above = sum(weight(x) > weight(peak) for x in big)
            add("One clear peak", 1 - above / (len(big) - 1), "the best moment is the largest" if not above else f"{above} other moments are larger than the best one")
        clean = sum(not x.get("idea") for x in found)
        add("Room to breathe", 1.0 if clean >= 0.3 * len(found) else clean / max(0.3 * len(found), 1), f"{clean} of {len(found)} hits are left untouched")
        covered = np.zeros(int(seconds * 20) + 1, bool)
        for c, _ in everything(shots):
            if c["fx"] not in ("drift", "bars"):
                a, b = fx.reach(c)
                q = c["t"] - plan["music_start"]
                covered[max(0, int((q - a) * 20)):max(0, int((q + min(b, 0.6)) * 20))] = True
        share = float(covered.mean())
        add("Not overedited", 1 if share < 0.55 else 1 - (share - 0.55) / 0.35, f"effects are active in {share * 100:.0f}% of the edit")
    light = window(shots, LIGHT, 1.0)[0]
    add("Flashes are rare", 1 if light <= 1.9 else 1.9 / light, f"busiest second uses {light:.1f} of 1.9")
    main = [x for x in found if "rank" in x] or found
    graded = [song.accent(music, x["t"], 0.09)["grade"] for x in main]
    on = sum(v >= song.BEAT for v in graded) / max(len(graded), 1)
    strong = sum(v >= song.MAJOR for v in graded)
    add("Kills sit on the music", 0.75 * on + 0.25 * min(strong / max(0.4 * len(graded), 1), 1), f"{sum(v >= song.BEAT for v in graded)} of {len(graded)} on a clear beat, {strong} on a strong one")
    kinds = [s["trans"]["kind"].split()[0] for s in shots[1:]]
    twice = sum(a == b != "cut" for a, b in zip(kinds, kinds[1:]))
    add("Transitions vary", 1 - twice / max(len(kinds), 1) * 2, f"{kinds.count('cut')} clean cuts, " + (", ".join(sorted(set(kinds) - {'cut'})) or "nothing else"))
    slow = [s.get("tempo") for s in shots if s.get("tempo")]
    speeds = [k[1] for s in shots for k in s.get("rate") or []]
    add("Speed is honest", not speeds or max(speeds) <= 1, "every hit at real speed" + (f", time slows after {len(slow)} of them ({', '.join(sorted(set(slow)))})" if slow else ", no slow motion"))
    lengths = [s["end"] - s["start"] for s in shots]
    if len(lengths) > 3:
        spread = float(np.std(lengths) / np.mean(lengths))
        add("Pacing changes", min(1, spread / 0.22), f"shots from {min(lengths):.1f} to {max(lengths):.1f} s")
    return items
