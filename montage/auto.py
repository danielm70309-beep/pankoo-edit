"""Auto: works out the look for this song and these clips instead of using one style.

1. The part of the song the edit uses is split into calm and hard sections, each with a drive from 0 to 1.
2. Every style in the library is a known answer to "how fast, how hard". The ones closest to a section are mixed, learned
   styles count double for pacing. So a new example edit changes what Auto does.
3. Several complete edits are planned with different pacing and listening. The one that measures best is kept."""
import time

import numpy as np

from . import approach, planner, song, templates

PACING = ("p_kill", "p_chain", "p_single", "gap", "setup", "tail", "shortest", "longest", "w_idle", "flow", "arc", "cuts", "span", "lead", "linger", "fight")
PICTURE = ("zoom", "shake", "flash", "ca", "bloom", "glow", "trans", "contrast", "sat", "vignette", "sharpen", "duck", "blur")
EDITS = "From your 11 edits"                                # measured in finished edits, like the learned styles
SOUND = ("sfx", "music", "riser")


def pace(v):
    """0 is slow and patient, 1 is one short shot after another."""
    return float(np.clip((9.5 - (v["setup"] + v["tail"] + v["longest"] / 2)) / 6.9, 0, 1))


def force(v):
    return float(0.5 * min(v["zoom"] / .26, 1) + 0.3 * min(v["shake"] / .024, 1) + 0.2 * min(v["flash"] / .16, 1))


def teachers(lib, game):
    """Styles worth learning from: no picture gimmicks, and none made for the other game."""
    out = []
    for t in lib.values():
        v = t["values"]
        if t["category"] == EDITS:
            out.append(t)
            continue
        if t["id"] == "auto" or v["look"] != "none" or (v["every"] > 0 and t["id"] != "kill_impact") or v["invert"] > 0 or v["echo"] > 0 or v["slices"] > 0:
            continue
        if t["category"] in ("Minecraft", "Valorant") and t["category"].lower() != game:
            continue
        out.append(t)
    return out


def song_part(music, a, b):
    """What the song does between two seconds."""
    drums = [o for o in music["onsets"] if a <= o["t"] < b and o["band"] != "hat"]
    e = [planner.energy_at(music, t) for t in np.arange(a, b, .1)] or [0.5]
    count = {k: sum(o["s"] for o in drums if o["band"] == k) for k in ("kick", "snare")}
    busy = min(len(drums) / max(b - a, .5) / 4.5, 1)
    drive = 0.5 * float(np.mean(e)) + 0.3 * busy + 0.2 * float(np.clip((music["bpm"] - 75) / 85, 0, 1))
    return {"drive": float(np.clip(drive, 0, 1)), "energy": float(np.mean(e)), "kick": count["kick"], "snare": count["snare"]}


def sections(music, t0, length):
    """Cut the used part of the song where it clearly changes: at drops, and where it gets much louder or calmer."""
    marks = [d["t"] for d in music["drops"]]
    grid = np.arange(t0, t0 + length, .5)
    loud = np.array([planner.energy_at(music, t) for t in grid])
    for i in range(6, len(grid) - 6):
        step = loud[i:i + 6].mean() - loud[i - 6:i].mean()
        if abs(step) > .28 and abs(step) >= max(abs(loud[j:j + 6].mean() - loud[j - 6:j].mean()) for j in range(max(6, i - 6), min(len(grid) - 6, i + 7))):
            marks.append(float(grid[i]))
    at = [t0]
    for m in sorted(marks):
        if m - at[-1] > 2.5 and t0 + length - m > 2.5 and len(at) < 5:
            at.append(m)
    return list(zip(at, at[1:] + [t0 + length]))


def mix(styles, want_pace, want_force):
    """One set of values from all styles, weighted by how close each one is to what is wanted."""
    learned = [t["category"] == "Learned" for t in styles]
    edits = [t["category"] == EDITS for t in styles]
    p = np.array([pace(t["values"]) for t in styles])
    f = np.array([force(t["values"]) for t in styles])
    wp = np.exp(-((p - want_pace) / .16) ** 2) * np.where(learned, 2.0, np.where(edits, 1.5, 1.0)) + 1e-6
    wf = np.exp(-((f - want_force) / .16) ** 2) * np.where(learned, 0.0, 1.0) + 1e-9    # effects of finished videos cannot be measured well
    wp, wf = wp / wp.sum(), wf / wf.sum()
    out = {k: d for k, (d, _, _) in templates.NUMBERS.items()}
    for keys, w in ((PACING, wp), (PICTURE + SOUND, wf)):
        for k in keys:
            out[k] = float(sum(x * t["values"][k] for x, t in zip(w, styles)))
    base = next((t["values"] for t in styles if t["id"] == "kill_impact"), styles[int(np.argmax(wf))]["values"])
    out.update({k: base[k] for k in templates.WORDS}, look="none", open="strong", close="kill", **{k: base[k] for k in templates.COLOURS})
    out.update({k: max(out[k], base[k]) if k != "tint" else base[k] for k in ("ca", "bloom", "glow", "wave", "smear", "drain", "breath", "contrast", "tint", "sat")})
    stage = {}                                              # how the kill is staged: decided by the edits and learned styles closest to this pace
    for w, t in zip(wp, styles):
        if t["values"]["burst"] > .1:
            stage[t["values"]["build"]] = stage.get(t["values"]["build"], 0) + w
    if stage:
        kind = max(stage, key=stage.get)
        some = [(w, t["values"]) for w, t in zip(wp, styles) if t["values"]["burst"] > .1 and t["values"]["build"] == kind]
        total = sum(w for w, _ in some)
        out["build"] = kind
        for k in ("burst", "burst_len", "build_len"):
            out[k] = float(sum(w * v[k] for w, v in some) / total)
        out["burst"] = max(out["burst"], .75)
        out["wave"] *= .5                                   # one strong idea per kill, not everything at once
    out["melt"] = .4
    votes = {"whip": .5, "zoom": .4, "spin": .2, "flash": .15, "dissolve": .3, "window": .05}  # what the closest styles use; never a dip to black in the middle of a fight
    for w1, w2, t in zip(wp, wf, styles):
        for c in t["values"]["transitions"]:
            if c in votes:
                votes[c] += w1 + w2
    out["transitions"] = sorted(votes, key=lambda c: -votes[c])
    out.update(trans=max(out["trans"], 1.1), cuts=min(out["cuts"], .15), span=.16, every=0)
    scale = want_force / max(force(out), .1)                # between two styles there is still exactly the strength the song asks for
    for k in ("zoom", "shake", "flash"):
        out[k] = min(out[k] * scale, {"zoom": .27, "shake": .026, "flash": .22}[k])
    near = sorted(zip(wp + wf, [t["name"] for t in styles]), reverse=True)[:3]
    return out, [n for _, n in near]


def compose(lib, game, music, t0, length, idea, way):
    """The parts of the edit for one idea. Returns (parts, facts for the explanation)."""
    styles, parts, facts = teachers(lib, game), [], []
    whole = song_part(music, t0, t0 + length)
    cuts = sections(music, t0, length)
    for a, b in cuts:
        s = song_part(music, a, b)
        v, near = mix(styles, float(np.clip(.28 + .55 * s["drive"] + idea["pace"], 0, 1)), float(np.clip(.62 + .6 * s["drive"], .75, 1.05)))
        if idea.get("like"):
            v.update({k: idea["like"]["values"][k] for k in PACING})
            if idea["like"]["category"] == EDITS and idea["like"]["values"]["burst"] > .3:      # a whole way of showing a kill, not only its rhythm
                x = idea["like"]["values"]
                v.update({k: x[k] for k in ("build", "burst", "burst_len", "build_len", "melt", "blur", "spark", "transitions")}, zoom=min(v["zoom"], .18))
            near = [idea["like"]["name"]] + [n for n in near if n != idea["like"]["name"]][:2]
        ph = approach.ALL[way]                              # one way of thinking for the whole edit, its strength follows the song
        v.update(ph["pace"], approach=way, transitions=sorted((k for k in ph["joins"] if k in templates.CUTS), key=lambda k: -ph["joins"][k]))
        if not (idea.get("like") and idea["like"]["values"]["build"] != "none"):
            v["build"] = {"stage": "dark", "outline": "outline"}.get(way, "none")
        v["cuts"] = 0.45 if way in ("cinematic", "velocity", "dream", "stage", "outline") else 0.75
        total = whole["kick"] + whole["snare"] + 1e-6
        lean = {"song": whole["kick"] / total, "kick": .8, "snare": .2}[idea["listen"]]
        v["w_beat"], v["w_kick"], v["w_snare"] = 1.0, .7 + 1.5 * lean, .7 + 1.5 * (1 - lean)
        parts.append({"to": 1.0 if b == cuts[-1][1] else (b - t0) / length, "values": v, "id": "auto"})
        facts.append({"drive": round(s["drive"], 2), "near": near, "at": round(a - t0, 1)})
    return parts, facts


def judge(plan, media, music):
    """How good a finished plan is, measured the same way whatever idea it came from."""
    beats = planner.accents(music, {"w_beat": 1, "w_kick": 1.3, "w_snare": 1.3, "w_hat": .3})
    t, s = np.array([a["t"] for a in beats]), np.array([a["s"] for a in beats])
    top = max(float(np.percentile(s, 88)), 1e-6)
    kills, near, drop, idle, lengths = [], [], 0, 0.0, []
    for shot in plan["shots"]:
        times = [i["t"] for i in shot["impacts"]]
        lengths.append(shot["end"] - shot["start"])
        idle += max(0, times[0] - shot["start"] - .9) + max(0, shot["end"] - times[-1] - .9) + sum(max(0, y - x - 1.1) for x, y in zip(times, times[1:]))
        for i in shot["impacts"]:
            j = int(np.abs(t - i["t"]).argmin())
            on = max(0.0, 1 - abs(t[j] - i["t"]) / .09)
            near.append(on)
            if planner.decisive(i):
                kills.append(on * min(s[j] / top, 1))
                drop += beats[j]["drop"] and on > .4
    total = sum(any(planner.decisive(e) and e.get("on", True) for e in m.get("events") or []) for m in media if m.get("same_as", m["id"]) == m["id"])
    good = {"kills": 3 * float(np.mean(kills)) if kills else 0, "shown": 2 * min(len(kills) / total, 1) if total else 0,
            "hits": 1.5 * float(np.mean(near)), "drop": 1.0 * bool(drop), "idle": -3.5 * idle / max(sum(lengths), 1),
            "rhythm": .6 * min(float(np.std(lengths) / np.mean(lengths)), .4) / .4,
            "plays": .5 * float(np.mean([min(x["score"], 2.5) for x in plan["shots"]]))}
    return float(sum(good.values())), good


BUDGET = 25                                                 # seconds for trying edits


def ideas(lib, game, drive):
    """What to try, most promising first: mixtures, and the pacing of single styles close to what the song asks for."""
    want = .28 + .55 * drive
    near = sorted(teachers(lib, game), key=lambda t: abs(pace(t["values"]) - want) - .08 * (t["category"] == "Learned") - .05 * (t["category"] == "Mine"))
    own = [{"name": f"cut like {t['name']}", "pace": 0.0, "listen": "song", "like": t} for t in near]
    mixed = [{"name": "a mix of the styles that fit", "pace": 0.0, "listen": "song"}, {"name": "a faster mix", "pace": .22, "listen": "song"},
             {"name": "a mix with more room for each fight", "pace": -.22, "listen": "song"}]
    return mixed[:1] + own[:3] + mixed[1:] + own[3:]


def words(x):
    return "calm" if x < .42 else "medium" if x < .62 else "hard"


def choose(media, music, settings, game, locked=None, tick=lambda p: None, stop=lambda: False, avoid=None, order=None):
    """(plan, made): the best plan, and the values and reasons behind it. Raises PlanError if nothing fits."""
    lib = templates.load()[0]
    length, seed, start = float(settings["length"]), settings["seed"], settings.get("music_start")
    second, share = settings.get("second"), settings.get("share", 0)
    look = lambda parts: {**templates.resolve("auto", settings["sliders"], second, share, made=parts), "force": list(settings.get("force") or [])}
    planner.link_copies(media)
    who = [m for m in media if m["same_as"] == m["id"]]
    span = min(length, max(4.0, 3.0 * len(who)))            # clips are shown once, so few clips make a short edit
    default = planner.music_start(music, span, start)
    tried, error = [], None
    part = song_part(music, default, default + span)
    kinds = [s for s in song.structure(music)["sections"] if s["b"] > default and s["a"] < default + span]
    calm = sum(min(s["b"], default + span) - max(s["a"], default) for s in kinds if s["kind"] in song.QUIET) / max(span, 1)
    recent = (avoid or {}).get("recent")
    fits = approach.pick(game, part["drive"], {s["kind"] for s in kinds}, calm, [e["way"] for e in recent or []])
    way = fits[0] if recent else fits[(seed - 1) % 4]                              # another variation is another way of editing, not the same one again

    def attempt(idea, begin):
        nonlocal error
        t0 = default if begin is None else begin
        parts, facts = compose(lib, game, music, t0, span, idea, way)
        try:
            plan = planner.build(media, music, look(parts), length, seed, begin, locked, avoid=avoid, order=order)
            parts, facts = compose(lib, game, music, plan["music_start"], plan["length"], idea, way)     # now the real length is known
            planner.finish(plan, media, music, look(parts))
            planner.require(plan, media, music, look(parts))
        except planner.PlanError as e:
            error = error or e
            return
        score, detail = judge(plan, media, music)
        score += 1.5 * plan["review"]["score"] / 100         # variety, room to breathe and pacing of the finished timeline
        for back, e in enumerate((recent or [])[:3]):        # among equals, the one that looks least like your last edits
            mine = set((plan.get("ideas") or {}).values())
            score -= 1.2 * 0.6 ** back * len(mine & set(e["ideas"])) / max(len(mine), 1)
        tried.append((score, idea, plan, parts, facts, detail))
    began = time.time()
    todo = ideas(lib, game, part["drive"])
    for k, idea in enumerate(todo):
        used = time.time() - began
        if stop() or (tried and used * (k + 1) / max(k, 1) > BUDGET):
            break
        attempt(idea, start)
        tick(max((k + 1) / (len(todo) + 1), (time.time() - began) / BUDGET * .95))
    if not tried:
        raise error or planner.PlanError("No edit fits these clips and this song.")
    if start is None and not stop():                        # another drop of the song may suit these clips better
        idea = max(tried, key=lambda x: x[0])[1]
        for d in sorted(music["drops"], key=lambda d: -d["s"])[1:3]:
            begin = max(0.0, d["t"] - .38 * span)
            if abs(begin - default) > 3 and begin + span < music["duration"] - 1:
                attempt(idea, begin)
    tick(1)
    order = sorted(tried, key=lambda x: -x[0])
    score, idea, plan, parts, facts, detail = order[0]
    levels = [words(f["drive"]) for f in facts]
    names = list(dict.fromkeys(n for f in facts for n in f["near"]))[:4]
    if len(set(levels)) > 1:
        text = "The song goes " + ", then ".join(l for l, p in zip(levels, [None] + levels) if l != p) + ", and the effects follow it."
    else:
        text = f"This part of the song is {levels[0]} all the way through."
    why = [text, f"Edited the {way} way: {approach.ALL[way]['about']}.", "Learned mostly from " + ", ".join(names) + ".",
           f"Tried {len(tried)} different edits and kept the best: {idea['name']}" + (", with a kill on the drop." if detail["drop"] else ".")]
    return plan, {"parts": parts, "why": why, "idea": idea["name"], "scores": [[x[1]["name"], round(x[0], 2)] for x in order]}
