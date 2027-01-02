"""One effect by itself, a few seconds long, on your own clips: what Style shows in "See every effect"."""
import copy
import hashlib
import json

from . import director, fx, moments, planner, render, templates

WAY = {"whip": " left", "slide": " left", "push": " left", "swipe": " left", "wipe": " left", "warp": " up left"}
LEAD = {"stack": 2.3, "ring": 1.5, "portal": 1.3, "iris": 1.4, "swipe": 1.2}


def known(key):
    return key in fx.PICKS or key in ("front", "portal") or key in templates.CUTS and key != "cut"


def plan_for(key, plan, media, music, look):
    """A tiny edit with nothing but this effect, made of clips the edit shows: (plan, media)."""
    t0, by_id = plan["music_start"], {m["id"]: m for m in media}
    first = {**director.ready(templates.at(look, 0.0, 0)), "force": 1.0, "force_shake": 1.0}
    blank = lambda s, a, b, src, hits: {**{k: v for k, v in copy.deepcopy(s).items() if k not in ("rate", "tempo", "glide", "dark", "front", "still", "limit")}, "start": round(a, 5), "end": round(b, 5),
                                        "src": round(src, 5), "impacts": hits, "main": hits[0]["t"], "cues": [], "calm": False, "ov": {}, "trans": {"kind": "cut", "power": 0}}
    good = [s for s in plan["shots"] if s["impacts"][-1]["type"] != moments.DEATH]
    if not good:
        raise ValueError("Add a clip with a kill first.")

    def clear(s, a, b):
        """Nothing but the fight between these two times of the recording."""
        m = by_id[s["media"]]
        return a >= 0.05 and b <= m["duration"] - 0.1 and not any(p < b and q > a for p, q in (m.get("inventory") or []) + (m.get("blocked") or []) + [(d - 0.05, 9e9) for d in m.get("deaths") or []])
    if key in fx.PICKS:
        kill = lambda s: s["impacts"][-1]

        def after(s):                                       # seconds that can be seen after the kill
            m, k = by_id[s["media"]], kill(s)["src"]
            return min([1.25, m["duration"] - k - 0.1] + [p - k - 0.03 for p, q in (m.get("inventory") or []) + (m.get("blocked") or []) if q > k] + [d - k - 0.1 for d in m.get("deaths") or [] if d > k])
        s = max(good, key=lambda s: (clear(s, kill(s)["src"] - 0.75, kill(s)["src"] + 0.1), round(after(s), 1)))
        h = {k: v for k, v in kill(s).items() if k not in ("idea", "level", "act")}
        before = min(0.75, h["src"] - 0.05)
        shot = blank(s, t0, t0 + before + max(after(s), 0.2), h["src"] - before, [{**h, "t": round(t0 + before, 5)}])
        shots, shot["ov"] = [shot], {"effect": key}
    else:
        lead = LEAD.get(key, 0.95)
        begin = lambda s: planner.src_start(s)
        late = lambda s: s["impacts"][-1]["src"]
        b = max(good, key=lambda s: (clear(s, begin(s), begin(s) + lead + 0.8), s["end"] - s["start"]))
        at = None
        if key == "portal":                                 # a clip in which the enemy stands well
            from . import shape
            ready = next((s for s in good if s["trans"].get("at") and clear(s, s["trans"]["at"] - 0.8, s["trans"]["at"] + 0.9)), None)      # the edit has one already
            if ready:
                b, at = ready, ready["trans"]["at"]
            for s in () if ready else sorted(good, key=lambda s: s["start"] - s["end"]):
                got = [t for _, t in shape.stands(str(by_id[s["media"]]["path"]), max(begin(s), 0.9), begin(s) + 2.6) if clear(s, t - 0.8, t + 0.9)]
                if got:
                    b, at = s, got[0]
                    break
            if at is None:
                raise ValueError("None of your clips shows an enemy standing in clear view.")
        others = [s for s in good if s["media"] != b["media"]] or good
        a = max(others, key=lambda s: (clear(s, late(s) - 0.9, late(s) + 1.0), by_id[s["media"]]["duration"] - late(s)))
        cut = t0 + 1.0
        src = at - 0.75 if at else begin(b)
        one = blank(a, t0, cut, max(late(a) - 0.7, 0.05), [{**a["impacts"][-1], "t": round(t0 + 0.7, 5)}])
        two = blank(b, cut, cut + lead + 0.7, src, [{**b["impacts"][0], "t": round(cut + lead, 5), "src": round(src + lead, 5)}])
        shots = [one] if key == "front" else [one, two]
        if key == "portal":
            two.update(still=at, trans={"kind": "portal", "power": 0.95, "span": 0.75, "hold": 0.25, "looked": [0.75], "at": at, "why": "your choice"})
        elif key != "front":
            two["trans"] = {"kind": key + WAY.get(key, ""), "power": 1.0, "why": "your choice"}
            director.swipes(shots, music, [first] * 2)
            director.overlaps(shots, media, [first] * 2, music)
    small = [{**m, "events": [], "same_as": m["id"]} for m in media]
    new = {**{k: v for k, v in plan.items() if k not in ("closing", "review", "sink")}, "shots": shots, "length": round(shots[-1]["end"] - t0, 5), "missing": []}
    if key in fx.PICKS:
        director.yours(shots, media, [first], moments.read(shots, media, music), 7)
        for c in shots[0]["cues"]:
            c.setdefault("x", 0.5), c.setdefault("y", 0.42)
    if key == "front":
        new = director.closing(new, media, music, {**look, "force": ["front"]})
        if not new["shots"][-1].get("front"):
            raise ValueError("None of your clips shows an enemy standing in clear view.")
    return new, small


def make(key, plan, media, music, look, folder, cancel=None):
    """The finished little video. Made once, then it is there at once."""
    if not known(key):
        raise ValueError("Unknown effect")
    if not plan or not media or not music:
        raise ValueError("Add clips and a song and arrange an edit first. The effects are shown on your own clips.")
    about = json.dumps([render.ENGINE, key, sorted(s["media"] + str(by) for s, by in ((s, next(m["path"] for m in media if m["id"] == s["media"])) for s in plan["shots"])), look.get("style")], sort_keys=True, default=str)
    target = folder / f"{key}_{hashlib.sha1(about.encode()).hexdigest()[:12]}.mp4"
    if not target.exists():
        small, clips = plan_for(key, plan, media, music, look)
        render.render(small, clips, music, look, {"aspect": "16:9", "codec": "h264", "framing": "crop", "gpu": True, "height": 540, "fps": 60, "quality": "small", "preset": "veryfast", "draft": True}, target, cancel, None, False, None, 2)
    return target
