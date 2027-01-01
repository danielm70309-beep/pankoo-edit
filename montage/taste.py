"""What you like. Every clip of an edit can be rated; together with what was in it, the ratings say how the next edits should be.
Nothing is changed for good: all of it is worked out again from the ratings, so a rating or a whole conclusion can be taken back."""
import math
import os
import time

ON = os.environ.get("PANKOO_DEMO") == "1"                   # only in the demo until it has proved itself
NOW = {}                                                    # the conclusions every edit uses, see learn
WHY = ("many", "few", "wrong", "before", "after", "slower", "faster", "join")
NEVER = 0.35                                                # liked less than this: not used any more


def note(notes, key, good, why, seen, text=""):
    """Add a rating, or replace the one this clip of this edit already has. good None takes it back."""
    rest = [n for n in notes if n["key"] != key]
    if good is None:
        return rest
    return (rest + [{"key": key, "at": time.time(), "good": bool(good), "why": [] if good else [w for w in WHY if w in why],
                     "text": str(text)[:500], **seen}])[-600:]


def learn(notes, forgot=None):
    """Ratings -> conclusions: {"fx": {effect: taste}, "join": {transition: taste}, "way": {approach: bonus}, amount, before, after, slow, count}"""
    forgot = forgot or {}
    fx, join, way, sums, count = {}, {}, {}, dict.fromkeys(("amount", "before", "after", "slow"), 0.0), {}

    def add(box, kind, name, v, n):
        key = f"{kind}:{name}" if name else kind
        if n["at"] <= forgot.get(key, 0):
            return
        box[name or kind] = box.get(name or kind, 0) + v
        count[key] = count.get(key, 0) + 1
    for n in notes:
        if n.get("whole"):                                  # the edit as a whole speaks for its way of editing
            add(way, "way", n["way"], 0.25 if n["good"] else -0.35, n)
            if n["good"]:
                continue
        elif n["good"] or "wrong" in n["why"]:
            for f in n["fx"]:
                add(fx, "fx", f, 0.25 if n["good"] else -0.6, n)
        if not n.get("whole") and n["join"] != "cut" and (n["good"] or "join" in n["why"]):
            add(join, "join", n["join"], 0.25 if n["good"] else -0.6, n)
        for w, kind, v in (("many", "amount", -0.3), ("few", "amount", 0.3), ("before", "before", 0.5), ("after", "after", 0.35), ("slower", "slow", 0.25), ("faster", "slow", -0.35)):
            if w in n["why"]:
                add(sums, kind, None, v, n)
    fit = lambda v, a=-1.5, b=0.7: round(math.exp(min(max(v, a), b)), 3)
    return {"fx": {k: fit(v) for k, v in fx.items() if abs(v) > 0.01}, "join": {k: fit(v) for k, v in join.items() if abs(v) > 0.01},
            "way": {k: round(min(max(v, -1.2), 0.6), 3) for k, v in way.items() if abs(v) > 0.01},
            "amount": fit(sums["amount"], -1.2, 0.7), "before": min(round(sums["before"], 2), 2.0), "after": min(round(sums["after"], 2), 1.0),
            "slow": fit(sums["slow"], -1.5, 0.6), "count": count}


def apply(v):
    """Put the conclusions into the values of a style."""
    t = NOW
    if not t:
        return v
    v["likes"], v["likes_join"], v["amount"] = t["fx"], t["join"], t["amount"]
    v["off"] = sorted({*v["off"], *(k for k, x in t["fx"].items() if x < NEVER)})
    v["no_joins"] = sorted({*v["no_joins"], *(k for k, x in t["join"].items() if x < NEVER)})
    v["lead"], v["linger"] = v["lead"] + t["before"], v["linger"] + t["after"] + 0.3 * max(t["slow"] - 1, 0)
    v["ask"] = [v["ask"][0] + t["before"], v["ask"][1] + t["after"]]
    v["velocity"] = 0.0 if t["slow"] < 0.4 else v["velocity"] * t["slow"]      # three times "less" means none
    v["patience"] = max(t["slow"] - 1, 0)                   # also in a style that hardly slows down by itself
    if v["patience"]:
        v["velocity"] = max(v["velocity"], 0.6)
    v["spare"] = t["amount"] < 0.6 or v.get("spare") and t["amount"] < 1.3      # much less: one thing per kill, in every style
    return v
