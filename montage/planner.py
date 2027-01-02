"""Turn plays plus music into a timeline.

Two rules are built into the data, not left to settings:
* The fight runs at exactly 1.0x and nothing is ever faster than recorded. A shot is tied to
  the recording at its main hit. "rate" may slow it down after the last hit or before the first one.
* A recording appears once per edit, with its best moment. Copies of a recording count
  as the same one, and the finished plan is compared picture by picture.

Hits meet the music by choosing the play, the accent and the cut points."""
import bisect
import copy
import contextvars
import functools
import base64
import math
import random

import numpy as np

from . import approach, director, fx, templates
from .fatal import SHOWN
from .moments import DEATH, decisive

OVERLAP = director.OVERLAP                                  # the old clip keeps running under the new one


class PlanError(ValueError):
    pass


def elapsed(keys, t):
    """Seconds of recording that pass from the first speed key to song time t. Speed changes in straight lines between keys."""
    t, k, r = np.asarray(t, float), np.array([x[0] for x in keys]), np.array([x[1] for x in keys], float)
    total = np.concatenate([[0], np.cumsum(np.diff(k) * (r[1:] + r[:-1]) / 2)])
    i = np.clip(np.searchsorted(k, t, "right") - 1, 0, len(k) - 1)
    d = t - k[i]
    slope = np.append(np.diff(r) / np.maximum(np.diff(k), 1e-9), 0.0)
    return total[i] + r[i] * d + np.where(d > 0, slope[i], 0) * d * d / 2


def source_time(shot, t):
    """Recording time shown at song time t. The only time mapping in the program."""
    t = np.asarray(t, float)
    if not shot.get("rate"):
        return shot["src"] + (t - shot["start"])
    return shot["src"] + (shot["main"] - shot["start"]) + elapsed(shot["rate"], t) - elapsed(shot["rate"], shot["main"])


def speed_at(shot, t):
    keys = shot.get("rate")
    return np.interp(t, [k[0] for k in keys], [k[1] for k in keys]) if keys else np.ones_like(np.asarray(t, float))


def src_start(shot):
    return float(source_time(shot, shot["start"]))


def src_end(shot):
    return float(source_time(shot, shot["end"]))


# ---------- music side ----------

def accents(music, style):
    """Moments worth hitting, weighted by what this template listens to."""
    beats, out = music["beats"], []
    n = 0
    for b in beats:
        n = 0 if b["down"] and n >= 15 else n + 1
        out.append({"t": b["t"], "s": style["w_beat"] * (0.35 * b["s"] + (0.2 if b["down"] else 0.05)), "beat": True,
                    "phrase": n == 0})
        if n == 0:
            out[-1]["s"] += 0.2                             # the start of a musical phrase
    times = np.array([a["t"] for a in out]) if out else np.zeros(1)
    weight = {"kick": 0.5 * style["w_kick"], "snare": 0.45 * style["w_snare"], "hat": 0.12 * style["w_hat"]}
    for o in music["onsets"]:
        j = int(np.abs(times - o["t"]).argmin())
        if out and abs(times[j] - o["t"]) < 0.04:
            out[j]["s"] += weight[o["band"]] * o["s"]
            if o["band"] == "kick" and "snap" not in out[j]:
                out[j]["snap"] = o["t"]
        elif o["s"] > 0.55 and o["band"] != "hat":
            out.append({"t": o["t"], "s": 0.75 * weight[o["band"]] * o["s"], "beat": False, "phrase": False})
    for a in out:
        a["t"] = a.pop("snap", a["t"])                      # the drum itself, not the grid
        a["s"] = min(a["s"], 1.3) * (0.5 + 0.5 * energy_at(music, a["t"] + 0.1))
        a["drop"] = any(abs(a["t"] - d["t"]) < 0.09 for d in music["drops"])
        a["s"] += 1.0 if a["drop"] else 0
    loud = drums(music)
    for a in out:                                           # is there a drum you can hear, or only a line of the grid?
        near = [o for o in loud if abs(o[0] - a["t"]) <= 0.035]
        if near:
            best = max(near, key=lambda o: o[1])
            a["t"], a["felt"] = best[0], best[1]            # what you hear counts, not what was calculated
        else:
            a["felt"] = 0.0
    out.sort(key=lambda a: a["t"])
    clean = []
    for a in out:
        if clean and a["t"] - clean[-1]["t"] < 0.05:
            if a["s"] > clean[-1]["s"]:
                clean[-1] = a
            continue
        clean.append(a)
    return clean


def drums(music, least=0.5):
    """Kicks and snares that can really be heard: [(time, strength)]."""
    return sorted((o["t"], o["s"]) for o in music["onsets"] if o["band"] != "hat" and o["s"] >= least)


def energy_at(music, t):
    e = music["energy"]
    return e[min(max(int(t / music["energy_dt"]), 0), len(e) - 1)]


def music_start(music, length, start=None):
    if start is None:
        start = 0.0
        if music["duration"] > length + 2:
            if music["drops"]:
                start = max(music["drops"], key=lambda d: d["s"])["t"] - 0.38 * length
            else:                                           # no clear drop: the loudest stretch
                e = np.array(music["energy"])
                n = max(1, int(length / music["energy_dt"]))
                c = np.concatenate([[0], np.cumsum(e)])
                start = int((c[n:] - c[:-n]).argmax()) * music["energy_dt"] if len(e) > n else 0
    start = min(max(start, 0), max(0, music["duration"] - min(length + 1.5, music["duration"])))
    downs = [b["t"] for b in music["beats"] if b["down"]]
    if downs and start > 0:
        start = min(downs, key=lambda b: abs(b - start))
    return start


# ---------- the same footage twice ----------

def signature(m):
    if not m.get("sig"):
        return None
    return np.frombuffer(base64.b64decode(m["sig"]), np.int8).reshape(-1, 576).astype(np.float32)


def alike(a, b):
    """Row by row correlation of two fingerprints."""
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-6)


def same_moment(a, b, need=8):
    """Offset in rows where b continues to match a, or None. Different fights in the same
    place look similar for a moment; the same recording stays similar while things move."""
    if a is None or b is None or len(a) < need or len(b) < need:
        return None
    na = (a - a.mean(1, keepdims=True)); na /= np.linalg.norm(na, axis=1, keepdims=True) + 1e-6
    nb = (b - b.mean(1, keepdims=True)); nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-6
    m = na @ nb.T
    moving = np.concatenate([[1], np.linalg.norm(np.diff(na, axis=0), axis=1)])
    best = (0, None)
    for k in range(-len(a) + need, len(b) - need + 1):
        d = np.diagonal(m, k)
        mv = moving[max(0, -k):max(0, -k) + len(d)]
        run = np.convolve(d, np.ones(need) / need, "valid")
        alive = np.convolve(mv > 0.05, np.ones(need) / need, "valid")
        ok = np.where((alive > 0.5) & (np.convolve(d < 0.86, np.ones(need), "valid") < 0.5), run, 0)
        # The same arena looks alike for a second. The same recording stays alike for the whole time both show it.
        if len(ok) and ok.max() > max(best[0], 0.94) and d.mean() > 0.78 and (d > 0.8).mean() > 0.6:
            best = (float(ok.max()), k)
    return best[1]


_links = {}                                                 # planning asks the same question many times


def link_copies(media):
    """Give copies of one recording a shared clock, whatever the files are called."""
    key = tuple((m["id"], m.get("sig")) for m in media)
    if key in _links:
        for m, (same, shift) in zip(media, _links[key]):
            m["same_as"], m["same_shift"] = same, shift
        return [m["name"] for m in media if m["same_as"] != m["id"]]
    names = _link_copies(media)
    _links.clear()
    _links[key] = [(m["same_as"], m["same_shift"]) for m in media]
    return names


def _link_copies(media):
    for i, m in enumerate(media):
        m["same_as"], m["same_shift"] = m["id"], 0.0
        for o in media[:i]:
            k = same_moment(signature(o), signature(m))
            if k is not None:                               # row r of o equals row r + k of m
                m["same_as"] = o["same_as"]
                m["same_shift"] = o["same_shift"] - k * m["sig_dt"]
                break
    return [m["name"] for m in media if m["same_as"] != m["id"]]


# ---------- gameplay side ----------

STORY = 7.2                                                 # seconds of the last fight that are shown before your own death
LEAD = 0.95                                                 # seconds of fight a kill needs in front of it
AFTER = (0.5, 0.8)                                          # seconds shown after a kill
CLEAN = 0.23                                                # an inventory that opens later than this after a kill can be cut away in time


def deadly(c):
    """Ends in a kill, or in your own death."""
    return decisive(c["events"][-1])


def acts(m):
    """Everything the player demonstrably did, so a pause between hits is not mistaken for standing around."""
    return sorted([e["t"] for e in m.get("events") or [] if e.get("on", True)] +
                  [u["t"] for u in m.get("uses") or [] if u["type"] in ("pearl", "crystal", "obsidian", "retotem", "anchor")])


def retotems(m):
    """(pop, refilled) pairs. Refilling the totem in the middle of a fight is skill, not a menu."""
    return [(u["t"] - u["took"], u["t"]) for u in m.get("uses") or [] if u["type"] == "retotem"]


def worth(group, style, m, moves):
    """How much a viewer gets out of a play, per second of screen time."""
    times = [e["t"] for e in group]
    a, b = times[0], times[-1]
    kill = [e for e in group if "kill" in e["type"]]
    hand = any(e["type"] == "marked by hand" for e in group)
    chain = max(e.get("chain", 1) for e in group)
    v = 0.0
    for p, e in zip([None] + group[:-1], group):
        c = e.get("chain", 1)
        x = 0.42 * style["p_single"] if c == 1 else (0.55 + 0.07 * min(c - 2, 4)) * style["p_chain"]
        if c > 1 and p and e["t"] - p["t"] < 0.2:
            x += 0.12 * style["p_chain"]                    # as fast as it gets
        v += x * (0.6 + 0.4 * e.get("conf", 1))
    refills = [(p, q) for p, q in retotems(m) if a - 0.6 <= p <= b and any(0 < t - q < 1.5 for t in times)]
    quick = min([q - p for p, q in refills] or [9])
    v += sum(0.55 if q - p < 0.25 else 0.35 if q - p < 0.42 else 0.05 for p, q in refills[:3])
    popped = sum(bool(e.get("pop")) for e in group)
    v += 0.30 * min(popped, 4)
    pearls = [u["t"] for u in m.get("uses") or [] if u["type"] == "pearl" and a - 1.5 <= u["t"] <= b and any(0 < t - u["t"] < 1.6 for t in times)]
    v += 0.12 * min(len(pearls), 3)
    span = b - a
    v /= (span + 1.6) ** 0.62                               # a long shot has to stay busy to earn its time
    stops = [a] + [t for t in moves if a < t < b] + [b]
    v -= 0.30 * sum(max(0, y - x - 1.0) for x, y in zip(stops, stops[1:]))
    if kill:
        late = [p for p, q in retotems(m) if 0 <= kill[-1]["t"] - p <= 4] or \
            [e["t"] for e in m.get("events", []) if e["type"] == "own totem pop" and 0 <= kill[-1]["t"] - e["t"] <= 4]
        v += 0.9 * style["p_kill"] + 0.2 * bool(late) + 0.45 * min(len(kill) - 1, 4)
        signs = kill[-1].get("signs") or {}
        v += 0.45 * float(signs.get("items", 0)) + 0.2 * bool(signs.get("body"))      # a kill you can see: loot and a falling body
        v -= 0.35 * (kill[-1] is not group[-1])             # the kill is the end of the story
    elif group[-1]["type"] == DEATH:
        v += 0.7 * style["p_kill"] + 0.35                  # the story of the fight, only without the victory
    elif group[-1].get("chain", 1) > 1:
        v += 0.08
    v += 0.8 if hand else 0
    anchors = sum(bool(e.get("anchor")) for e in group)
    tags = [t for t, ok in (("kill", kill), ("your death", group[-1]["type"] == DEATH), ("clutch", kill and late), (f"retotem {quick:.2f} s", refills),
                            (f"{popped} totem pops" if popped > 1 else "totem pop", popped), (f"{anchors} anchors", anchors > 1), ("pearl", pearls),
                            (f"{chain} hit chain" if chain > 3 else {2: "double tap", 3: "triple tap"}.get(chain, ""), chain > 1 and m.get("detector") != "feed"),
                            ({2: "double kill", 3: "triple kill", 4: "four kills"}.get(len(kill), "ace"), len(kill) > 1),
                            ("your pick", hand)) if ok]
    return max(v, 0.02), tags or ["single hit"]


COMBO = (4.3, 3.0, 2.0, 1.3, 0.0)                                     # seconds of combo in front of a kill: as much as the length of the edit allows


def slips(hits):
    """Anchors that went wrong: one alone, nobody was hit by it, and the fight stops for it. Nobody wants to see that in front of a kill."""
    return [e["t"] for p, e, n in zip([None] + hits, hits, hits[1:]) if e["type"] == "anchor" and not e.get("pop") and not e.get("hand")
            and n["t"] - e["t"] > 0.8 and (p is None or e["t"] - p["t"] > 0.5)]


def whole(hits, combo):
    """A chain that runs into the kill and is longer than the combo may be: {kill: where to start}. At its first hit, and if that is
    far too long at the first hit that fits. Otherwise only the last hit of the longest chain would be shown."""
    out = {}
    for j, e in enumerate(hits):
        k = next((i for i, h in enumerate(hits) if e["t"] - h["t"] <= combo), j)
        if combo and decisive(e) and 0 < k < j and hits[k].get("chain", 1) > 1 and hits[k]["t"] - hits[k - 1]["t"] < 0.6:
            i = k
            while i and hits[i].get("chain", 1) > 1 and hits[i]["t"] - hits[i - 1]["t"] < 0.6:
                i -= 1
            out[j] = i if e["t"] - hits[i]["t"] <= 1.5 * combo else k
    return out


def plays(media, style, beat=0.5, ease=0, combo=None):
    """Complete plays: setup, execution, outcome. A play may be one double tap or a whole exchange that ends in the
    kill. It never starts or stops inside a chain, and never stops just before the next hit."""
    out, asked = [], style.get("combo", 0.0) if combo is None else min(combo, style.get("combo", 0.0))
    for m in media:
        combo = 0.0 if m.get("detector") == "feed" else asked
        hits = sorted((e for e in m.get("events") or [] if e.get("on", True)), key=lambda e: e["t"])
        moves, refills = acts(m), retotems(m)
        blocked, hidden = m.get("blocked", []), m.get("hidden", [])
        inventory = [[p, q] for p, q in m.get("inventory", [])]
        menus = [[p, q] for p, q in inventory if not any(p < y + 0.1 and q > x - 0.1 and q - p < 0.5 for x, y in refills)]
        ends = any(decisive(e) for e in hits)               # there is a kill or your own death: nothing else will do as the payoff
        by_hand = not ends and any(e["type"] == "marked by hand" for e in hits)
        walls = [0.0] + [t for p, q in blocked for t in (p, q)] + [m["duration"] - 0.04]
        tale = ends and not any("kill" in e["type"] for e in hits)      # you die here: the combo before it is what there is to see
        more = float(m.get("more") or 0)                    # seconds you asked for in front of this clip
        mine, missed, chained = [], slips(hits) if ends and not more else [], whole(hits, combo) if ends else {}
        for i, first in enumerate(hits):
            inside = i and hits[i]["t"] - hits[i - 1]["t"] < 0.6 and first.get("chain", 1) > 1
            if inside and i not in chained.values():
                continue
            for j in range(i, len(hits)):
                g = hits[i:j + 1]
                a, b = first["t"], hits[j]["t"]
                kill = decisive(hits[j])
                all_ = chained.get(j) == i
                if inside and kill and not all_:
                    continue
                if ends and not all_ and b - a > (STORY if tale else (combo or style["fight"]) if kill else 7):   # the killing combo, not the whole fight
                    break
                if b - a > max(style["longest"] - 0.9, (combo if kill else 7) if ends else 0) and not tale and not all_:
                    break
                if j > i:
                    stops = [hits[j - 1]["t"]] + [t for t in moves if hits[j - 1]["t"] < t < b] + [b]
                    if max(y - x for x, y in zip(stops, stops[1:])) > (3.2 if tale else 2.6 if m.get("detector") == "feed" and any(decisive(e) for e in g[:-1]) else (2.5 if combo and hits[j - 1].get("pop") else 2.2 if combo else 1.15) if ends else 2 * style["gap"]):
                        break
                if ends and not kill or any(a <= t < b for t in missed) or m.get("show") and a < m["show"] + 0.1:
                    continue
                if by_hand and not any(e["type"] == "marked by hand" for e in g):
                    continue                                # you showed which moment it is
                nxt = hits[j + 1]["t"] if j + 1 < len(hits) else None
                after = AFTER[0] if kill else 0.4
                if nxt and not kill and (nxt - b < 0.55 or hits[j + 1].get("chain", 1) > 1):
                    continue                                # something is still going on
                if any(p <= x["t"] <= q for p, q in blocked for x in g):
                    continue
                lo, hi = max(w for w in walls if w <= a), min([w for w in walls if w >= b] or [m["duration"] - 0.04])
                lo = max([lo] + [t + 0.55 for t in missed if t + 0.75 < a])      # its explosion is over
                fell = hits[j]["type"] == DEATH
                hi = min([hi] + [d for d in m.get("deaths", []) + [e["t"] for e in hits if e["type"] == DEATH] if d > b + 0.03] + [b + SHOWN] * fell)
                if nxt and not kill:
                    hi = min(hi, nxt - 0.12)
                if i and not kill:
                    lo = max(lo, hits[i - 1]["t"] + 0.12)
                c = {"id": f"{m['id']}:{first['id']}-{hits[j]['id']}", "media": m["id"], "events": g,
                     "need": [max(a - 0.45, lo), b + after],   # from the obsidian placement to the reaction
                     # at least one beat of freedom on both sides, so a hit can find its accent
                     "room": [max(lo, a - max(style["setup"], 0.47 + 1.05 * beat) - ease * beat),
                              min(hi, b + max(style["tail"] + 0.3 * kill, after + 1.05 * beat) + ease * beat)]}
                if kill:
                    c["around"] = hits[i:] if m.get("show") or m.get("lead") else hits      # earlier hits may be in the picture too. Not while the clip stands still
                    # 0.5 to 0.8 s of outcome; the last shot of the edit may breathe
                    hi = min([hi] + [p - 0.03 for p, q in inventory if p >= b + CLEAN])      # out before the inventory opens
                    c["covered"] = any(p < b + CLEAN and q > b + 0.05 for p, q in inventory)      # it would be visible in the edit
                    c["last"] = min(hi, b + 1.3 + style["linger"] + max(style["fade_out"], 0.5))      # a good second of picture, then the fade
                    # In after the last inventory, unless that would leave too little of the fight. Then well before it.
                    free = lo
                    for p, q in sorted(inventory, reverse=True):
                        if q < b and q > lo and not ((fell or combo) and q - p < 0.3 and (p > a if fell else sum(x["t"] < p for x in g) > 1)):      # a quick retotem does not cut a combo in two, one single hit before it is no combo yet
                            if q + 0.05 <= b - LEAD:
                                lo = q + 0.05
                                break
                            c["need"][0] = min(c["need"][0], p - 0.45)
                    c["need"][0] = max(lo, min(c["need"][0], b - 1.0))      # time to see who is fighting
                    if lo > b - 1.45:                       # squeezed in after an inventory: keep some freedom to meet the beat
                        c["need"][0] = max(lo, min(b - 0.72, a - 0.12 if a > lo else b))
                    c["room"][0] = max(lo, min(c["room"][0], c["need"][0] - 0.3 - 1.05 * beat - ease * beat))
                    if b - a <= 0.7:                        # one blow: just enough to see the fight
                        c["room"][0] = min(max(min(c["room"][0], max(lo, b - 1.75 - style["lead"])), b - 1.75 - style["lead"] - 0.5 * ease * beat), c["need"][0])
                    if b - a > 0.7:                         # a fight is already going on: no running up to it first
                        c["room"][0] = min(max(c["room"][0], a - 0.95 - style["lead"] - 0.5 * ease * beat), c["need"][0])
                    spare = style["melt"] if style["trans"] > 0.05 and set(style["transitions"]) & set(OVERLAP) else 0     # footage left for the next blend
                    c["need"][1] = min(max(c["need"][1], min(c["need"][1] + 0.6 * style["linger"], hi - spare)), max(hi, b + 0.2))
                    c["room"][1] = max(c["need"][1], min(hi - spare, b + AFTER[1] + style["linger"]))
                    early, late = (x + y for x, y in zip(style.get("ask") or (0, 0), (0.5 * fell, 0)))      # your own extra seconds; how it came to your death takes a little longer
                    early += more
                    if more:                                # you want to see it, with an inventory in it if there is one
                        lo = free
                    if early:
                        c["need"][0] = max(lo, c["need"][0] - early); c["room"][0] = max(lo, min(c["room"][0], c["need"][0] - 0.6 * bool(more)))
                    if late:
                        c["need"][1] = max(c["need"][1], min(c["need"][1] + 0.4 * late, hi - spare)); c["room"][1] = max(c["room"][1], c["need"][1])
                    if m.get("lead"):                       # time for a big transition, see roomier
                        c["need"][0] = max(lo, min(c["need"][0], a - m["lead"]))
                        c["room"][0] = max(lo, min(c["room"][0], c["need"][0] - 0.35))
                    if m.get("show"):                       # the camera comes out of the enemy here, see revealed
                        c["need"][0] = max(lo, min(a - 0.2, m["show"] - 0.55))
                        c["room"][0] = max(lo, min(c["need"][0], m["show"] - 0.95))
                c["limit"] = hi                             # nothing after this may be shown
                c["edge"] = hi - (spare if kill else 0)
                c["stretch"], c["pace"] = 0.0, director.pace(m)
                slow = 0.0 if approach.ALL[style["approach"]]["time"].get("best") else style["velocity"] * (approach.ALL[style["approach"]]["time"]["out"] + style.get("patience", 0))
                if kill and not fell and slow > 0.25:                    # slow motion makes the outcome last longer than it was recorded
                    after_all = max([e["t"] for e in hits if e["t"] < hi] + [b])
                    c["stretch"] = round(min(1.5 * min(slow, 1.1), max(0.0, min(1.7, 0.95 / c["pace"] - 1) * (hi - after_all - director.GUARD))), 3)
                if kill and not fell and slow > 0.05 and 0.3 <= c["last"] - b < 1.1:      # too little left for an ending: time slows down in it instead of a sudden end
                    c["hold"] = 1.1 - (c["last"] - b)
                if c["need"][1] > hi or a - c["need"][0] < 0.2:
                    continue                                # starts or ends in the middle of the action
                c["score"], c["tags"] = worth(g, style, m, moves)
                if nxt and not kill and decisive(hits[j + 1]) and nxt - b < 1.6:
                    c["score"] *= 0.6                       # would stop right before the payoff
                if c.get("covered"):
                    c["score"] *= 0.4                       # another kill of this recording is the better choice
                c["main"] = max(g, key=lambda e: (e["strength"], e["t"]))
                span = c["need"][1] - c["need"][0]
                lost = sum(max(0, min(q, c["need"][1]) - max(p, c["need"][0])) for p, q in hidden + menus)
                c["score"] *= 1 - 0.8 * min(1, lost / span)  # menus and a face full of armour
                for p, q in menus:                          # do not open or close a shot on a menu
                    if p < c["need"][0] < q and q < a - 0.15:
                        c["need"][0] = q
                    if p < c["room"][0] < q < c["need"][0]:
                        c["room"][0] = q
                    if c["need"][1] < p < c["room"][1]:
                        c["room"][1] = p
                c["room"] = [min(c["room"][0], c["need"][0]), max(c["room"][1], c["need"][1])]
                if kill:                                    # these limits are hard
                    c["room"] = [max(c["room"][0], lo), min(c["room"][1], hi)]
                    c["need"] = [max(c["need"][0], lo), min(c["need"][1], hi)]
                    if c["need"][1] < b + 0.2 or b - c["need"][0] < 0.6:
                        continue
                    if tale or more or combo or m.get("show") or m.get("lead"):
                        c["long"] = c["room"][1] - c["room"][0]      # may be longer than the shots of this style
                mine.append(c)
        if ends:                                            # a kill you marked yourself is the one you want to see
            mine = [c for c in mine if any(decisive(e) and e.get("hand") for e in c["events"])] or mine
        if tale and mine:                                   # the whole combo, not a part of it
            full = max(len(c["events"]) for c in mine)
            mine = [c for c in mine if len(c["events"]) >= full - 1]
        elif combo and ends:                                # and what led to a kill belongs to the kill
            full = {}
            for c in mine:
                full[c["events"][-1]["id"]] = max(full.get(c["events"][-1]["id"], 0), len(c["events"]))
            mine = [c for c in mine if len(c["events"]) >= full[c["events"][-1]["id"]] - 1]
        size = {}                                           # several kills in one recording: the long fight is what it was saved for
        for j, e in enumerate(hits):
            if ends and decisive(e) and e["type"] != DEATH:
                i = j
                while i and hits[i]["t"] - hits[i - 1]["t"] < 2.0 and not decisive(hits[i - 1]):
                    i -= 1
                size[e["id"]] = 99 if e.get("hand") or e["type"] == "marked by hand" else j - i + 1
        for c in mine:
            n = max((size.get(e["id"], 0) for e in c["events"]), default=0)
            if n and n < 0.5 * max(size.values()):
                c["score"] *= 0.3
        mine.sort(key=lambda c: -c["score"])
        kept = []
        for c in mine:                                      # a few really different choices per recording
            a, b = c["events"][0]["t"], c["events"][-1]["t"]
            if all(abs(a - k["events"][0]["t"]) + abs(b - k["events"][-1]["t"]) > 0.7 for k in kept):
                kept.append(c)
            if len(kept) >= (6 if ends else 14):
                break
        out += kept
    return out


def motion(m, t, span=0.2):
    dt = m["motion_dt"]
    a, b = int(max(0, t / dt)), int((t + span) / dt) + 1
    if a >= len(m["dx"]):
        return 0.0, 0.0
    x, y = m["dx"][a:b], m["dy"][a:b]
    return sum(x) / len(x), sum(y) / len(y)


# ---------- placing one play ----------

def place(c, a, h, b, style, acc_t, acc_s, media):
    """Play c from song time a to b with its main hit on the accent at h."""
    src = c["main"]["t"] - (h["t"] - a)
    hits, on = [], 0.0
    for e in c["events"] if "around" not in c else [e for e in c["around"] if src + 0.1 <= e["t"] <= min(src + b - a - 0.1, c["limit"])]:
        t = a + e["t"] - src
        j = int(np.searchsorted(acc_t, t))
        j = min((k for k in (j - 1, j) if 0 <= k < len(acc_t)), key=lambda k: abs(acc_t[k] - t))
        off = t - acc_t[j]
        good = math.exp(-(off / 0.045) ** 2)
        on += good * acc_s[j]
        hits.append((t, e, off, good * acc_s[j]))
    return {"cluster": c["id"], "media": c["media"], "start": a, "end": b, "src": src, "main": h["t"], "accent": h["s"],
            "drop": h["drop"], "hits": hits, "sync": on, "play": c}


def audible(acc, beats):
    """The middles between two beats, the beats with a drum, and the loud drums. Made once per search: a long song has thousands."""
    return [(x + y) / 2 for x, y in zip(beats, beats[1:])], [h["t"] for h in acc if h["beat"] and h["felt"]], [h["t"] for h in acc if h["felt"] >= 0.8]


def options(c, a, style, acc, acc_t, beats, heard, last=False, limit=None):
    """Every natural way to start play c at song time a."""
    lo, hi = c["room"][0], c["need"][0]
    main, end = c["main"]["t"], c["events"][-1]["t"]
    first, final = np.searchsorted(acc_t, a + main - hi - 1e-6), np.searchsorted(acc_t, a + main - lo + 1e-6)
    # On the beat. Between two beats only if the recording leaves no other way
    halves, felt, loud = heard
    ways = acc[first:final]
    # Rather in a little later than next to the beat. But a combo is never cut into for a louder drum
    if deadly(c) and not any(h["beat"] and (h["felt"] or c.get("long")) or h["felt"] >= 0.8 for h in ways):
        late = max(hi, min(hi + 0.62, end - LEAD))
        ways = acc[np.searchsorted(acc_t, a + main - late - 1e-6):final]
    ways = [h for h in ways if h["beat"] and h["felt"]] or [h for h in ways if h["beat"] or h["felt"] >= 0.8] or [h for h in ways if min((abs(h["t"] - x) for x in halves), default=1) < 0.03] or ways
    for h in ways:
        src = main - (h["t"] - a)
        more = c.get("stretch", 0.0)
        slowish = more > 0.3
        e0, e1 = a + c["need"][1] - src, a + c["room"][1] - src + more
        if last and "last" in c:
            e1 = a + c["last"] - src + max(more, c.get("hold", 0.0))
            yield h, e1
            continue
        if deadly(c):                                       # cut on a beat, inside the time a kill needs
            kill = a + end - src
            if min(style["shortest"] * 0.8, 0.95) <= e1 - a <= max(style["longest"] + 0.8 + style["linger"] + style["lead"], c.get("long", 0) + 0.1) + more:
                edge = a + c.get("edge", c["room"][1]) - src
                e2 = max(e1, min(edge, kill + 1.2))         # the outcome may be seen a little longer, if the next beat is there
                left = a + c.get("limit", c["room"][1]) - src - kill - director.GUARD
                if c["events"][-1]["type"] == DEATH:        # your own death: real speed, and never the respawn screen
                    e2 = max(e1, min(edge, kill + 1.2))
                elif style["velocity"] > 0.05 and 0.08 < left < 0.75 and not approach.ALL[style["approach"]]["time"].get("best"):      # little footage left: time slows down until the beat
                    e2 = max(e2, min(kill + director.GUARD + left / c["pace"], kill + (1.7 if slowish else 0.95)))
                for goal in ([e0 + 0.12, e0 + 0.12 + 0.9 * more] if more > 0.3 else [e0 + 0.12]):     # out at once, or stay with the outcome
                    near = lambda grid, x, y: sorted((q for q in grid[bisect.bisect(grid, x - 1e-6):bisect.bisect(grid, y + 1e-6)]), key=lambda q: abs(q - goal))
                    soon = kill + (0.5 if edge - kill >= 0.5 else 0.42)
                    early = kill + (0.24 if c["events"][-1]["type"] == DEATH else 0.36)      # a little less to see, but the cut is heard: after your death the respawn screen is close
                    fit = near(felt, soon, e2) or near(felt, early, e2) or near(loud, early, e2) or near(beats, early, e2) or near(halves, early, e2)
                    # Two ways out: from only one, the next kill may have no drum it can reach
                    for b in fit[:2] if fit else [min(goal, (e0 + e1) / 2) if goal > e0 + 0.2 else (e0 + e1 - more) / 2]:
                        if limit is None or b <= limit:
                            yield h, b
            continue
        if last:                                            # let the ending breathe, close on a bar if one is near
            want = min(e1, a + end - src + max(1.0, style["tail"]))
            if want - (a + end - src) < 0.55:
                continue
            near = [t for t in beats if want - 0.3 <= t <= e1]
            yield h, near[0] if near else want
            continue
        ends = [t for t in beats if e0 <= t <= e1 and style["shortest"] <= t - a <= style["longest"]]
        for b in ends[:3]:
            if limit is None or b <= limit:
                yield h, b


SKIPPED = 12.0                                              # what leaving out a clip costs when you chose the order


halt = contextvars.ContextVar("halt", default=lambda: None)      # called between the steps of planning. It raises when you press Cancel


def unharmed(old, new):
    """No clip may lose its combo for a transition."""
    have = {s["media"]: len(s["impacts"]) for s in new["shots"]}
    return all(have.get(s["media"], 0) >= len(s["impacts"]) - 1 for s in old["shots"])


def revealed(plan, media, music, look, rest):
    """You want the camera to come out of the player, and no clip starts with a good view of one. Then a clip starts earlier, where the enemy stands well."""
    from concurrent.futures import ThreadPoolExecutor
    from . import shape
    if "portal" not in (look.get("force") or []) or "portal" not in plan.get("missing", []):
        return plan
    by_id, jobs = {m["id"]: m for m in media}, []
    for s in plan["shots"][1:]:
        m, begin, hits = by_id[s["media"]], src_start(s), [x["src"] for x in s["impacts"]]
        late = max(begin + 0.95, min(hits[1] + 0.3, hits[-1] - 0.9) if len(hits) > 2 else 0)       # the combo in front of the kill stays whole, but for one single hit
        if s.get("locked") or s.get("calm") or not m.get("path"):
            continue
        walls = [q for _, q in (m.get("inventory") or []) + (m.get("blocked") or []) if q < begin + 0.2]
        jobs.append((m, max([0.15, begin - 2.5] + [w + 0.4 for w in walls]), late, hits))
    seen = []
    with ThreadPoolExecutor(3) as pool:                     # looking takes time: stop once there is enough to choose from
        for k in range(0, len(jobs), 3):
            halt.get()()
            seen += pool.map(lambda j: shape.stands(j[0]["path"], j[1], j[2]), jobs[k:k + 3])
            if sum(q > 0.7 for got in seen for q, _ in got) >= 3:
                break
    some = [(sum(h < t + 0.1 for h in j[3]), -q, t, j[0], len(j[3])) for j, got in zip(jobs, seen) for q, t in got]
    for _, _, t, m, most in sorted((x for x in some if x[0] < 2), key=lambda x: x[:2])[:5]:
        try:
            new = build([{**x, "show": t} if x is m else x for x in media], music, look, *rest, plan["combo"])
        except PlanError:
            continue
        if "portal" not in new["missing"] and unharmed({"shots": [s for s in plan["shots"] if s["media"] != m["id"]]}, new) and next((len(s["impacts"]) for s in new["shots"] if s["media"] == m["id"]), 0) >= most - 1:
            new["asked"] = {m["id"]: {"show": t}}
            return new
    return plan


def roomier(plan, media, music, look, rest):
    """Sliding clips and the swipe need time between two fights. If you want them and no cut has it, one clip begins earlier."""
    force = set(look.get("force") or []) & {"swipe", *director.OVERLAP} - {"portal"}
    first = templates.at(look, 0.0)
    if approach.ALL[first["approach"]].get("slides") and "stack" not in first["no_joins"] and len(plan["shots"]) > 4:
        force.add("stack")                                  # the slides belong to this style
    less = lambda p: len(p["missing"]) + ("stack" in force and not any(s["trans"].get("slides") for s in p["shots"]))
    for _ in range(min(len(force), 3)):
        halt.get()()
        now = less(plan)
        if not now or not (force & set(plan["missing"]) or "stack" in force and not any(s["trans"].get("slides") for s in plan["shots"])):
            break
        asked, better = plan.get("asked") or {}, None
        for s in sorted(plan["shots"][1:], key=lambda s: s["start"] - s["impacts"][0]["t"]):
            if s.get("locked") or s.get("calm") or s["media"] in asked:
                continue
            wish = {**asked, s["media"]: {"lead": 1.9 if "stack" in force and not any(x["trans"].get("slides") for x in plan["shots"]) else 1.3 if "ring" in plan["missing"] else 1.1}}
            try:
                new = build([{**x, **wish.get(x["id"], {})} for x in media], music, look, *rest, plan["combo"])
            except PlanError:
                continue
            if less(new) < now and unharmed(plan, new):
                better = {**new, "asked": wish}
                break
        if not better:
            break
        plan = better
    return plan


def newcomers(plan, media, look, music, without, tries):
    """Would another try (combo, ease) offer a clip that this plan does not show? If not, searching again is a waste of time."""
    first, beat, who = dict(templates.at(look, 0.0)), 60 / max(music["bpm"], 60), {m["id"]: m["same_as"] for m in media}
    have = {who[s["media"]] for s in plan["shots"]} | set(plan["weak"]) | set(plan["brief"]) | set(without)
    return any(who[c["media"]] not in have for combo, ease in tries for c in plays(media, {**first, "longest": first["longest"] + ease * beat}, beat, ease, combo))


def build(media, music, look, length=30.0, seed=1, start=None, locked=None, without=(), avoid=None, order=None, combo=None):
    """Only plays that are worth it get in. If the template's own lead-in is too strict for the song, it may stretch by a beat or two.
    order: ids of the recordings in the order you want to see them. Without it the planner chooses.
    combo: seconds of combo in front of a kill. Without it as much as fits without losing a clip."""
    able = lambda p: [w for w in p["reach"] if w not in p["weak"] and w not in p["brief"]]
    if combo is None:
        best, error = None, None
        for c in COMBO if templates.at(look, 0.0).get("combo", 0) else (0.0,):
            if best is not None and not newcomers(best, media, look, music, without, [(c, e) for e in (0, 1, 2)]):
                continue                                    # every clip that can be shown is in already, or nothing new comes with this combo
            try:
                p = build(media, music, look, length, seed, start, locked, without, avoid, order, c)
            except PlanError as e:
                error = error or e
                continue
            if best is None or len(p["shots"]) > len(best["shots"]):
                best = p
            here = {m["same_as"] for m in media if m["same_as"] not in without and any(e.get("on", True) for e in m.get("events") or [])}
            if len(best["shots"]) >= len(here) - len(best["weak"]) - len(best["brief"]):
                break                                       # nobody is left out
        if best is None:
            raise error
        rest = (length, seed, start, locked, without, avoid, order)
        best = roomier(revealed(best, media, music, look, rest), media, music, look, rest)
        slid = lambda p: sum(len(s["trans"].get("slides") or []) for s in p["shots"])
        if slid(best):                                      # when everything has its place: time for slow motion in front of the slides, if nothing is lost by it
            for want in (0.72, 0.5):
                new = director.direct({**copy.deepcopy(best), "sink": want}, media, music, look)
                if len(new["missing"]) <= len(best["missing"]) and slid(new) >= slid(best):
                    best = new
                    break
        return director.closing(best, media, music, look)
    plan, error = None, None
    link_copies(media)
    wanted = len({m["same_as"] for m in media if m["same_as"] not in without and any(e.get("on", True) for e in m.get("events") or [])})
    for ease in (0, 1, 2):
        try:
            new = search(media, music, look, length, seed, start, locked, without, ease, avoid, order, combo)
        except PlanError as e:
            error = error or e
            continue
        if plan is None or new["quality"] > plan["quality"] + 1.0:
            plan = new
        if len(plan["shots"]) >= wanted - len(plan["weak"]) - len(plan["brief"]) or plan["length"] > 0.88 * length:
            break
    if plan is None:
        raise error
    notes = []
    if plan["length"] < 0.8 * length and len({s["media"] for s in plan["shots"]}) >= len({m["same_as"] for m in media}):
        notes.append(f"This edit is {plan['length']:.0f} s instead of {length:.0f} s, because every clip is shown once, with its best moment. "
                     "Add clips to make it longer.")
    shown = {next(m for m in media if m["id"] == s["media"])["same_as"] for s in plan["shots"]}
    out = [m["name"] for m in media if m["same_as"] == m["id"] and m["id"] not in shown and m["id"] not in without]
    if out:
        empty = [m["name"] for m in media if m["name"] in out and not any(e.get("on", True) for e in m.get("events") or [])]
        poor = [m["name"] for m in media if m["id"] in plan["weak"] and m["name"] not in empty]
        short = [m["name"] for m in media if m["id"] in plan["brief"]]
        rest = [n for n in out if n not in empty and n not in poor and n not in short]
        if short:
            notes.append(f"Left out because the inventory opens on top of the kill: {', '.join(short)}. "
                         "To use one anyway, open the clip and mark the kill.")
        if poor:
            notes.append(f"Left out because no kill and no death of yours was confirmed in them: {', '.join(poor)}. If there is one, open the clip and mark it.")
        fits = set(able(plan))
        tight = [m["name"] for m in media if m["name"] in rest and m["same_as"] not in fits]
        rest = [n for n in rest if n not in tight]
        if tight:
            notes.append(f"Left out because there is too little clean footage around the kill: {', '.join(tight)}. A longer edit does not change that.")
        if rest:
            notes.append(f"Left out: {', '.join(rest)}. Raise the length to fit more clips.")
        if empty:
            notes.append(f"No hits were found in {', '.join(empty)}. Mark one by hand in the Clips tab to use it.")
    guess = [m["name"] for m in media if m["id"] in plan["guess"] and m["id"] in shown]
    if guess:
        notes.append(f"No kill was confirmed in {', '.join(guess)}, so you see the best combo. If there is a kill, open the clip, pause on it and press Kill.")
    if plan["copies"]:
        notes.append("The same recording is in the project more than once: " + ", ".join(plan["copies"]) + ". It is only used once.")
    if not any({"kill", "your death"} & set(s["tags"]) for s in plan["shots"]) and any(m.get("detector") in ("crystal", "feed") for m in media):
        notes.append("No kill was confirmed in these clips, so this edit shows the best combos. If there is a kill, open the clip, pause on it and press Kill.")
    if plan.get("missing"):
        names = {**fx.PICKS, "portal": "Out of the player", "rgb": "Colours apart", "flip3d": "Card flip", "ring": "Electric ring", "stack": "Sliding clips", "front": "Player in front at the end"}
        why = " Out of the player needs a moment where an enemy stands upright in clear view before the kill." if "portal" in plan["missing"] else ""
        notes.append(f"Could not be put in: {', '.join(names.get(k, k.capitalize()) for k in plan['missing'])}.{why or ' There are not enough kills or cuts with room for it.'}")
    plan["notes"] = notes
    return plan


def search(media, music, look, length, seed, start, locked, without, ease, avoid=None, order=None, combo=None):
    """Beam search over complete timelines."""
    halt.get()()
    first = dict(templates.at(look, 0.0))
    beat = 60 / max(music["bpm"], 60)
    first["longest"] += ease * beat
    by_id = {m["id"]: m for m in media}
    rng = random.Random(seed)
    copies = link_copies(media)
    pool = plays(media, first, beat, ease, combo)
    if not pool:
        raise PlanError("No complete plays were found. Mark hits by hand in the Clips tab, or add clips with 3 seconds around the action.")
    keep = [s for s in locked or [] if s.get("locked")]
    chosen, best, choices = {s["cluster"] for s in keep}, {}, {}
    for c in pool:                                          # the best moment of every recording, or the one you locked
        c["rank"] = c["score"] * (rng.uniform(0.9, 1.1) if seed != 1 else 1)
        who = by_id[c["media"]]["same_as"]
        if who in without:
            continue
        choices.setdefault(who, []).append(c)
        if who not in best or (c["id"] in chosen, c["rank"]) > (best[who]["id"] in chosen, best[who]["rank"]):
            best[who] = c
    if not best:
        raise PlanError("No clips are left to edit.")
    # Pickiness: how close to the best plays a clip has to come to earn a place
    top = float(np.mean(sorted((c["rank"] for c in best.values()), reverse=True)[:3]))
    bar = first["pickiness"] * top
    kills = [c for c in best.values() if deadly(c)]
    few = len(kills) < 3 and any(not deadly(c) and by_id[w].get("detector") in ("crystal", "feed") for w, c in best.items())          # hardly any kill was confirmed: then the best combos of the other clips get in too
    if len(kills) >= 2 and not few:                                     # next to real kills, a clip without one has to be outstanding
        bar = max(bar, 0.75 * top)
    bar = 0.0 if few else bar
    weak = [w for w, c in best.items() if not few and c["rank"] < bar and c["id"] not in chosen and not deadly(c) and "your pick" not in c["tags"]]
    # Crystal PvP: a recording without a confirmed kill, or a moment marked by hand, is left out. No filler.
    bare = [w for w, c in best.items() if by_id[w].get("detector") in ("crystal", "feed") and w not in weak and c["id"] not in chosen
            and not any(decisive(e) or e["type"] == "marked by hand" for e in c["events"])]
    if few or bare and len(bare) == len(best):
        bare = []                                           # nothing was confirmed anywhere: better an edit of the best combos than none
    weak += bare
    guess = [w for w, c in best.items() if few and kills and w not in weak and not deadly(c) and by_id[w].get("detector") in ("crystal", "feed")]
    for w in weak:
        del best[w]
    # An inventory on top of the kill cannot be cut away. Left out as long as a few good ones remain.
    brief = [w for w, c in best.items() if c.get("covered") and c["id"] not in chosen
             and not any((e["type"] == "marked by hand" or e.get("hand")) and e.get("on", True) and abs(e["t"] - c["events"][-1]["t"]) < 1 for e in by_id[c["media"]]["events"])]
    if len(best) - len(brief) < 3:
        brief = []
    for w in brief:
        del best[w]
    good = []
    for who, c in best.items():                             # the best moment, plus near equals that may suit the music better
        if c["id"] in chosen:
            good.append(c)
        else:
            good += [x for x in sorted(choices[who], key=lambda x: -x["rank"]) if x["rank"] >= (0.4 * c["rank"] if deadly(c) or "your pick" in c["tags"] else max(0.82 * c["rank"], bar))][:4]
    for c in pool:
        c["q"] = c.get("rank", 0) / max(top, 1e-6)
        if few and not deadly(c):                           # worth a place, below every kill
            c["q"] = max(c["q"], 0.75)
    acc = accents(music, first)
    acc_t, acc_s = np.array([a["t"] for a in acc]), np.array([a["s"] for a in acc])
    beats = [a["t"] for a in acc if a["beat"]]
    strong = float(np.percentile(acc_s[[a["beat"] for a in acc]], 72)) if len(beats) else 0
    if len(beats) < 8:
        raise PlanError("Too few beats were found in this song. Try another song.")
    possible = sum(max(min(max(first["longest"], c.get("long", 0)), c["room"][1] - c["room"][0]) for c in good if by_id[c["media"]]["same_as"] == w) for w in best)
    length = min(length, possible + 1.4 * len(kills))       # room for every kill to wait for its beat
    t0 = music_start(music, length, start)
    stop = min(t0 + length, music["duration"] - 0.05)
    finishers = sorted((c for c in good if "kill" in c["tags"]), key=lambda c: -c["rank"]) \
        or sorted((c for c in good if deadly(c)), key=lambda c: -c["rank"]) or sorted(good, key=lambda c: -c["rank"])[:3]
    if first["close"] == "chain" and len(kills) < 2:
        finishers = sorted((c for c in good if max(e.get("chain", 1) for e in c["events"]) > 1), key=lambda c: -c["rank"]) or finishers
    if deadly(finishers[0]):                                # any good kill may end the edit, the best one preferably
        ranked = {}
        for c in finishers:
            ranked.setdefault(by_id[c["media"]]["same_as"], len(ranked))
        rest = lambda c: c.get("last", 9) - c["events"][-1]["t"]
        breath = lambda c: 3.0 * (rest(c) < 0.6) + 5.0 * max(0.0, 1.4 - rest(c))      # the last picture needs a moment
        place_of = lambda c: ranked[by_id[c["media"]]["same_as"]]
        endings = [(c, 0.5 * min(place_of(c), 5) + breath(c)) for c in finishers if place_of(c) < 5 or rest(c) >= 0.6]      # a kill with a calm outcome may always close
    else:
        endings = [(finishers[min(len(finishers) - 1, rng.choice((0, 0, 1)))], 0.0)]
    only = endings[0][0]["id"] if not deadly(endings[0][0]) else None
    best_first = {c["id"]: i for i, c in enumerate(sorted(good, key=lambda c: -c["rank"]))}
    turn = {}
    if order:                                               # your order: every clip has its turn, and the last one ends the edit
        wish = {m: i for i, m in reversed(list(enumerate(order)))}
        spot = {w: min((wish[m["id"]] for m in media if m["same_as"] == w and m["id"] in wish), default=len(order)) for w in best}
        turn = {w: i for i, w in enumerate(sorted(best, key=lambda w: spot[w]))}
        endings = [(c, 0.0) for c in good if turn[by_id[c["media"]]["same_as"]] >= len(turn) - 3]
        only = None

    def skipped(c, st, last=False):
        """How many clips would lose their turn, or None if c is too late."""
        if not turn:
            return 0
        k = turn[by_id[c["media"]]["same_as"]]
        return None if k <= st["at"] else k - st["at"] - 1 + (len(turn) - 1 - k if last else 0)

    def taken(shot, used):
        m = by_id[shot["media"]]
        return any(k == m["same_as"] for k, p, q in used)

    def book(shot):
        m = by_id[shot["media"]]
        return m["same_as"], shot["src"] + m["same_shift"], src_end(shot) + m["same_shift"]

    grid, drops = np.array(beats), [x["t"] for x in music["drops"]]
    marks = {k: np.array(sorted(h["t"] for h in acc if test(h)) or [-99.0]) for k, test in (("felt", lambda h: h["beat"] and h["felt"]), ("loud", lambda h: h["felt"] >= 0.8), ("grid", lambda h: h["beat"]))}

    @functools.cache
    def off_beat(x):
        """0 on a beat with a drum, a little on a loud drum beside the grid, half on a beat nobody hears, 1 beside the music."""
        far = lambda k: min(1.0, float(np.abs(marks[k] - x).min()) / 0.05)
        return min(far("felt"), 0.2 + 0.8 * far("loud"), 0.5 + 0.5 * far("grid"))

    def value(s, state):
        c, shots = s["play"], state["shots"]
        style = templates.at(look, (s["start"] - t0) / max(stop - t0, 1), len(shots))
        n = len(s["hits"])
        v = 3.0 * (c["q"] - 0.6 * style["pickiness"]) + 5.0 * (few and not deadly(c)) + 0.5 * c["q"] * min(s["accent"], 2.2)
        v += (6.0 if style["approach"] == "raw" else 1.8) * min(s["sync"] / n, 1.0) + 0.12 * min(s["sync"], 5)      # without effects the smaller hits have to carry the rhythm too
        if deadly(c):                                       # every kill gets in, and lands on a beat you can feel
            v += 6 + 1.8 * min(s["accent"], 1.6) - 5 * max(0, strong - s["accent"]) / max(strong, 0.1)
        if deadly(c):                                       # just before a drop is the worst place for a kill, on it the best
            for x in drops:
                v -= 7 * (0.06 < x - s["main"] < 1.1) + 2 * (0.06 < s["main"] - x < 0.8)
        v -= 9 * off_beat(s["main"]) + 5 * off_beat(s["start"])      # what you hear and what you see happen together
        if c.get("long"):                                   # a whole fight takes its time: that must not count against it
            v += 4.0 * max(0.0, s["end"] - s["start"] - 2.4)
        idle = (s["end"] - s["start"]) - (c["need"][1] - c["need"][0])
        if c.get("stretch"):                                # a long look at the outcome is not waiting, if not every shot does it
            slow = min(c["stretch"], max(0.0, s["end"] - s["hits"][-1][0] - AFTER[0]))
            idle -= slow
            v += slow * (0.9 if len(shots) % 2 else 0.6)
        v -= style["w_idle"] * max(0, idle - 0.35)          # waiting around
        if not shots:                                       # open on something worth watching, quickly
            v += (0.9 if style["open"] == "strong" else 0.4) * c["q"] - 0.7 * max(0, s["hits"][0][0] - s["start"] - 1.0)
        if shots:
            p = shots[-1]
            v -= 0.25 * (p["media"] == s["media"]) + 0.12 * (p["play"]["tags"] == c["tags"])
            for back, w in ((1, 2.2), (2, 0.9)):            # clips of the same length one after the other feel like a machine
                if len(shots) >= back:
                    r = math.log((s["end"] - s["start"]) / (shots[-back]["end"] - shots[-back]["start"]))
                    v -= w * math.exp(-(r / 0.2) ** 2)
            ax, ay = motion(by_id[p["media"]], src_end(p) - 0.2)
            bx, by = motion(by_id[s["media"]], s["src"])
            fast = min(math.hypot(ax, ay), math.hypot(bx, by))
            if fast > 0.35:                                 # a turn that carries on, or one that fights the cut
                v += style["flow"] * (ax * bx + ay * by) / (math.hypot(ax, ay) * math.hypot(bx, by)) * min(fast, 1.5)
        if style["arc"] > 0:                                # save the best for later
            v += style["arc"] * c["q"] * ((s["start"] - t0) / max(stop - t0, 1) - 0.5)
        return v

    heard, tried = audible(acc, beats), {}

    def tries(c, t, last=False):
        """All ways to show play c from song time t on. Many timelines pass the same moment, so they share the answer."""
        key = c["id"], t, last
        if key not in tried:
            tried[key] = []
            for h, b in options(c, t, first, acc, acc_t, beats, heard, last, None if last else stop - 1.2):
                if last and deadly(c):                      # a shorter outcome is better than no ending
                    b = min(b, max(stop + 1.2, h["t"] + 0.8))
                if not last or b <= stop + 1.2:
                    tried[key].append((b, place(c, t, h, b, first, acc_t, acc_s, by_id)))
        return tried[key]

    done = []
    beam = [{"shots": [], "t": t0, "v": 0.0, "used": [], "ids": frozenset(), "at": -1}]
    fixed = [(k["cluster"], k) for k in keep]
    for _ in range(80):
        nxt, dullest = [], []
        for st in beam:
            left = stop - st["t"]
            for finisher, cost, b, s in ((c, k, b, s) for c, k in endings if c["id"] not in st["ids"] for b, s in tries(c, st["t"], True)):
                gone = skipped(finisher, st, True)
                if gone is None or taken(s, st["used"]):
                    continue
                total = st["v"] + value(s, st) + 0.8 - cost - SKIPPED * gone
                if deadly(finisher):                        # longer combos must not eat the time of the last picture
                    kill = finisher["events"][-1]["t"]
                    total -= 9 * max(0.0, min(1.65, finisher.get("last", kill) - kill) - (s["end"] - s["hits"][-1][0])) + 10 * max(0.0, 1.0 - (finisher.get("last", kill) - kill))      # and a recording that stops at once is no ending
                missing = len(fixed) - sum(c in st["ids"] or c == finisher["id"] for c, _ in fixed)
                done.append((total - 0.15 * max(0, b - stop) - 9 * missing, st["shots"] + [s]))
            if left < 2.0:
                continue
            for c in good:
                if c["id"] == only or c["id"] in st["ids"]:
                    continue
                if len(good) > 40 and best_first[c["id"]] > 40 and not turn:
                    continue
                gone = skipped(c, st)
                if gone is None:
                    continue
                for b, s in tries(c, st["t"]):
                    if taken(s, st["used"]):
                        continue
                    # the first shot has to deliver: a chain or kill within a second, and no menu
                    dull = not turn and not st["shots"] and (s["hits"][0][0] - s["start"] > 1.0 or c["tags"] == ["single hit"] or c["q"] < 0.6
                                                or any(p < c["events"][0]["t"] and q > s["src"] for p, q in by_id[c["media"]].get("inventory", [])))
                    (dullest if dull else nxt).append({"shots": st["shots"] + [s], "t": b, "v": st["v"] + value(s, st) - SKIPPED * gone + 3 * any(c["id"] == f for f, _ in fixed),
                                "used": st["used"] + [book(s)], "ids": st["ids"] | {c["id"]}, "at": turn.get(by_id[c["media"]]["same_as"], -1)})
        nxt = nxt or dullest
        if not nxt:
            break
        pace = max(x["v"] / (x["t"] - t0 + 2) for x in nxt)
        nxt.sort(key=lambda x: -(x["v"] - pace * (x["t"] - t0)))
        beam, seen = [], set()
        for x in nxt:                                       # keep the beam varied
            key = (round(x["t"], 1), x["shots"][-1]["cluster"])
            if key not in seen:
                seen.add(key)
                beam.append(x)
            if len(beam) >= 28:
                break
    if not done:
        raise PlanError("The plays do not fit this part of the song at normal speed. Try another song position or more clips.")
    done.sort(key=lambda x: -x[0])
    for score, shots in done[:60]:                          # the picture check has the last word
        if not repeats(shots, by_id):
            break
    else:
        raise PlanError("Only repeated footage was left. Add clips with different gameplay.")
    plan = {"v": 4, "music_start": round(t0, 5), "length": round(shots[-1]["end"] - t0, 5), "seed": seed, "combo": combo,
            "quality": round(score, 3), "avoid": avoid or {}, "shots": [freeze(s, by_id) for s in shots], "copies": copies, "reach": sorted({*best, *weak, *brief}), "weak": weak, "brief": brief, "guess": guess}
    old = {k["cluster"]: k for k in keep}
    for s in plan["shots"]:
        if s["cluster"] in old:
            s["locked"], s["ov"] = True, old[s["cluster"]]["ov"]
    used = {s["cluster"] for s in shots}
    plan["unused"] = [c["id"] for c in sorted(pool, key=lambda c: -c["score"]) if c["id"] not in used]
    return director.direct(plan, media, music, look)        # the ending comes when the search is over, see build


def freeze(s, by_id):
    grid = by_id[s["media"]]["grid_fps"]
    return {"cluster": s["cluster"], "media": s["media"], "start": round(s["start"], 5), "end": round(s["end"], 5),
            "src": round(s["src"], 5), "main": round(s["main"], 5), "accent": round(float(s["accent"]), 3), "drop": bool(s["drop"]),
            "score": round(s["play"]["score"], 3), "tags": s["play"]["tags"], "ov": {}, "locked": False, "grid": grid, "limit": round(s["play"]["limit"], 4),
            "impacts": [{"t": round(t, 5), "src": round(e["t"], 5), "type": e["type"], "chain": e.get("chain", 1),
                         "off_ms": round(float(off) * 1000, 1), "x": e.get("x", 0.5), "y": e.get("y", 0.42)} for t, e, off, _ in s["hits"]]}


def repeats(shots, by_id):
    """Pairs of shots that come from one recording or show the same moment."""
    out = []
    cut = []
    for s in shots:
        m = by_id[s["media"]]
        g = signature(m)
        a, b = int(max(0, src_start(s)) / m.get("sig_dt", 0.1)), int(src_end(s) / m.get("sig_dt", 0.1)) + 1
        cut.append((m["same_as"] if "same_as" in m else m["id"], src_start(s) + m.get("same_shift", 0),
                    src_end(s) + m.get("same_shift", 0), None if g is None else g[a:b]))
    for i in range(len(cut)):
        for j in range(i):
            x, y = cut[j], cut[i]
            if x[0] == y[0]:                                # one recording, one shot
                out.append((j, i))
            elif same_moment(x[3], y[3], 7) is not None:
                out.append((j, i))
    return out


# ---------- finishing touches ----------

def finish(plan, media, music, look):
    """Transitions, slow motion, effects and the ending for the whole timeline, see director.py. Safe to call again after any change."""
    return director.closing(director.direct(plan, media, music, look), media, music, look)


def refit(plan, media, music, look, replacements=None):
    """Rebuild single shots after a manual change, under the same rules."""
    first = templates.at(look, 0.0)
    link_copies(media)
    by_id, pool, acc = {m["id"]: m for m in media}, {c["id"]: c for c in plays(media, first, 60 / max(music["bpm"], 60), combo=plan.get("combo"))}, accents(music, first)
    acc_t, acc_s = np.array([a["t"] for a in acc]), np.array([a["s"] for a in acc])
    out = []
    for i, s in enumerate(plan["shots"]):
        cid = (replacements or {}).get(i, s["cluster"])
        if cid == s["cluster"] and not s.get("moved"):
            out.append(s)
            continue
        if cid not in pool:
            raise PlanError("That play no longer exists. Generate the edit again.")
        c, a, b = pool[cid], s["start"], s["end"]
        best = None
        for h in acc:
            if a + 0.2 <= h["t"] <= b - 0.3:
                n = place(c, a, h, b, first, acc_t, acc_s, by_id)
                short = max(0, n["src"] - c["need"][0]) + max(0, c["need"][1] - src_end(n))
                reach = src_end(n) - c.get("stretch", 0)
                if n["src"] < c["room"][0] - 0.3 or reach > by_id[c["media"]]["duration"] - 0.03 \
                        or any(p < reach and q > n["src"] for p, q in by_id[c["media"]].get("blocked", [])):
                    continue
                v = h["s"] + 0.4 * n["sync"] - 3 * short
                if best is None or v > best[0]:
                    best = (v, n, short)
        if best is None or best[2] > 0.25:
            raise PlanError(f"That play does not fit into shot {i + 1} at normal speed. The shot is {b - a:.1f} s long, "
                            f"the play needs {c['need'][1] - c['need'][0]:.1f} s.")
        n = freeze(best[1], by_id)
        n["locked"], n["ov"] = s["locked"], {k: v for k, v in s["ov"].items() if k != "nudge"}
        out.append(n)
    twice = repeats(out, by_id)
    if twice:
        raise PlanError(f"Shots {twice[0][0] + 1} and {twice[0][1] + 1} would come from the same clip. Every clip is shown once.")
    used = {s["cluster"] for s in out}
    return finish({**plan, "shots": out, "unused": [c for c in pool if c not in used]}, media, music, look)


def inspect(plan, media, music, look):
    """Check a plan before a single frame is rendered."""
    by_id, items = {m["id"]: m for m in media}, []
    add = lambda name, ok, note, hard=False: items.append({"name": name, "ok": bool(ok), "note": note, "hard": hard})
    shots = plan["shots"]
    fast, touched, slowed = 0.0, False, 0
    for s in shots:                                         # measured on the time map itself, not on what the planner meant to do
        t = np.linspace(s["start"], s["end"], 400)
        v = np.diff(source_time(s, t)) / np.diff(t)
        mid = (t[1:] + t[:-1]) / 2
        fight = (mid > s["impacts"][0]["t"] - 0.15) & (mid < s["impacts"][-1]["t"] + 0.03)
        fast, touched = max(fast, float(v.max())), touched or bool(np.abs(v[fight] - 1).max(initial=0) > 1e-6)
        slowed += bool(s.get("rate"))
    alien = any({"keys", "speed", "slow", "fast"} & set(s) for s in shots)      # speed curves of old or foreign timelines
    add("Gameplay speed", fast < 1 + 1e-6 and not touched and not alien, "every fight at exactly 1.0x, nothing faster" + (f"; {slowed} shots slow down outside of it" if slowed else ""), True)
    twice = repeats(shots, by_id)
    add("Every clip once", not twice, f"{len(shots)} shots from {len(shots)} different clips" if not twice else f"shots {twice[0][0] + 1} and {twice[0][1] + 1} are the same clip", True)
    gap = any(abs(a["end"] - b["start"]) > 1e-3 for a, b in zip(shots, shots[1:]))
    add("No gaps", not gap, "shots join exactly", True)
    out = any(src_start(s) < -0.001 or src_end(s) > by_id[s["media"]]["duration"] + 0.02 or any(
        p < src_end(s) - 0.01 and q > src_start(s) + 0.01 for p, q in by_id[s["media"]].get("blocked", [])) for s in shots)
    out = out or any(source_time(p, p["end"] + min(s["trans"].get("span", 0), s["trans"].get("hold", 9))) > by_id[p["media"]]["duration"] + 0.02 for p, s in zip(shots, shots[1:]) if s.get("trans") and s["trans"]["kind"].split()[0] in OVERLAP)
    out = out or any(x["src"] < 0 or x["src"] + x["len"] > by_id[x["media"]]["duration"] or any(p < x["src"] + x["len"] and q > x["src"] for p, q in by_id[x["media"]].get("blocked", []))
                     for s in shots for x in (s.get("trans") or {}).get("slides") or [])
    x = shots[-1].get("front")
    out = out or bool(x) and any(p <= x["at"] and q > x["src"] for p, q in by_id[x["media"]].get("blocked", []) + by_id[x["media"]].get("inventory", []))
    add("Only gameplay", not out, "no desktop, menu or missing footage", True)
    cut = [i + 1 for i, s in enumerate(shots) if max([i for i in s["impacts"] if decisive(i)] or s["impacts"][:1], key=lambda i: i["t"])["src"] - s["src"] < 0.19 or src_end(s) - ([i for i in s["impacts"] if decisive(i)] or s["impacts"])[-1]["src"] < 0.19]      # a pop after the kill may be cut
    add("Plays are complete", not cut, "setup and outcome are shown" if not cut else f"shot {cut[0]} is tight")
    final = shots[-1]["impacts"]                            # shots fired after the last kill do not make the ending abrupt
    tail = shots[-1]["end"] - max([i["t"] for i in final if decisive(i)] or [final[-1]["t"]])
    add("Ending", tail >= 0.5, f"{tail:.1f} s after the last hit ({', '.join(shots[-1]['tags'])})")
    mains = [min(abs(i["off_ms"]) for i in s["impacts"]) for s in shots]
    every = [abs(i["off_ms"]) for s in shots for i in s["impacts"]]
    lost = [m["name"] for m in media if any(decisive(e) and e.get("on", True) for e in m.get("events") or [])
            and any(s["media"] == m["id"] for s in shots) and not any(s["media"] == m["id"] and any(
                decisive(e) and s["src"] + 0.2 < e["t"] < src_end(s) - 0.18 for e in m["events"]) for s in shots)]
    blink = lambda s, p, q: q - p < 0.3 and any(i["src"] < p for i in s["impacts"]) and any(i["src"] > q for i in s["impacts"])      # a quick retotem in the middle of the fight
    seen = [k + 1 for k, s in enumerate(shots) if any(p < src_end(s) - 0.01 and q > s["src"] + 0.01 and not blink(s, p, q) for p, q in by_id[s["media"]].get("inventory", []))]
    add("No inventory", not seen, "no inventory screen in the edit" if not seen else
        f"visible for a moment in shot {', '.join(map(str, seen))}: it opens in the same instant as the kill or in the middle of the combo")
    n, own = sum("kill" in i["type"] for s in shots for i in s["impacts"]), sum(i["type"] == DEATH for s in shots for i in s["impacts"])
    false = [k + 1 for k, s in enumerate(shots) if by_id[s["media"]].get("detector") in ("crystal", "feed")
             and not any(decisive(i) or i["type"] == "marked by hand" for i in s["impacts"])]
    add("Every shot is a confirmed kill", not false, "each shot ends in a kill, proven by chat, loot, body or kill feed" + (", or in your own death" if own else "") if not false else f"shot {false[0]} has none")
    add("Kills are shown", not lost, f"{n} kills, each with its outcome" + (f"; your own death in {own} more" if own else "") if not lost else f"the kill is missing in {', '.join(lost)}", True)
    add("Main hits on the music", max(mains) <= 20, f"all {len(shots)} main hits within {max(max(mains), 1):.0f} ms; "
        f"{sum(e <= 40 for e in every)} of all {len(every)} hits within 40 ms of an accent")
    calm = templates.at(look, 0)                            # a cinematic template is allowed longer build-ups
    before, after = max(1.3, calm["setup"]), max(1.2, calm["tail"] + 0.4)
    idle = sum(max(0, (s["impacts"][0]["t"] - s["start"]) - before) + max(0, (s["end"] - s["impacts"][-1]["t"]) - after - 0.9 * bool(s.get("rate"))) for s in shots[:-1])
    add("Little waiting", idle < 0.12 * plan["length"], f"{idle:.1f} s of {plan['length']:.0f} s without action nearby")
    for i in (plan.get("review") or {}).get("items", []):   # the edit as a whole, see review.py
        add(i["name"], i["ok"], i["note"])
    return items


def require(plan, media, music, look):
    """The gate in front of the renderer."""
    items = inspect(plan, media, music, look)
    bad = [i for i in items if i["hard"] and not i["ok"]]
    if bad:
        raise PlanError(f"This edit was stopped before rendering: {bad[0]['name'].lower()} ({bad[0]['note']}). Generate it again.")
    return items
