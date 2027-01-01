"""Measures the real pipeline on recordings with known answers. Takes a few minutes.

run_tests.py            everything, independent parts side by side
run_tests.py NAME ...   only these tests, e.g. beats kill_feed"""
import math
import copy
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
D = Path(TMP.name)
from montage import media                                   # noqa: E402  (finds ffmpeg before HOME moves)
media.tool("ffmpeg"), media.tool("ffprobe")
os.environ["MONTAGE_HOME"] = str(D / "home")

import cv2                                                  # noqa: E402
import numpy as np                                          # noqa: E402

import make_footage as mf                                   # noqa: E402
from montage import approach, crystal, deaths, effects, fatal, feed, fx, gameplay, gpu, music, planner, reference, render, review, song, sound, templates   # noqa: E402
from montage.project import Project                         # noqa: E402

EXPORT = {"height": 360, "fps": 60, "aspect": "16:9", "preset": "veryfast", "quality": "balanced"}
S = {}
CUT = {"kind": "cut", "power": 0}
PART = (0, 1)                                               # which share of the templates this process exports


def staged(idea, p=1.0, **at):
    """One kill at 0 with one idea from the effect library, long before and after it."""
    cues = [{"fx": f, "t": 0.0, "p": q * p, "len": o.get("len", fx.LENGTH[f]), "v": o.get("v", 0), "idea": idea, "x": .5, "y": .42, "dir": .6, "sign": 1, "gaps": [], **at}
            for f, q, o in fx.IDEAS[idea][1]]
    return {"impacts": [{"t": 0, "tier": 3, "type": "kill", "act": "big"}], "ov": {}, "start": -2, "end": 2, "main": 0, "trans": CUT, "cues": cues, "grade": [1, 1]}


def test_import():
    S["paths"] = {n: mf.clip(D, n, h) for n, h in mf.HITS.items()}
    m = media.probe(S["paths"]["clip_a"])
    assert (m["width"], m["height"], m["fps"], m["audio_tracks"]) == (640, 360, 60, 1), m
    assert abs(m["duration"] - 10) < .1


def test_decoding_is_frame_exact():
    m = media.probe(S["paths"]["clip_a"])
    f = [x[180, 320 - 60].mean() for x in media.frames(m, 119 / 60, 4 / 60)]
    assert f[0] < 200 < f[1], f


def test_variable_frame_rate():
    src, out = S["paths"]["clip_a"], D / "vfr.mp4"
    media.run([media.tool("ffmpeg"), "-y", "-v", "error", "-i", str(src), "-vf", "select='not(eq(mod(n,7),3))'",
               "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "copy", str(out)])
    m = media.probe(out)
    assert m["vfr"] and m["grid_fps"] == 60, (m["vfr"], m["grid_fps"], m["fps"])
    ev = gameplay.analyse(m)["events"]
    assert all(min(abs(e["t"] - h) for e in ev) < .034 for h in mf.HITS["clip_a"]), ev


def test_events():
    ms = []
    with ThreadPoolExecutor(4) as ex:                       # each clip on its own
        found = list(ex.map(lambda n: gameplay.analyse(media.probe(S["paths"][n])), mf.HITS))
    for i, (n, hits) in enumerate(mf.HITS.items()):
        m = media.probe(S["paths"][n])
        m.update(found[i], id=f"m{i}")
        got = [e["t"] for e in m["events"]]
        assert len(got) == len(hits), (n, got, hits)
        assert max(abs(a - b) for a, b in zip(got, hits)) < .009, (n, got, hits)
        ms.append(m)
    S["media"] = ms


def test_crystal_detector():
    """Drawn crystals, a chat line and a desktop at the end, all at known times."""
    out, hits, kill, desk = D / "crystal.mp4", [1.0, 1.2, 3.0, 3.2], 3.3, 4.5
    w, h = 1280, 720
    p = subprocess.Popen([media.tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                          f"{w}x{h}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
                          "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    line = "lil hen was blown up by it was us"
    text = cv2.resize((deaths.ink(line)[:8, :-1] * 0 + (deaths.ink(line) > .5)[:8, :-1]).astype(np.float32), None, fx=2.55 * h / 1080, fy=2.55 * h / 1080, interpolation=cv2.INTER_NEAREST) > .5
    slots = np.random.default_rng(3).integers(30, 230, (4, 40, 3), np.uint8)
    for n in range(360):
        t, f = n / 60, np.full((h, w, 3), 45, np.uint8)
        f[:300] = 5
        if t < desk:
            f[672:714, 430:850] = cv2.resize(slots, (420, 42), interpolation=cv2.INTER_NEAREST)
            for k in hits:
                if k - .12 <= t < k - .001:
                    cv2.rectangle(f, (560, 150), (720, 310), (245, 225, 190), 14)
                    cv2.rectangle(f, (572, 162), (708, 298), (225, 95, 220), -1)
            if t >= kill:
                y, x = 610, 6
                f[y:y + text.shape[0], x:x + text.shape[1]][text] = 252
        else:
            f[:] = (90, 40, 20)
            f[200:500, 300:900] = 60
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    m = media.probe(out)
    r = gameplay.analyse(m)
    assert r["detector"] == "crystal"
    ev = [e for e in r["events"] if e["on"]]
    assert [round(e["t"], 2) for e in ev] == hits, [(e["t"], e["type"]) for e in ev]
    assert [e["type"] for e in ev] == ["crystal", "double tap", "crystal", "double tap kill"], [e["type"] for e in ev]
    assert r["blocked"] and abs(r["blocked"][0][0] - desk) < .3 and r["blocked"][0][1] >= 5.9, r["blocked"]
    m.update(r, id="c")
    assert all(c["room"][1] <= r["blocked"][0][0] for c in planner.plays([m], templates.at(templates.resolve("impact"), 0)))


def test_a_decoder_that_gives_up():
    """The graphics card stops in the middle: the rest is read without it, frame by frame the same. A file that ends early is reported."""
    m = media.probe(S["paths"]["clip_a"]); real, calls = media.frames, []
    want = [f.copy() for f in real(m, 0, m["duration"], 60, (160, 90))]

    def dying(info, start, dur, fps, size, hw, *a, **k):
        calls.append(hw)
        for i, f in enumerate(real(info, start, dur, fps, size, False, *a, **k)):
            if hw and i == 200:
                return
            yield f
    media.frames = dying
    try:
        note = {}
        got = [f.copy() for f in media.whole(m, 60, (160, 90), True, note=note)]
        assert calls == [True, False] and not note, (calls, note)
        assert len(got) == len(want) and all((a == b).all() for a, b in zip(got, want)), (len(got), len(want))
    finally:
        media.frames = real
    longer = {**m, "duration": m["duration"] + 5}           # says it is longer than what is inside
    assert len(list(media.whole(longer, 60, (160, 90), note=note))) == len(want)
    assert abs(note["missing"][0] - m["duration"]) < .1 and note["why"], note
    r = gameplay.generic(longer, "minecraft")
    assert r["unread"] and any(b[1] > m["duration"] + 4 for b in r["blocked"]), "missing footage could be used in an edit"


def test_who_died():
    """Every sign alone is not a kill. Together they are, at the explosion, whatever the message does."""
    rng = np.random.default_rng(4)
    names = {n: np.kron((rng.random((9, 30)) > .5) * 60.0, np.ones((3, 3))).astype(np.float32) for n in "abcm"}

    def line(at, victim="a", killer="m"):
        l = deaths.Line(round(at, 1), 200, names[victim], names[killer], .8, False); l.at = at; return l

    def world(n=900, loot=(), gone=(), dead=None):          # loot, red body, red cast, brightness, same view as before
        m = np.tile(np.array([0.0, 0.0, 2.0, 90.0, 1.0]), (n, 1))
        for a, b in loot: m[int(a * 60) + 1:int(b * 60), 0] = .6
        m[:, 1] = 6.0
        for a in gone: m[int(a * 60) + 5:, 1] = 0
        if dead: m[int(dead * 60):, 2:4] = (60, 50)
        return m
    ev = lambda *ts: [{"t": t, "type": "crystal"} for t in ts]
    none = np.zeros(900, bool)

    def who(m, hits, lines=(), menu=none, away=none, filled=None, pops=()):
        filled = np.full(900, 9) if filled is None else filled
        hits = ev(*hits); own, maybe = fatal.own_deaths(m, menu, away, filled, list(lines), hits)
        kills, check = fatal.judge(m, menu, hits, list(lines), own, pops, lambda t: True, [t for t, _ in maybe])
        return [round(k[1], 2) for k in kills], [round(d["t"], 2) for d in own], [round(t, 1) for t, _ in check + maybe]
    fight = (2, 2.2, 3.4, 5.0, 5.2, 6.4)
    assert who(world(), fight) == ([], [], []), "explosions and hits alone"
    for late in (0.0, .02, .25, .5, .7):                    # the message may take its time, another crystal may follow
        assert who(world(loot=[(6.4, 12)], gone=[6.4]), fight + (6.7,), [line(6.4 + late)])[0] == [6.4], late
    assert who(world(loot=[(6.4, 12)], gone=[6.4]), fight)[0] == [6.4], "loot and a vanished opponent, chat hidden"
    kills, own, check = who(world(loot=[(6.4, 12)]), fight)
    assert not kills and check == [6.4], "loot alone is offered for checking, not believed"
    assert who(world(), fight, [line(3.45)])[0] == [], "a stranger's message in the middle of a fight that goes on"
    assert who(world(loot=[(6.4, 12)], gone=[6.4]), fight, [line(6.42), line(6.9, "b", "c")])[0] == [6.4], "a stranger's message right after your kill"
    menu = none.copy(); menu[int(3.42 * 60):int(3.9 * 60)] = True
    m = world(); m[menu, 0] = 2.0                           # totems, pearls and crystals in the slots look like loot
    assert who(m, fight, menu=menu) == ([], [], []), "an open inventory became a kill"
    menu = none.copy(); menu[int(6.7 * 60):int(8 * 60)] = True
    assert who(world(loot=[(6.4, 12)], gone=[6.4]), fight, [line(6.9)], menu=menu)[0] == [6.4], "a kill was lost because the inventory opened after it"
    away = none.copy(); away[int(6.42 * 60):] = True
    assert who(world(dead=6.42), fight, [line(6.45, "m", "m")], away=away)[:2] == ([], [6.4]), "your own death"
    red = world(dead=6.42); red[int(6.42 * 60), 4] = .1     # an opponent in your face is red too, but hides the view
    assert who(red, fight, away=away)[1] == []
    assert who(world(dead=6.42), fight)[1] == [], "a red picture with the hotbar still there"
    gone = none.copy(); gone[int(5.4 * 60):int(7.4 * 60)] = True
    assert who(world(dead=6.42), fight, away=gone)[1] == [], "the hotbar could not be read before either"
    gone = none.copy(); gone[int(7.0 * 60):int(7.6 * 60)] = True
    assert who(world(dead=6.42), fight, away=gone)[1] == [], "a red world border, and the hotbar flickers later"
    assert who(world(dead=6.42), fight + (7.2, 7.9), away=away)[1] == [], "every slot is full and the fight goes on"
    clear = np.full(900, 9); clear[int(6.42 * 60):] = 0
    assert who(world(dead=6.42), fight, filled=clear)[1] == [6.4], "the death screen over an emptied hotbar"
    kills, own, check = who(world(), fight, [line(6.5, "m", "c")], filled=clear)
    assert not kills and not own and check, "put straight back by the server: offered for checking"


def test_your_own_death():
    """It ends a shot on the beat, at real speed and without any effect, in every style. You can also mark it yourself."""
    def ev(t, k, kind="crystal", **x):
        return {"t": t, "type": kind, "strength": 1.2 if kind != "crystal" else .7, "conf": 1, "on": True, "id": k, "chain": 1, "x": .5, "y": .4, **x}
    base = {"fps": 60, "grid_fps": 60, "blocked": [], "hidden": [], "inventory": [], "uses": [], "sig": None, "dx": [0] * 400, "dy": [0] * 400, "motion_dt": .05, "detector": "crystal", "duration": 20.0}
    ms = [{**base, "id": f"c{n}", "name": f"c{n}", "path": f"c{n}", "deaths": [14.0] if n == 1 else [], "events": [ev(12.2, 2), ev(13.4, 3), ev(14.0, 4, "player death" if n == 1 else "kill")]} for n in range(5)]
    for name in templates.load()[0]:
        if name == "auto":
            continue
        look = templates.resolve(name)
        p = planner.build(copy.deepcopy(ms), S["music"], look, 30)
        s = next((s for s in p["shots"] if s["media"] == "c1"), None)
        assert s and s["impacts"][-1]["type"] == "player death", (name, "the clip was left out", p["notes"])
        end = s["impacts"][-1]["t"]
        assert not s.get("rate") and all(c["t"] + min(fx.reach(c)[1], c["len"]) < end - .2 for c in s["cues"]), (name, "something was added to your death", s["cues"], s.get("rate"))
        assert abs(s["impacts"][-1]["off_ms"]) <= 20 and s["impacts"][-1]["t"] - s["start"] > .9, (name, s["impacts"][-1])
        assert planner.src_end(s) <= 14.0 + fatal.SHOWN + .01, (name, "the respawn screen is in the edit")
        i = p["shots"].index(s)
        assert i + 1 == len(p["shots"]) or p["shots"][i + 1]["trans"]["kind"] in ("cut", "dissolve", "dip"), name
        note = next(c for c in planner.inspect(p, ms, S["music"], look) if c["name"] == "Kills are shown")
        assert note["ok"] and note["note"].startswith("4 kills") and "your own death in 1" in note["note"], note
    # The combo before your death belongs to the story, even if you refilled a totem for a blink in between
    pops = [5.0, 7.2, 8.0, 8.8, 9.5, 10.4, 13.6]
    tale = {**copy.deepcopy(ms[1]), "id": "t", "name": "t", "path": "t", "inventory": [[10.6, 10.72]], "events": [{**ev(t, i), "pop": True} for i, t in enumerate(pops)] + [ev(14.0, 9, "player death")]}
    for name in ("kill_impact", "cinematic", "ref_quick_cuts", "valorant_flick"):
        look = templates.resolve(name); p = planner.build([copy.deepcopy(tale), *copy.deepcopy(ms[2:])], S["music"], look, 40)
        s = next(s for s in p["shots"] if s["media"] == "t")
        assert s["src"] < 7.2 and s["impacts"][-1]["type"] == "player death" and not s.get("rate"), (name, s["src"])
        planner.require(p, [tale, *ms[2:]], S["music"], look)
    q = Project(); q.open()
    q.data["media"] = [{**copy.deepcopy(ms[0]), "checks": [{"t": 13.4, "why": "test"}, {"t": 5.0, "why": "test"}]}]
    q.event("c0", "dismiss", t=5.0); q.event("c0", "add", t=13.4, type="player death")
    m = q.data["media"][0]
    assert not m["checks"] and [e["type"] for e in m["events"]] == ["crystal", "player death", "kill"] and m["events"][1]["hand"], m["events"]
    from montage.project import upgrade
    kept = upgrade({**copy.deepcopy(q.data), "game": "minecraft"})["media"][0]
    assert [e["type"] for e in kept["events"]] == ["player death"] and kept["old"], "what you marked was lost with a new version"
    q.open()


def test_the_combo_leads_to_the_kill():
    """Anchors, a quick retotem, a pearl and the kill are one fight. With too little time for all clips the combos get shorter, no clip is lost."""
    def ev(t, k, kind="crystal", **x):
        return {"t": t, "type": kind, "strength": 1.2 if kind == "kill" else .7, "conf": 1, "on": True, "id": k, "chain": 1, "x": .5, "y": .4, **x}
    base = {"fps": 60, "grid_fps": 60, "blocked": [], "hidden": [], "sig": None, "dx": [0] * 400, "dy": [0] * 400, "motion_dt": .05, "detector": "crystal", "duration": 20.0, "deaths": []}
    ms = [{**base, "id": f"c{n}", "name": f"c{n}", "path": f"c{n}", "inventory": [[8.0, 9.2], [12.88, 13.0]], "uses": [{"type": "pearl", "t": 13.1}],
           "events": [ev(7.0, 0), ev(11.5, 1, anchor=True, pop=True), ev(11.9, 2, anchor=True, pop=True, chain=2), ev(12.5, 3, anchor=True, pop=True, chain=3), ev(13.8, 4), ev(14.0, 5, "kill", chain=2)]} for n in range(6)]
    for name in templates.load()[0]:
        if name in ("auto", "kill_reel"):                   # Kill Reel is made for the finishing blows only
            continue
        look = templates.resolve(name); p = planner.build(copy.deepcopy(ms), S["music"], look, 60)
        planner.require(p, ms, S["music"], look)
        assert len(p["shots"]) == 6 and all(9.2 <= s["src"] < 11.4 for s in p["shots"]), (name, [s["src"] for s in p["shots"]], p["notes"])
        assert all(s["impacts"][-1]["type"] == "kill" and abs(s["impacts"][-1]["off_ms"]) < 60 for s in p["shots"]), name
    for m in ms:                                            # nothing in the way: the start is free
        m["inventory"] = [[8.0, 9.2]]
    look = templates.resolve("kill_impact"); long, short = planner.build(copy.deepcopy(ms), S["music"], look, 60), planner.build(copy.deepcopy(ms), S["music"], look, 16)
    assert len(short["shots"]) == 6 and short["length"] < 19 and short["combo"] < long["combo"], (len(short["shots"]), short["length"], short["combo"])
    off = planner.build(copy.deepcopy(ms), S["music"], templates.resolve("ref_quick_cuts", {"combo": 0}), 60)
    assert all(s["src"] > 12.0 for s in off["shots"]), "the switch does nothing"


def test_your_own_order():
    """The clips come in the order you chose, all of them, still on the beat. Moving a shot does the same for one."""
    def ev(t, k, kind="crystal"):
        return {"t": t, "type": kind, "strength": 1.2 if kind != "crystal" else .7, "conf": 1, "on": True, "id": k, "chain": 1, "x": .5, "y": .4}
    base = {"fps": 60, "grid_fps": 60, "blocked": [], "hidden": [], "inventory": [], "uses": [], "sig": None, "dx": [0] * 400, "dy": [0] * 400, "motion_dt": .05, "detector": "crystal", "duration": 20.0}
    ms = [{**base, "id": f"c{n}", "name": f"c{n}", "path": f"c{n}", "deaths": [], "events": [ev(12.2 - .3 * n, 2), ev(13.4, 3), ev(14.0, 4, "player death" if n == 4 else "kill")]} for n in range(6)]
    show = lambda p: [s["media"] for s in p["shots"]]
    orders = [["c5", "c4", "c3", "c2", "c1", "c0"], ["c2", "c0", "c5", "c1", "c3", "c4"], ["c4", "c1", "c5", "c0", "c2", "c3"]]
    for name in templates.load()[0]:
        if name == "auto":
            continue
        look = templates.resolve(name)
        for o in orders:
            p = planner.build(copy.deepcopy(ms), S["music"], look, 40, order=o)
            assert show(p) == o, (name, o, show(p), p["notes"])
            planner.require(p, ms, S["music"], look)
            assert all(abs(s["impacts"][-1]["off_ms"]) < 60 for s in p["shots"]), (name, [s["impacts"][-1]["off_ms"] for s in p["shots"]])
    short = show(planner.build(copy.deepcopy(ms), S["music"], templates.resolve("kill_impact"), 7, order=orders[0]))
    assert len(short) < 6 and short == [c for c in orders[0] if c in short], short
    assert show(planner.build(copy.deepcopy(ms), S["music"], templates.resolve("kill_impact"), 40, order=["c3"]))[0] == "c3", "clips you did not place come after the others"
    from montage import auto
    p, _ = auto.choose(copy.deepcopy(ms), S["music"], {**Project().data["settings"], "length": 40}, "minecraft", order=orders[1])
    assert show(p) == orders[1], show(p)
    q = Project(); q.open()
    q.data.update(media=copy.deepcopy(ms), music=copy.deepcopy(S["music"]))
    q.data["settings"].update(style="kill_impact", length=40)
    q.settings({"order": orders[0]})
    q.generate(); assert not wait(q)["error"], q.job
    assert show(q.data["plan"]) == orders[0]
    q.shot(0, "set", values={"effects": .5}); q.shot(1, "lock")
    q.shot(0, "move", to=3)
    want = ["c4", "c3", "c2", "c5", "c1", "c0"]
    s = q.data["plan"]["shots"]
    assert show(q.data["plan"]) == want == q.data["settings"]["order"] and s[3]["ov"] == {"effects": .5} and [x["locked"] for x in s] == [True] + [False] * 5, (show(q.data["plan"]), s[3]["ov"])
    q.history(True)
    assert show(q.data["plan"]) == orders[0] == q.data["settings"]["order"]
    soon = copy.deepcopy(ms); soon[0]["inventory"] = [[14.36, 15.5]]       # the last clip of your order has an inventory right after the kill
    for name in ("kill_impact", "cinematic", "smooth_flow"):
        look = templates.resolve(name); x = planner.build(soon, S["music"], look, 40, order=orders[0]); last = x["shots"][-1]
        planner.require(x, soon, S["music"], look)
        assert last["media"] == "c0" and last["end"] - last["impacts"][-1]["t"] > .85 and planner.src_end(last) <= 14.36, (name, last["end"] - last["impacts"][-1]["t"], planner.src_end(last))
    was = q.data["plan"]["shots"][2]; q.shot(2, "more", value=3)
    now = q.data["plan"]["shots"][2]
    assert show(q.data["plan"]) == orders[0] and now["src"] < was["src"] - 1.5 and q.clip(now["media"])["more"] == 3, (was["src"], now["src"])
    q.shot(2, "more", value=0)
    q.settings({"order": []})
    assert q.data["stale"] and q.data["settings"]["order"] == []
    q.open()


def test_beats():
    for bpm in (90, 128, 150, 174):
        p, beats, drop = mf.song(D, bpm, 40, name=f"s{bpm}")
        r = music.analyse(p)
        ratio = r["bpm"] / bpm
        octave = min((.5, 1, 2), key=lambda k: abs(ratio - k))
        assert abs(ratio / octave - 1) < .015, (bpm, r["bpm"])
        grid = np.arange(beats[0], beats[-1] + .01, 60 / bpm / max(octave, 1))
        err = [np.abs(grid - b["t"]).min() for b in r["beats"] if grid[0] <= b["t"] <= grid[-1]]
        assert np.percentile(err, 90) < .025, (bpm, np.percentile(err, 90))
        if bpm == 128:
            assert min(abs(d["t"] - drop) for d in r["drops"]) < .05, (r["drops"], drop)
            S["music"] = r


def test_changing_tempo():
    parts, t, true = [], .2, []
    y = np.zeros(mf.SR * 40)
    k = mf.boom(1)[:9600]
    while t < 39:
        true.append(t)
        y[int(t * mf.SR):int(t * mf.SR) + len(k)] += k[:len(y) - int(t * mf.SR)]
        t += 60 / (110 if t < 20 else 140)
    mf.save_wav(D / "change.wav", y * .7)
    r = music.analyse(D / "change.wav")
    got = np.array([b["t"] for b in r["beats"]])
    hit = np.mean([np.abs(got - x).min() < .04 for x in true if x < 38])
    assert hit > .9, hit


def test_plans_every_template():
    """No speed, no repeats, complete plays, hits on accents: for all templates."""
    lib = templates.load()[0]
    assert len(lib) >= 20
    for name in lib:
        look = templates.resolve(name)
        for seed in (1, 2):
            p = planner.build(S["media"], S["music"], look, 18, seed)
            bad = [i for i in planner.inspect(p, S["media"], S["music"], look) if i["hard"] and not i["ok"]]
            assert not bad, (name, bad)
            used = [s["cluster"] for s in p["shots"]]
            assert len(used) == len(set(used)), (name, "a play was used twice")
            clips = [s["media"] for s in p["shots"]]
            assert len(clips) == len(set(clips)), (name, "a clip was shown twice")
            for s in p["shots"]:
                mine = [c for c in planner.plays(S["media"], templates.at(look, 0), 60 / S["music"]["bpm"]) if c["media"] == s["media"]]
                top = max(c["score"] for c in mine)
                assert next(c["score"] for c in mine if c["id"] == s["cluster"]) >= 0.75 * top, (name, "not one of the best moments of its clip")
                events = [e for e in next(m for m in S["media"] if m["id"] == s["media"])["events"] if e["on"]]
                last = s["impacts"][-1]["src"]
                assert not [e for e in events if last < e["t"] < last + .5], (name, "stopped in the middle of the action")
            for s in p["shots"]:
                assert not {"keys", "speed", "slow"} & set(s), "a shot carries a speed"
                assert planner.src_end(s) - planner.src_start(s) <= s["end"] - s["start"] + 1e-6, (name, "sped up")
                for x in s["impacts"]:
                    assert abs(planner.source_time(s, x["t"]) - x["src"]) < 1e-3, (name, "a hit is not where the plan says")
                assert min(abs(x["off_ms"]) for x in s["impacts"]) < 5, (name, "main hit is off the beat")
            assert p["shots"][-1]["end"] - p["shots"][-1]["impacts"][-1]["t"] >= 0.5, (name, "abrupt ending")


def test_speed_cannot_be_asked_for():
    for key in ("speed", "slow", "fast", "hold", "step_fps"):
        try:
            templates.clean({"name": "x", "values": {key: 0.5}})
            raise AssertionError(f"{key} was accepted")
        except ValueError as e:
            assert "speed" in str(e)
    assert not {"slow", "fast", "speed"} & (set(templates.NUMBERS) | set(templates.WORDS))
    p = planner.build(S["media"], S["music"], templates.resolve("impact"), 12)
    forged = copy.deepcopy(p)
    forged["shots"][0]["keys"] = [[0, 0, .5], [1, 2, 3]]
    try:
        planner.require(forged, S["media"], S["music"], templates.resolve("impact"))
        raise AssertionError("a forged speed curve was accepted")
    except planner.PlanError:
        pass
    for rate in ([[0, 1.5]], [[p["shots"][0]["main"] - .1, .5]]):       # faster than recorded, or slow during the fight
        forged = copy.deepcopy(p)
        forged["shots"][0]["rate"] = rate
        try:
            planner.require(forged, S["media"], S["music"], templates.resolve("impact"))
            raise AssertionError(f"the speed {rate} was accepted")
        except planner.PlanError as e:
            assert "speed" in str(e)


def test_repeats_are_impossible():
    look = templates.resolve("impact")
    # The same recording again under another name, cut differently and compressed again
    src, dup = S["paths"]["clip_a"], D / "totally_different_name.mp4"
    media.run([media.tool("ffmpeg"), "-y", "-v", "error", "-ss", "0.7", "-i", str(src), "-c:v", "libx264", "-crf", "28",
               "-preset", "ultrafast", "-c:a", "aac", str(dup)])
    m = media.probe(dup)
    m.update(gameplay.analyse(m), id="copy")
    both = S["media"] + [m]
    assert planner.link_copies(both) == [m["name"]], "the copy was not recognised"
    assert abs(m["same_shift"] - 0.7) < .06, m["same_shift"]
    for seed in range(4):
        p = planner.build(both, S["music"], look, 30, seed)
        assert sum(s["media"] in ("m0", "copy") for s in p["shots"]) == 1, "a recording and its copy were both used"
        assert p["length"] < 30, "too little footage must give a shorter edit"
    forged = copy.deepcopy(p)
    forged["shots"][1].update({k: forged["shots"][0][k] for k in ("media", "src", "cluster", "impacts")})
    forged["shots"][1]["src"] += .2
    try:
        planner.require(forged, both, S["music"], look)
        raise AssertionError("a repeated shot passed the gate")
    except planner.PlanError as e:
        assert "clip" in str(e)


def coded(path, seconds=9, fps=120):
    """A recording whose frame number can be read back from the picture."""
    w, h = 640, 360
    p = subprocess.Popen([media.tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for n in range(seconds * fps):
        f = np.full((h, w), 90, np.uint8)
        for b in range(12):
            f[140:220, 128 + b * 32:160 + b * 32] = 225 if n >> b & 1 else 12
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()


def read_code(f, m):
    """Find each bit where the camera effect has moved it."""
    out = 0
    for b in range(12):
        x, y = m @ (144 + b * 32, 180, 1)
        out |= int(f[int(y) - 6:int(y) + 6, int(x) - 3:int(x) + 4].mean() > 100) << b
    return out


def test_exported_video_runs_at_1x():
    """Reads frame numbers out of finished exports, for every template and three frame rates."""
    coded(D / "code.mp4")
    m = media.probe(D / "code.mp4")
    ev = [{"t": t, "type": "crystal", "strength": .7, "conf": .9, "on": True, "id": k, "chain": 1} for k, t in enumerate((1.5, 4.0, 7.0))]
    m.update(dx=[0] * 600, dy=[0] * 600, motion_dt=1 / 60, blocked=[], inventory=[], hidden=[], levels=[5, 230, 90, 20])
    ms = [{**m, "id": f"c{k}", "events": [{**e, "id": 0}]} for k, e in enumerate(ev)]
    checked = 0
    for name in list(templates.load()[0])[PART[0]::PART[1]]:
        look = templates.resolve(name, {"grading": 0, "slowmo": 0}, override={"blur": 0})        # motion blur would smear the number, not move it
        plan = planner.build(ms, S["music"], look, 7)
        for fps in ((60, 120, 30) if name == "impact" else (60,)):
            out = D / "speed.mp4"
            render.render(plan, ms, S["music"], look, {**EXPORT, "fps": fps, "quality": "max"}, out)
            t0, k, painter = plan["music_start"], 0, effects.Painter((640, 360), (640, 360), "crop")
            for f in media.frames(media.probe(out), 0, plan["length"]):
                t = t0 + k / fps
                k += 1
                s = next(s for s in plan["shots"] if t < s["end"] - 1e-6 or s is plan["shots"][-1])
                v = templates.at(look, (s["start"] - t0) / plan["length"], plan["shots"].index(s))
                ahead = v["build_len"] + .02 if v["build"] != "none" else .1       # the number cannot be read in the dark or under another clip
                out_ = max(.52, v["fade_out"] + .02) if s is plan["shots"][-1] else .4
                calm = t - s["start"] > max(.4, s["trans"].get("span", 0) + .02) and s["end"] - t > out_ and all(not -ahead < t - i["t"] < 1.2 for i in s["impacts"])
                calm = calm and not any(-fx.reach(c)[0] - .02 <= t - c["t"] <= fx.reach(c)[1] + .02 for c in s["cues"] if c["fx"] != "drift")
                if not calm:
                    continue
                want = planner.source_time(s, t) * 120
                st = effects.frame_state(t, s, None, templates.at(look, (s["start"] - t0) / plan["length"], plan["shots"].index(s)))
                got = read_code(f.mean(2), painter.matrix(st["scale"], st["x"], st["y"], st["rot"]))
                assert abs(got - want) <= 1.01, f"{name} at {fps} fps: frame {got} shown, {want:.1f} expected"
                checked += 1
    assert checked > 700 / PART[1], checked


def test_looks_differ():
    """Same kills, every template: colours, cuts, ideas, transitions and tempo must not be near copies."""
    marks, ms = {}, killers()
    for name in [n for n, x in templates.load()[0].items() if x["category"] not in ("Learned", "Auto")]:
        look = templates.resolve(name, {"grading": 1, "tint": 1})      # its whole look
        p = planner.build(ms, S["music"], look, 24)
        st = templates.at(look, 0)
        im = cv2.resize(np.random.default_rng(0).integers(40, 200, (12, 20, 3), np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST)
        shot = {**staged("quiet_hero"), "cues": []}
        pt, tb = effects.Painter((320, 180), (320, 180), "crop"), effects.grade_tables([5, 235, 100, 80], st)
        pic = cv2.resize(pt.draw(im.copy(), effects.frame_state(-1, shot, None, st), st, tb, 0, [5, 235, 100, 80]), (40, 22)).astype(float).ravel()
        words = tuple(st[k] for k in ("approach", "look", "sound", "open", "close")) + tuple(st["transitions"])
        marks[name] = (pic, words, [round(s["end"] - s["start"], 1) for s in p["shots"]], [s["cluster"] for s in p["shots"]],
                       sorted(p["ideas"].items()), p["joins"], [s.get("tempo") for s in p["shots"]])
    names, worst = list(marks), (9e9, None)
    for i, a in enumerate(names):
        for b in names[:i]:
            x, y = marks[a], marks[b]
            d = np.abs(x[0] - y[0]).mean() + 2 * sum(p != q for p, q in zip(x[1], y[1])) + 3 * sum(x[k] != y[k] for k in range(2, 7))
            worst = min(worst, (d, (a, b)), key=lambda z: z[0])
    assert worst[0] > 9, worst


def test_washed_out_scenes():
    """A desert at noon must not burn out, whatever the template and whatever happens on the kill."""
    sand = np.full((180, 320, 3), (165, 215, 235), np.uint8)
    sand[:90] = (245, 215, 185)
    lv = [120, 238, 200, 60]
    p = effects.Painter((320, 180), (320, 180), "crop")
    for name in templates.load()[0]:
        st = templates.at(templates.resolve(name, {"grading": 1}), 0)
        if st["look"] == "manga":
            continue
        out = p.draw(sand.copy(), effects.frame_state(-1.9, staged("quiet_hero"), None, st), st, effects.grade_tables(lv, st), 1, lv)
        assert out.mean() < sand.mean() * 1.05 and (out.min(2) > 246).mean() < .05, (name, out.mean(), sand.mean())
    st = templates.at(templates.resolve("impact", {"grading": 1}), 0)
    tb, bad = effects.grade_tables(lv, st), []
    for idea, (_, parts) in fx.IDEAS.items():
        if any(f in ("veil", "defocus", "flicker", "smash") for f, _, _ in parts):      # bright on the hit, but a desert has to be back quickly
            late = p.draw(sand.copy(), effects.frame_state(.27, staged(idea), None, st), st, tb, 1, lv)
            assert late.mean() < sand.mean() * 1.1, (idea, "stays white in the desert", late.mean(), sand.mean())
            continue
        if any(f in ("impact_frame", "overburn", "flash", "outline_build") for f, _, _ in parts):
            continue                                        # meant to be bright, and over at once: see test_effects_never_hide_the_fight
        for t in (0, .03, .1):
            out = p.draw(sand.copy(), effects.frame_state(t, staged(idea), None, st), st, tb, 1, lv)
            if out.mean() > sand.mean() * 1.1 or (out.min(2) > 246).mean() > .08:
                bad.append((idea, t, round(float(out.mean())), round(float((out.min(2) > 246).mean()), 2)))
    assert not bad, bad


def test_shake_never_shows_borders():
    white = np.full((360, 640, 3), 200, np.uint8)
    st = {**templates.at(templates.resolve("overedit", {"grading": 1}), 0), "vignette": 0}
    p, table = effects.Painter((640, 360), (640, 360), "crop"), effects.grade_tables([0, 255, 110, 80], st)
    for idea, (_, parts) in fx.IDEAS.items():
        cues = [c for c in staged(idea, 1.5)["cues"] if fx.FAMILY[c["fx"]] in ("shake", "zoom", "release") or c["fx"] in ("tilt", "creep")]
        shot = {**staged(idea), "cues": cues}
        for k in range(-60, 60, 3) if cues else ():
            low = p.draw(white, effects.frame_state(k / 60, shot, None, st), st, table, k, [0, 255, 110, 80]).min()
            assert low > 90, (idea, k / 60, low)


def test_hud_stays_put():
    im = np.random.default_rng(1).integers(0, 255, (360, 640, 3), np.uint8)
    st = {**templates.at(templates.resolve("impact", {"grading": 1}), 0), "vignette": 0}
    p, tb = effects.Painter((640, 360), (640, 360), "crop"), effects.grade_tables([0, 255, 128, 80], st)
    a = p.draw(im, effects.frame_state(-1.9, staged("punch_in"), None, st), st, tb, 0, [0, 255, 128, 80]).astype(int)
    for idea in ("tick_zoom", "reveal", "steps"):
        shot = staged(idea)
        shot["cues"] = [c for c in shot["cues"] if fx.FAMILY[c["fx"]] == "zoom"]
        b = p.draw(im, effects.frame_state(.02, shot, None, st), st, tb, 1, [0, 255, 128, 80]).astype(int)
        assert np.abs(a - b)[335:355, 240:400].mean() < 4 < np.abs(a - b)[100:200, 240:400].mean(), idea


def test_effects_never_hide_the_fight():
    """Every idea: the picture of the hit is there, dark moments end before it, bright ones are over at once."""
    im = cv2.resize(np.random.default_rng(3).integers(30, 120, (45, 80, 3), np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST)
    st = {**templates.at(templates.resolve("kill_impact"), 0)}
    p, tb = effects.Painter((640, 360), (640, 360), "crop"), effects.grade_tables([0, 200, 75, 80], st)
    light = lambda t, shot: float(p.draw(im, effects.frame_state(t, shot, {"trans": CUT}, st), st, tb, 0, [0, 200, 75, 80])[:300].mean())
    calm = light(-1.9, {**staged("glow"), "cues": []})
    for idea in fx.IDEAS:
        shot = staged(idea)
        assert light(0.0, shot) > .6 * calm, (idea, "the hit is in the dark", light(0.0, shot), calm)
        assert .5 * calm < light(.2, shot) < 2.1 * calm, (idea, "the outcome cannot be seen", light(.2, shot), calm)
        after = light(1.9, shot)
        assert .8 * calm < after < 1.2 * calm, (idea, "the effect does not end", after, calm)
    dark = staged("blackout_burst")
    assert light(-.05, dark) < .3 * calm < light(-.5, dark), "the light does not go out before the best kill"
    x = np.full(600, 60.0); x[200:226] = np.linspace(60, 3, 26); x[226:300] = 60 + 90 * np.exp(-np.arange(74) / 12); x[400:] = 170
    got = reference.bursts(x)
    assert len(got) == 1 and abs(got[0][0] - 226 / 60) < .04 and .3 < got[0][1] < .5, got


def killers(n=8):
    """Clips with a chain and a kill each, for planning only."""
    ev = lambda t, k, chain, kind="crystal": {"t": t, "type": kind, "strength": 1.2 if "kill" in kind else .7, "conf": 1, "on": True, "id": k, "chain": chain, "x": .5, "y": .4}
    return [{"id": f"q{i}", "name": f"q{i}", "path": f"q{i}", "duration": 9.0, "fps": 60, "grid_fps": 60, "blocked": [], "inventory": [], "hidden": [], "uses": [], "sig": None,
             "dx": [0] * 200, "dy": [0] * 200, "motion_dt": .05, "detector": "crystal", "levels": [5, 200, 60, 80],
             "events": [ev(3.0 + .1 * i, 0, 1), ev(3.15 + .1 * i, 1, 2, "double tap"), ev(4.6 + .1 * i, 2, 1, "kill")]} for i in range(n)]


def test_effects_have_variety():
    """The complaint that started this engine: the same effects again and again, whatever the style, the clips and the seed."""
    ms, heroes, all_ideas = killers(), set(), set()
    for name in templates.load()[0]:
        p = planner.build(ms, S["music"], templates.resolve(name), 24)
        g = review.groups(p["shots"])
        big = [x[1] for x in g if fx.IDEAS[x[1]][0] != "minor"]
        if approach.ALL[templates.at(templates.resolve(name), 0)["approach"]].get("motif"):      # its signature comes back on purpose, and nothing else
            assert not [x for x in g if x[1] in approach.MOTIFS and not {c["fx"] for c in x[3]} & {"veil", "defocus", "kick", "flicker", "smash"}], (name, "dark without the hit after it", g)
            assert big and set(big) <= approach.MOTIFS and p["review"]["score"] >= 75, (name, big, p["review"])
            continue
        assert len(big) == len(set(big)) or p["length"] >= 25 and max(map(big.count, big)) <= 2, (name, big)
        assert sum(fx.IDEAS[w][0] == "hero" for w in big) <= 1, (name, big)
        assert all(a != b for a, b in zip(big, big[1:])), (name, big)
        hits = sum(len(s["impacts"]) for s in p["shots"])
        assert len(g) <= .7 * hits, (name, "nothing is left alone", len(g), hits)
        assert p["review"]["score"] >= 75, (name, p["review"])
        heroes |= {w for w in big if fx.IDEAS[w][0] == "hero"}; all_ideas |= {x[1] for x in g}
    assert len(heroes) >= 7 and len(all_ideas) >= 25, (heroes, all_ideas)
    # another version of the same edit is a different edit, the same seed is the same edit
    look = templates.resolve("kill_impact")
    a, b, c = (planner.build(ms, S["music"], look, 24, seed) for seed in (1, 1, 2))
    assert a["shots"] == b["shots"]
    assert [x[1] for x in review.groups(a["shots"])] != [x[1] for x in review.groups(c["shots"])]


def test_review_repairs_a_bad_timeline():
    """A timeline spammed on purpose has to come out clean."""
    ms, look = killers(), templates.resolve("kill_impact")
    p = planner.build(ms, S["music"], look, 24)
    for s in p["shots"]:                                    # the same loud thing on every single hit
        s["cues"] = [{"fx": f, "t": h["t"], "p": 1.4, "len": .4, "v": 0, "idea": "flashcut", "x": .5, "y": .4} for h in s["impacts"] for f in ("flash", "snap_zoom")]
    p["shots"][1]["rate"] = [[p["shots"][1]["main"] - .1, .4]]
    styles = [templates.at(look, 0)] * len(p["shots"])
    r = review.correct(p, ms, S["music"], styles, [])
    names = [x[1] for x in review.groups(p["shots"])]
    assert len(names) <= 2 and r["fixed"] and "rate" not in p["shots"][1], (names, r["fixed"])
    assert review.window(p["shots"], review.LIGHT, 2.0)[0] <= 1.9


def test_song_sections():
    m = S["music"]
    drop = m["drops"][0]["t"]
    assert song.section(m, drop + 1)["kind"] == "drop" and song.section(m, drop - 1)["kind"] != "drop"
    assert song.accent(m, drop)["grade"] == song.DROP
    grades = [b["grade"] for b in song.structure(m)["beats"]]
    assert .05 < np.mean([g >= song.MAJOR for g in grades]) < .6, "every beat counts as a strong one"


def test_slow_motion_starts_on_the_kill():
    """Time slows down right after the last hit, clearly, and for as long as there is footage; never before the hit."""
    from montage import director
    for kind in ("settle", "breath", "brake", "freeze"):
        keys = director.slow_out(kind, 10 + director.GUARD, 11.5, 0.4)
        assert keys[0][0] - 10 <= 0.05 and keys[0][1] == 1.0, (kind, keys[0])
        assert max(k[1] for k in keys) <= 1 and min(k[1] for k in keys) <= 0.45, (kind, keys)
    settle = director.slow_out("settle", 10.04, 11.5, 0.4)
    assert next(t for t, v in settle if v <= 0.4 + 1e-6) - 10 <= 0.35, settle      # fully slow within a third of a second


def test_slow_motion_is_honest():
    """Reads frame numbers out of an export with slow motion: every fight at real speed, never a jump ahead."""
    coded(D / "slowcode.mp4")
    m = media.probe(D / "slowcode.mp4")
    m.update(dx=[0] * 600, dy=[0] * 600, motion_dt=1 / 60, blocked=[], inventory=[], hidden=[], levels=[5, 230, 90, 20])
    ms = [{**m, "id": f"c{k}", "events": [{"t": t, "type": "crystal", "strength": .7, "conf": .9, "on": True, "id": 0, "chain": 1}]} for k, t in enumerate((1.5, 4.0, 7.0))]
    look = templates.resolve("raw_sync", {"grading": 0, "slowmo": 0}, override={"blur": 0})
    plan = planner.build(ms, S["music"], look, 7)
    look = templates.resolve("raw_sync", {"grading": 0, "slowmo": 1, "transitions": 0}, override={"blur": 0, "velocity": 1})
    for s, kind in zip(plan["shots"], ("settle", "freeze", "breath")):
        s["ov"]["tempo"] = kind
    plan = planner.finish(plan, ms, S["music"], look)
    planner.require(plan, ms, S["music"], look)
    assert [s.get("tempo") for s in plan["shots"]] == ["settle", "freeze", "breath"], [s.get("tempo") for s in plan["shots"]]
    for s in plan["shots"]:
        s["cues"] = []
    render.render(plan, ms, S["music"], look, {**EXPORT, "fps": 60, "quality": "max"}, D / "slow.mp4")
    painter, t0, real, still, slow = effects.Painter((640, 360), (640, 360), "crop"), plan["music_start"], 0, 0, 0
    shift = {}                                              # the renderer moves a shot by less than half a recorded frame, so that real speed shows real pictures
    for s in plan["shots"]:
        T = t0 + np.arange(math.ceil((s["start"] - t0) * 60 - 1e-6), round((s["end"] - t0) * 60)) / 60
        first = planner.source_time(s, T[planner.speed_at(s, T) > .999][0]) * 120
        shift[s["id"] if "id" in s else s["media"]] = round(float(first)) - float(first)
    for k, f in enumerate(media.frames(media.probe(D / "slow.mp4"), 0, plan["length"])):
        t = t0 + k / 60
        s = next(s for s in plan["shots"] if t < s["end"] - 1e-6 or s is plan["shots"][-1])
        if t - s["start"] < .1 or s["end"] - t < .06 or s is plan["shots"][-1] and s["end"] - t < .5:
            continue
        v, want = planner.speed_at(s, t), planner.source_time(s, t) * 120 + shift[s["id"] if "id" in s else s["media"]]
        st = effects.frame_state(t, s, None, templates.at(look, 0))
        if 1e-6 < v < 1 - 1e-6 and abs(want - round(want)) > .1:
            slow += 1                                       # a picture between two recorded ones has no number
            continue
        got = read_code(f.mean(2), painter.matrix(st["scale"], st["x"], st["y"], st["rot"]))
        assert abs(got - want) <= 1.01, (round(t, 3), got, want, v)
        real, still = real + (v == 1), still + (v == 0)
    assert real > 120 and still >= 5 and slow > 15, (real, still, slow)


def test_kill_feed():
    """Rows drawn like Valorant draws them: a kill, somebody else's kill, a second kill, your death."""
    def row(img, y, own):
        yellow, green, red, x1 = (90, 235, 235), (150, 190, 90), (85, 85, 235), int(.985 * feed.W)
        a, mid = x1 - 300, x1 - 140
        left, right = (red, green) if own == "death" else (green, red)
        img[y:y + feed.PITCH, a:mid], img[y:y + feed.PITCH, mid:x1] = left, right
        rng = np.random.default_rng(y + len(str(own)))
        for x in range(x1 - 70, x1 - 10, 8):
            img[y + 9:y + 24, x:x + int(rng.integers(2, 6))] = 250
        if own:
            p, q = (mid, x1) if own == "death" else (a, mid)
            img[y:y + 2, p:q] = yellow; img[y + feed.PITCH:y + feed.PITCH + 2, p:q] = yellow
    img = np.full((feed.H, feed.W, 3), 70, np.uint8)
    row(img, 10, "kill"); row(img, 50, None); row(img, 90, "kill"); row(img, 130, "death")
    got = [(k, abs(y - want) <= 2) for (y, k, _), want in zip(feed.rows(img), (10, 90, 130))]
    assert got == [("kill", True), ("kill", True), ("death", True)], got
    assert not feed.rows(np.full((feed.H, feed.W, 3), (90, 235, 235), np.uint8)), "a yellow wall is not a kill"
    # a row counts from the plain teal bar it begins with; one that was already there, or a teal wall, is no new kill
    x1, wall = int(.985 * feed.W), np.full((feed.H, 150, 3), 70, np.uint8)
    bar, named = wall.copy(), wall.copy()
    bar[49:49 + feed.PITCH] = (170, 182, 92)
    named[10:10 + feed.PITCH] = img[10:10 + feed.PITCH, x1 - 150:x1]
    low = wall.copy(); low[49:49 + feed.PITCH] = named[10:10 + feed.PITCH]
    who = cv2.resize(named[15:10 + feed.PITCH - 4], (50, 8), interpolation=cv2.INTER_AREA)
    assert feed.born([wall] * 5 + [bar], 49, who) == 0
    cream = np.full((feed.H, feed.W, 3), (178, 215, 238), np.uint8)
    assert feed.framed(img, 10) and not feed.framed(cream, 10), "a cream wall was taken for the yellow frame"
    assert feed.born([wall] * 5 + [bar] + [low] * 40 + [named] * 20, 10, who) == 60, "a row that moved up lost its beginning"
    assert feed.born([low] * 40 + [named] * 20, 10, who) is None, "an old row was taken for a new kill"
    assert feed.born([np.full_like(wall, (170, 182, 92))] * 5, 49, who) is None, "a teal wall was taken for a new kill"
    ev = feed.events([5.0, 6.0, 15.0], [(4.88, .9), (5.9, .8)])
    assert [e["type"] for e in ev] == ["kill", "double kill", "kill"] and abs(ev[0]["t"] - 4.88) < .02, ev


def test_blended_clips_keep_their_speed():
    ms = S["media"]
    look = templates.resolve("ref_long_melt", {"effects": 0, "shake": 0, "transitions": 1, "grading": 0, "slowmo": 0})
    plan = planner.build(ms, S["music"], look, 14)
    for s in plan["shots"][1:]:
        s["ov"]["transition"] = "dissolve"
    plan = planner.finish(plan, ms, S["music"], look)
    by = {m["id"]: m for m in ms}
    both = [(a, b) for a, b in zip(plan["shots"], plan["shots"][1:]) if b["trans"]["kind"] in planner.OVERLAP]
    assert both, "no blend was planned"
    for a, b in both:
        end, m = planner.src_end(a) + b["trans"]["span"], by[a["media"]]
        assert end < m["duration"] and not any(p < end and q > planner.src_end(a) for p, q in m.get("inventory", []))
    a, b = both[0]
    a, b, seen, real = copy.deepcopy(a), copy.deepcopy(b), [], render.reveal
    b["trans"]["power"] = 0
    a["end"] = b["start"]
    try:
        render.reveal = lambda old, new, kind, u, power=1: (seen.append((old.copy(), new.copy())), real(old, new, kind, u))[1]
        i = plan["shots"].index(both[0][1])
        jobs = render.jobs_for({**plan, "shots": plan["shots"][:i - 1] + [a, b] + plan["shots"][i + 1:]}, ms, S["music"], look, EXPORT, D, False)[0]
        render.segment(jobs[i])
    finally:
        render.reveal = real
    n = len(seen)
    assert n == round(b["trans"]["span"] * 60)
    for m, start, k in ((by[a["media"]], planner.src_end(a), 0), (by[b["media"]], b["src"], 1)):
        want = list(render.take(m, start, n, 60, False))
        diff = [min(range(n), key=lambda j: np.abs(want[j].astype(int) - s[k]).mean()) - i for i, s in enumerate(seen)]
        exact = [np.abs(want[i].astype(int) - s[k]).mean() for i, s in enumerate(seen)]
        assert max(exact) < 2 or max(map(abs, diff)) <= 1, (diff, exact)


def test_motion_blur_only_where_something_moves():
    big = cv2.GaussianBlur(np.random.default_rng(4).integers(0, 255, (720, 1400, 3), np.uint8), (0, 0), 6)
    big = cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX)
    s = effects.Shutter(1, 1 / 60)
    a, b = big[:, :1280].copy(), big[:, 28:1308].copy()
    s.step(a)
    assert s.step(a) is a, "a still picture must stay untouched"
    out = s.step(b)
    edge = lambda x: float(np.abs(np.diff(x[100:500, 100:1100].astype(int), axis=1)).mean())
    assert edge(out) < .85 * edge(b), (edge(out), edge(b))
    assert np.array_equal(out[640:, 440:840], b[640:, 440:840]), "the hotbar must stay sharp"


def test_every_approach_is_complete():
    """Each philosophy names only effects, ideas and transitions that exist, and every template has one."""
    for name, a in approach.ALL.items():
        assert set(a["like"]) <= set(fx.FX), (name, set(a["like"]) - set(fx.FX))
        assert set(a["heroes"]) <= {k for k, v in fx.IDEAS.items() if v[0] == "hero"}, name
    for idea, (level, parts) in fx.IDEAS.items():
        assert level in ("hero", "major", "minor") and 0 < len(parts) <= 4 and all(f in fx.FX and f in fx.LENGTH for f, _, _ in parts), idea
    used = [templates.at(templates.resolve(n), 0)["approach"] for n in templates.load()[0]]
    assert set(used) <= set(approach.ALL) and len(set(used)) >= 9, used


def test_every_edit_became_its_own_style():
    lib = {n: x["values"] for n, x in templates.load()[0].items() if n.startswith("ref_")}
    assert len(lib) == 11
    keys = ("build", "burst", "burst_len", "build_len", "melt", "blur", "look", "sat", "zoom", "shake", "lead", "linger", "fade_out", "spark")
    names = list(lib)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            other = sum(lib[a][k] != lib[b][k] for k in keys) + (lib[a]["transitions"] != lib[b]["transitions"])
            assert other >= 6, f"{a} and {b} are nearly the same"


def test_render_sync_and_cache():
    look = templates.resolve("impact")
    plan = planner.build(S["media"], S["music"], look, 14)
    cache = D / "shots"
    r = render.render(plan, S["media"], S["music"], look, EXPORT, D / "out.mp4", cache=cache)
    assert r["ok"], [c for c in r["checks"] if not c["ok"]]
    calm = templates.resolve("impact", {"effects": 0, "shake": 0})      # ink frames right after a hit would hide its flash from this measurement
    render.render(plan := planner.finish(copy.deepcopy(plan), S["media"], S["music"], calm), S["media"], S["music"], calm, EXPORT, D / "calm.mp4")
    c = np.array([f[140:220, 280:360].mean() for f in media.frames(media.probe(D / "calm.mp4"), 0, plan["length"])])
    for s in plan["shots"]:
        for i in s["impacts"]:
            k = round((i["t"] - plan["music_start"]) * 60)
            if 8 <= k < len(c) - 8:
                j = k - 7 + int(np.diff(c[k - 8:k + 8]).argmax())
                assert abs(j - k) <= 1, f"hit shown {j - k} frames off"
    plan = planner.finish(plan, S["media"], S["music"], look)
    S["plan"] = plan
    again = render.render(plan, S["media"], S["music"], look, EXPORT, D / "out2.mp4", cache=cache)
    assert again["reused"] == again["shots"], "nothing changed, but shots were rendered again"
    one = copy.deepcopy(plan)
    one["shots"][1]["ov"]["effects"] = .2
    part = render.render(one, S["media"], S["music"], look, EXPORT, D / "out3.mp4", cache=cache)
    assert part["shots"] - part["reused"] == 1, "changing one shot must render one shot"
    # The recordings are loud on every hit, and none of it may be heard
    silent = templates.resolve("raw_sync", {"music": 0, "sfx": 0})
    assert np.abs(sound.mix(plan, S["media"], S["music"], silent)).max() < 1e-6, "clip sound leaked into the mix"


def test_file_sizes():
    noisy = D / "noise.mp4"                                 # as hard to compress as gameplay can get
    media.run([media.tool("ffmpeg"), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=60:d=9,noise=alls=22:allf=t",
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p", str(noisy)])
    m = media.probe(noisy)
    ev = [{"t": t, "type": "crystal", "strength": .7, "conf": .9, "on": True, "id": k, "chain": 1} for k, t in enumerate((1.5, 4.0, 7.0))]
    m.update( dx=[0] * 600, dy=[0] * 600, motion_dt=1 / 60, blocked=[], inventory=[], hidden=[], levels=[5, 230, 90, 20])
    look, sizes = templates.resolve("raw_sync"), {}
    ms = [{**m, "id": f"n{k}", "events": [{**e, "id": 0}]} for k, e in enumerate(ev)]
    plan = planner.build(ms, S["music"], look, 7)
    for q in ("small", "balanced", "high", "original", "master"):
        r = render.render(plan, ms, S["music"], look, {**EXPORT, "quality": q}, D / f"{q}.mp4")
        sizes[q] = r["megabytes"]
        assert r["megabytes"] <= render.estimate({**EXPORT, "quality": q}, [m], plan["length"])["limit_mb"] * 1.05, (q, r["megabytes"])
    assert sizes["small"] < sizes["balanced"] < sizes["high"] < sizes["original"] < sizes["master"], sizes
    r = render.render(plan, ms, S["music"], look, {**EXPORT, "quality": "custom", "max_mb": 3}, D / "custom.mp4")
    assert 1.2 < r["megabytes"] <= 3.06, r["megabytes"]


def test_vertical_and_plain():
    look = templates.resolve("cinematic")
    p = planner.build(S["media"], S["music"], look, 8)
    for framing in ("crop", "fit"):
        r = render.render(p, S["media"], S["music"], look, {**EXPORT, "aspect": "9:16", "framing": framing, "fps": 30},
                          D / f"{framing}.mp4", plain=framing == "fit")
        assert r["ok"], [c for c in r["checks"] if not c["ok"]]


def test_references_become_templates():
    """An edit with known cuts and black dips is measured, saved, and changes what the planner does."""
    parts, w, h = [], 640, 360
    p = subprocess.Popen([media.tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "60", "-i", "-",
                          "-i", str(D / "s128.wav"), "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(D / "ref.mp4")],
                         stdin=subprocess.PIPE)
    rng = np.random.default_rng(4)
    for n, (length, colour) in enumerate(((3, (40, 60, 160)), (5, (150, 90, 40)), (4, (60, 150, 60)), (6, (160, 160, 90)))):
        world = np.clip(np.kron(rng.integers(0, 90, (40, 60, 1)), np.ones((20, 20, 1))) + np.array(colour), 0, 255).astype(np.uint8)
        bar = np.kron(rng.integers(0, 255, (7, 24, 3)), np.ones((5, 8, 1))).astype(np.uint8)
        for k in range(length * 60):
            x = int(200 + 150 * np.sin(k / 40))
            f = world[100:100 + h, x:x + w].copy()
            f[322:357, 224:416] = bar
            if n == 1 and k > length * 60 - 16:             # the second shot fades out
                f = (f * max(0, (length * 60 - 6 - k) / 10)).astype(np.uint8)
            p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    r = reference.analyse(media.probe(D / "ref.mp4"))
    assert r["facts"]["shots"] == 4 and r["facts"]["cuts"]["dip"] == 1, r["facts"]
    assert np.abs(np.array(r["facts"]["lengths"]) - [3, 5, 4, 6]).max() < .4, r["facts"]["lengths"]
    t = templates.clean(reference.template([r], "Learned test", "learned_test"))
    assert "dip" in t["values"]["transitions"] and t["values"]["longest"] > 4.5
    a, b = {**t, "id": "slow"}, copy.deepcopy(t)
    b["id"], b["values"]["longest"], b["values"]["setup"], b["values"]["tail"] = "quick", 2.2, .5, .45
    templates.save(a); templates.save(b)
    m = {"id": "long", "duration": 14, "blocked": [], "inventory": [], "hidden": [], "uses": [],
         "events": [{"t": 2 + .8 * k, "type": "crystal", "strength": .7, "conf": .9, "on": True, "id": k, "chain": 1} for k in range(12)]}
    longest = [max(c["events"][-1]["t"] - c["events"][0]["t"] for c in planner.plays([m], templates.at(templates.resolve(n), 0))) for n in ("slow", "quick")]
    assert longest[0] > longest[1] + 1.5, ("the learned shot length changed nothing", longest)
    for n in ("slow", "quick"):
        (templates.MINE / f"{n}.json").unlink()


def test_hotbar():
    """Counts, thrown pearls, a retotem and an anchor, drawn like the game draws them."""
    from montage import hotbar as hb
    u, read = 2.4, []
    items = [(120, 60, 100), (110, 110, 20), (30, 190, 235), (110, 60, 90), (110, 150, 200), (50, 25, 40), (40, 150, 230), (45, 20, 35), (235, 120, 235)]
    rd = hb.Reader(u)

    def strip(counts, held, totem):
        g = np.full((hb.HOT_H, hb.HOT_W, 3), 60, np.uint8)
        def box(x, y, bw, bh, c):
            x, y = hb.HOT_W / 2 + (x - 91) * u, hb.HOT_H + (y - 22) * u
            g[max(0, int(round(y))):int(round(y + bh * u)), max(0, int(round(x))):int(round(x + bw * u))] = c
        for k in range(9):
            if k == held:
                box(20 * k - 1, -1, 24, 23, (235, 240, 235))
            box(20 * k + 1, 1, 20, 20, (40, 40, 40))
            box(20 * k + 4, 4, 14, 14, items[k])
            t = str(counts[k]) if counts[k] else ""
            for j, d in enumerate(reversed(t)):
                for yy, row in enumerate(hb.FONT[int(d)].split()):
                    for xx, c in enumerate(row):
                        if c == "1":
                            box(3 + 20 * k + 11 - 6 * j + xx, 3 + 9 + yy, 1, 1, (255, 255, 255))
        if totem:
            box(-26, 3, 16, 16, (30, 160, 240)); box(-22, 6, 8, 3, (90, 220, 40)); box(-20, 12, 4, 6, (20, 90, 160))
        return g
    now, held = [0, 16, 64, 0, 64, 64, 0, 64, 64], 0
    for i in range(420):
        t = i / 60
        if i == 60: held = 1
        if i == 66: now[1] = 15
        if i == 180: held = 5
        if i == 186: now[5] = 63
        if i == 192: held = 4
        if i == 198: now[4] = 63
        if i == 206: held = 6
        read.append(rd.read(strip(now, held, not 300 <= i < 318)))
    c, sure, h, icons = (np.array(x) for x in zip(*read))
    assert list(c[0]) == [0, 16, 64, 0, 64, 64, 0, 64, 64], c[0]
    found, names = hb.analyse(c, sure, h, icons, None, np.zeros(len(c), bool))
    kinds = [x[1] for x in found]
    assert kinds.count("pearl") == 1 and kinds.count("anchor") == 1 and names[5] == "anchor", (found, names)
    anchor = next(x[0] for x in found if x[1] == "anchor")
    assert 198 <= anchor <= 210, anchor
    back = next(x for x in found if x[1] == "retotem")
    assert abs(back[2] - .3) < .05, back
    # An interface mod draws the bar one pixel lower; and a menu of any design darkens it
    low = [np.vstack([np.full((round(u), hb.HOT_W, 3), 60, np.uint8), strip([0, 16, 64, 0, 64, 64, 0, 64, 64], k % 9, True)])[:hb.HOT_H] for k in range(12)]
    lower = hb.place(low, u)
    assert lower.down == 1 and list(lower.read(low[2])[0]) == [0, 16, 64, 0, 64, 64, 0, 64, 64], (lower.down, lower.read(low[2])[0])
    assert hb.place([strip([0, 16, 64, 0, 64, 64, 0, 64, 64], 2, True)] * 6, u).down == 0
    dark = np.arange(len(icons)) // 30 % 4 == 3
    seen = icons.copy(); seen[dark] = (seen[dark] * .3).astype(np.uint8)
    assert (hb.covered(seen, np.ones(len(icons), bool)) == dark).all(), "an open menu was not recognised"


def test_odd_recordings():
    """The colour description changes in the middle of the file: no picture may come twice. And an end that stands still is seen."""
    import subprocess
    import tempfile
    from montage import crystal, media
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        run = lambda *a: subprocess.run([media.tool("ffmpeg"), "-v", "error", "-y", *map(str, a)], check=True)
        run("-f", "lavfi", "-i", "testsrc2=s=320x180:r=60:d=2", "-c:v", "libx264", "-preset", "ultrafast", d / "a.h264")
        run("-i", d / "a.h264", "-c", "copy", "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=13:video_full_range_flag=0", d / "b.h264")
        (d / "ab.h264").write_bytes((d / "a.h264").read_bytes() + (d / "b.h264").read_bytes())
        run("-r", "60", "-i", d / "ab.h264", "-c", "copy", d / "ab.mp4")
        i = media.probe(str(d / "ab.mp4"))
        n = sum(1 for _ in media.whole(i, 60, (32, 18)))
        assert abs(n - 240) <= 2, ("pictures read", n, "of 240")
    assert crystal.standstill([5.0] * 120 + [0.0] * 90) == 2.0
    assert crystal.standstill([5.0] * 120 + [0.0] * 12) is None and crystal.standstill([5.0] * 60 + [0.0] * 90 + [4.0]) is None


def test_kill_lines():
    """Any wording, any colour, small text, busy background, with other messages before and after."""
    from montage import deaths
    rng = np.random.default_rng(3)

    def chat(lines, size, k):
        g = np.clip(np.kron(rng.integers(60, 190, (17, 32)), np.ones((20, 20))) + k % 7, 0, 255).astype(np.float32)[:334, :640]
        for n, (text, light) in enumerate(reversed(lines)):
            a = deaths.ink(text)
            a = cv2.resize(a, None, fx=size, fy=size, interpolation=cv2.INTER_AREA if size < 1 else cv2.INTER_LINEAR)
            y = int(300 - n * 9 * size - a.shape[0]); x = 60
            part = g[y:y + a.shape[0], x:x + a.shape[1]]
            a = a[:, :part.shape[1]]
            part[:] = np.where(a > 0, part * (1 - a) + light * a, part * (1 + a * .9))
        return np.clip(g, 0, 255).astype(np.uint8)
    who = lambda a, b, n: ("ilu" * 9)[:n] + " " + a + " " + ("ten" * 5)[:b]
    for size, light, line in ((2.4, 170, "was popped to death by"), (3.0, 250, "was blown up by"), (2.0, 200, "was slain by")):
        c, talk = deaths.Chat(), ("ill be back in a bit", 240)
        for k in range(150):                                # the kill at sample 60, more talk at 90
            c.add(k / 10, chat([talk] + [(who(line, 8, 9), light)] * (k >= 60) + [talk] * (k >= 90), size, k))
        c.work()
        found = [l.born for l in c.deaths()]
        assert len(found) == 1 and abs(found[0] - 6) <= .2, (size, line, found)
    # Two kills with the very same message: the first line has faded or scrolled up when the second one appears
    for gap in (40, 130):
        c = deaths.Chat()
        for k in range(200):
            c.add(k / 10, chat([(who("was blown up by", 8, 9), 250)] * (30 <= k < 130) + [(who("was blown up by", 8, 9), 250)] * (k >= 30 + gap), 3.0, k))
        c.work()
        found = [l.born for l in c.deaths()]
        assert len(found) == 2 and abs(found[0] - 3) < .2 and abs(found[1] - 3 - gap / 10) < .2, (gap, found)
    # People talking about a kill are not a kill
    for words in (("we all win this", "help us"), ("it sounds like that was clean", "that was slow"), ("he was up by two", "it was in the blue one")):
        c = deaths.Chat()
        for k in range(80):
            c.add(k / 10, chat([(who("was blown up by", 8, 9), 250)] * (k < 9) + [(w, 245) for w in words] * (k >= 20), 2.6, k))
        c.work()
        assert not c.deaths(), ("ordinary talk counted as a kill", words)


def test_only_confirmed_kills_and_no_inventory():
    def ev(t, k, kind="crystal", **x):
        return {"t": t, "type": kind, "strength": 1.2 if "kill" in kind else .7, "conf": 1, "on": True, "id": k, "chain": 1, **x}
    base = {"fps": 60, "grid_fps": 60, "blocked": [], "hidden": [], "uses": [], "sig": None, "dx": [0] * 400, "dy": [0] * 400, "motion_dt": .05, "detector": "crystal"}
    ms = [{**base, "id": f"c{n}", "name": f"c{n}", "path": f"c{n}", "duration": 20.0, "inventory": inv,
           "events": [ev(3.0, 0), ev(9.0, 1), ev(12.2, 2, pop=.6), ev(13.4, 3)] + ([ev(14.0, 4, "kill")] if n != 2 else [])}
          for n, inv in enumerate(([[14.45, 14.7]], [[12.6, 12.95], [14.33, 14.9]], [], [[15.5, 15.8]]))]
    for name in ("kill_impact", "smooth_flow", "my_style", "learned_lt2_crystal_pvp_montage_11", "phonk_aura"):
        look = templates.resolve(name)
        p = planner.build(ms, S["music"], look, 30)
        assert [s["media"] for s in p["shots"]].count("c2") == 0 and len(p["shots"]) == 3, "a recording without a kill was used as filler"
        assert any("c2" in n and "no kill" in n for n in p["notes"]), p["notes"]
        checks = {c["name"]: c["ok"] for c in planner.inspect(p, ms, S["music"], look)}
        assert checks["No inventory"] and checks["Every shot is a confirmed kill"], (name, checks)
    p = planner.build([ms[2]], S["music"], templates.resolve("kill_impact"), 30)      # not one kill anywhere: the best combo, and it says so
    assert p["shots"] and any("No kill was confirmed" in n for n in p["notes"]), p["notes"]
    p = planner.build([ms[0], ms[2]], S["music"], templates.resolve("kill_impact"), 30)      # one confirmed kill is no edit yet: the other clip gets in, and it says so
    assert len(p["shots"]) == 2 and any("c2" in n and "best combo" in n for n in p["notes"]), (len(p["shots"]), p["notes"])
    ms[2]["events"].append(ev(16.0, 9, "marked by hand"))   # you always have the last word
    assert "c2" in [s["media"] for s in planner.build(ms, S["music"], templates.resolve("kill_impact"), 30)["shots"]]
    # an inventory that opens 0.1 s after the kill hides it: left out while three good kills remain, never when you marked it
    clean = [{**ms[3], "id": f"g{n}", "name": f"g{n}", "path": f"g{n}", "inventory": []} for n in range(3)]
    hidden = {**ms[3], "id": "h", "name": "h", "path": "h", "inventory": [[14.1, 14.9]], "events": copy.deepcopy(ms[3]["events"])}
    look = templates.resolve("kill_impact")
    used = lambda pack: (lambda p: ({s["media"] for s in p["shots"]}, p["notes"]))(planner.build(copy.deepcopy(pack), S["music"], look, 30))
    ids, notes = used(clean + [hidden])
    assert ids == {"g0", "g1", "g2"} and any("on top of the kill" in n and "h" in n for n in notes), (ids, notes)
    late = {**hidden, "inventory": [[14.28, 14.9]]}         # opens a moment later: cut away in time, so the kill stays
    p = planner.build(copy.deepcopy(clean + [late]), S["music"], look, 30)
    assert "h" in [s["media"] for s in p["shots"]], "a kill was left out although its inventory never shows"
    assert {c["name"]: c["ok"] for c in planner.inspect(p, clean + [late], S["music"], look)}["No inventory"], "the inventory is visible"
    assert "h" in used(clean[:2] + [hidden])[0], "a covered kill was dropped although too few others remain"
    hidden["events"].append(ev(14.0, 9, "marked by hand"))
    assert "h" in used(clean + [hidden])[0], "a kill you marked was left out"


def test_clean_combo_leaves_the_combo_alone():
    """Hard cuts, real speed, and exactly one dark blink and one knock on kills. Nothing anywhere else."""
    ms = killers()
    for m in ms:
        m["events"][1]["chain"] = 7                         # a long chain without a kill is part of the combo, not a kill
    for seed in (1, 2, 3):
        p = planner.build(ms, S["music"], templates.resolve("clean_combo"), 24, seed=seed)
        assert {s["trans"]["kind"] for s in p["shots"]} == {"cut"}
        staged = 0
        for s in p["shots"]:
            kills = [h["t"] for h in s["impacts"] if "kill" in h["type"]]
            assert not s.get("rate"), "slow motion"
            for c in s["cues"]:
                assert c["fx"] in ("blackout", "kick") and any(abs(c["t"] - t) < 1e-3 for t in kills), c
                if c["fx"] == "blackout":
                    assert not any(c["t"] - c["len"] < h["t"] < c["t"] - 1e-3 for h in s["impacts"]), "dark during the combo"
            n = [c["fx"] for c in s["cues"]]
            assert n.count("kick") <= len(kills) and n.count("blackout") <= n.count("kick"), n
            staged += bool(n)
        assert staged >= 0.6 * len(p["shots"]), (staged, len(p["shots"]))


def test_critic_finds_faults():
    """A gap, a strobe and missing sound are found, and a normal edit is left alone."""
    from montage import critic
    rng = np.random.default_rng(2)
    world = cv2.resize(rng.integers(20, 210, (60, 400, 3)).astype(np.uint8), (1600, 240), interpolation=cv2.INTER_LINEAR)
    def edit(kind):
        eye = critic.Eye()
        for i in range(1200):
            t, x = i / 60, int(700 + 500 * np.sin(i / 50)) + 97 * (i // 240)
            f = np.roll(world[60:150, x % 1400:x % 1400 + 160], 60 * (i // 240), 2)
            f = f // (1 + (i // 240) % 2)
            f = np.ascontiguousarray(f)
            if kind == "gap" and 8 < t < 9.4:
                f = np.zeros_like(f)
            if kind == "strobe" and 8 < t < 11 and t % 0.2 < 0.05:
                f = np.full_like(f, 250)
            eye.see(t, f)
        return eye.table()
    loud = np.full(400, 0.2)
    assert critic.judge(edit("clean"), np.zeros(0), loud) == []
    assert "black gap" in [x["fault"] for x in critic.judge(edit("gap"), np.zeros(0), loud)]
    assert "strobe" in [x["fault"] for x in critic.judge(edit("strobe"), np.zeros(0), loud)]
    loud[160:200] = 0
    assert [x["fault"] for x in critic.judge(edit("clean"), np.zeros(0), loud)] == ["no sound"]


def test_new_effects_and_your_choice():
    """Every added effect changes the picture, ends again, and can be chosen for one kill by hand."""
    from montage import director, effects, fx, templates
    w, h = 320, 180
    rng = np.random.default_rng(3)
    img = cv2.resize(rng.integers(20, 200, (18, 32, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    img[60:90, 140:180] = 240
    st = director.ready(templates.at(templates.resolve("zayyloll"), 0))
    lv, p = [5, 235, 100, 80], effects.Painter((w, h), (w, h), "crop")
    tb = effects.grade_tables(lv, st)
    def shot(cues, t=0.0):
        return {"start": t - 2, "end": t + 3, "main": t, "trans": {"kind": "cut", "power": 0}, "ov": {}, "impacts": [{"t": t, "type": "kill"}], "cues": cues}
    nxt = {"trans": {"kind": "cut", "power": 0}}
    draw = lambda cues, t: p.draw(img.copy(), effects.frame_state(t, shot(cues), nxt, st), st, tb, 1, lv).astype(int)
    plain = draw([], 0.05)
    for name in ("smash", "flip", "bulge", "swing", "rays", "aura", "sheen", "mosaic", "heat", "mirror", "vortex", "tile", "shatter", "bolt", "glint", "vhs", "solar"):
        n = fx.KNOWN[name]["seconds"]
        c = [{"fx": name, "t": 0.0, "p": 1.0, "len": n, "v": 0, "sign": 1, "idea": "x"}]
        most = max(np.abs(draw(c, n * k) - plain).mean() for k in (0.1, 0.3, 0.5))
        assert most > 1.0, f"{name} cannot be seen: {most:.2f}"
        if name in ("rays", "aura", "sheen", "glint"):    # white light lights all colours, not only blue
            more = np.maximum(draw(c, n * 0.3) - plain, 0).reshape(-1, 3).mean(0)
            assert more.min() > 0.3 * more.max(), f"{name} has a colour cast: {more}"
        assert np.abs(draw(c, 2.4) - plain).mean() < 1.5, f"{name} never ends"
        assert np.abs(draw(c, -0.5) - plain).mean() < 0.01, f"{name} starts before the hit"
        assert any(name in names for names in fx.KINDS.values()), f"{name} has no switch"
    card = [{"fx": "card", "t": 0.0, "p": 1.0, "len": 2.0, "v": 0, "sign": 1, "idea": "pulse"}]
    small, full = draw(card, -1.0), draw(card, 0.05)
    assert small[:10].mean() < 2 and small[80:100, 140:180].mean() > 30, "the card is not a picture on black"
    assert np.abs(full - plain).mean() < 0.01, "the card covers the hit"
    for way in ("push left", "push right", "push up", "push down", "circle", "clock", "blocks", "blinds", "flip3d"):
        a, b = np.full((h, w, 3), 40, np.uint8), np.full((h, w, 3), 200, np.uint8)
        v = [effects.reveal(a, b, way, u).mean() for u in (0.02, 0.5, 0.98)]
        assert v[0] < 60 and v[2] > 180 and (v[0] < v[1] < v[2] or way == "flip3d"), (way, v)
    assert all(k in fx.IDEAS for k in fx.PICKS)
    m = {"id": "m", "events": [], "grid_fps": 60, "width": w, "height": h, "levels": lv}
    for pick in [*fx.PICKS, "none"]:                        # what was chosen stands, whatever the style thinks
        s = {**shot([{"fx": "flash", "t": 5.0, "p": 1.0, "len": 0.1, "v": 0, "idea": "light"}], 5.0), "media": "m", "ov": {"effect": pick}}
        x = {"shot": 0, "n": 0, "t": 5.0, "src": 5.0, "kind": "kill", "w": 1, "grade": 2, "drum": "kick", "section": "drop", "seen": True, "x": 0.5, "y": 0.42, "cam": (0, 0), "bright": 90, "burst": 0,
             "since": 2.0, "open": 2.0, "after": 2.0, "chain": 1, "pop": False, "turn": 0, "target": 1.0, "key": "k", "calm": False, "follow": False}
        director.yours([s], [m], [st], [x], 1)
        names = {c["fx"] for c in s["cues"]}
        assert (names == set()) if pick == "none" else names and names <= {f for f, _, _ in fx.IDEAS[pick][1]}, (pick, names)


def test_zayyloll():
    """Dark, then bright, blurred and close on the kill; back to normal soon. At most three flashes a second. Luma dissolve and fade-in work."""
    ms, kinds = killers(), set()
    for seed in (1, 2, 3, 4):
        st = templates.resolve("zayyloll"); p = planner.build(ms, S["music"], st, 30, seed=seed); kinds |= {s["trans"]["kind"].split()[0] for s in p["shots"]}
        assert kinds <= {"cut", "luma", "push", "whip", "zoom", "dip"}, kinds
        hits = [c["t"] for s in p["shots"] for c in s["cues"] if c["fx"] == "flicker"]; landed = [h["t"] for s in p["shots"] for h in s["impacts"]]
        assert len(hits) >= 0.6 * len(p["shots"]) and all(min(abs(t - k) for k in landed) < 1e-3 for t in hits)
        assert all(b - a >= 1.0 for a, b in zip(hits, hits[1:])), hits
        assert sum(c["fx"] == "leak" for s in p["shots"] for c in s["cues"]) <= 2
    assert "luma" in kinds
    st = templates.at(st, 0); g = np.full((180, 320, 3), 90, np.uint8); cv2.rectangle(g, (100, 40), (200, 140), (30, 60, 160), -1); lv = [0, 255, 90, 60]
    q = effects.Painter((320, 180), (320, 180), "crop"); tb = effects.grade_tables(lv, st)
    light = [float(q.draw(g.copy(), effects.frame_state(t, staged("zayy_hit"), None, st), st, tb, 1, lv).mean()) for t in (-.5, -.012, 0, .0525, .105, .5)]
    assert light[1] < 0.5 * light[0] and light[2] > 1.5 * light[0] and light[3] < light[2] and light[4] > light[3] and abs(light[5] - light[0]) < 4, light
    old, new = np.zeros((90, 160, 3), np.uint8), np.full((90, 160, 3), 100, np.uint8); old[:, 80:] = 230
    assert (effects.reveal(old, new, "luma", 0) == old).all() and (effects.reveal(old, new, "luma", 1) == new).all()
    half = effects.reveal(old, new, "luma", .5); assert half[45, 20, 0] > 90 and half[45, 140, 0] > 200
    first = {**staged("zayy_hit"), "start": -2.0, "trans": {"kind": "cut", "power": 0, "why": "opening"}}
    assert effects.frame_state(-2.0, first, None, st)["black"] > .95 and effects.frame_state(-1.2, first, None, st)["black"] < .01


def test_flashes_are_counted_right():
    """The same flicker counts the same at every frame rate; slow changes are no flash."""
    for fps in (30, 60, 120):
        t = np.arange(0, 2, 1 / fps); wave = lambda n: 90 + 60 * np.clip(-np.cos(2 * np.pi * n * t) * 3, -1, 1)
        assert [len(render.flashes(wave(n), fps)) for n in (2, 4)] == [4, 8], (fps, [len(render.flashes(wave(n), fps)) for n in (2, 4)])
        assert len(render.flashes(60 + 60 * t, fps)) == 0


def test_sidebar_width_is_kept():
    """The width you drag is saved, stays inside its limits, and goes back to normal with 0."""
    from montage import project
    home, old = D / "sidehome", project.HOME
    try:
        shutil.rmtree(home, ignore_errors=True); project.HOME = home; home.mkdir(parents=True)
        P = project.Project(); assert P.side() == 0
        P.side(455.4); assert P.side() == 455 and project.Project().side() == 455
        P.side(5); assert P.side() == 1, "closed"
        P.side(100); low = P.side(); P.side(9999); assert 120 <= low <= 200 and 455 < P.side() <= 1200
        P.look({"size": 9, "rail": 0.1, "clips": "x"}); v = project.Project().look(); assert (v["size"], v["rail"], v["clips"]) == (1.5, 0.6, 1), v
        P.side(0); assert project.Project().side() == 0
    finally:
        project.HOME = old


def test_style_lends_its_motion_blur():
    """Picking Clean Combo moves the blur slider where you can see it. Leaving puts it back, your own value stays."""
    from montage import project
    new = lambda blur=0: {"style": "clean_combo", "sliders": {**templates.SLIDERS, "blur": blur}}
    s = new(); project.lend(s); assert s["sliders"]["blur"] == 0.8
    project.lend(s); assert s["sliders"]["blur"] == 0.8
    s["style"] = "cinematic"; project.lend(s); assert s["sliders"]["blur"] == 0 and not s["lent"]
    s = new(); project.lend(s); s["sliders"]["blur"] = 0.3; s["style"] = "cinematic"; project.lend(s); assert s["sliders"]["blur"] == 0.3
    s = new(0.5); project.lend(s); assert s["sliders"]["blur"] == 0.5


def test_light_and_menus_around_a_hit():
    """Brightness is measured at the hit, not once per recording. A menu counts for as long as it is open. Darkness never covers a combo."""
    from montage import director, moments
    lum = [20] * 300 + [180] * 300; lum[120:126] = [90] * 6; lum[200:215] = [-1] * 15
    m = {"levels": [0, 255, 100, 80], "lum": lum, "motion_dt": 1 / 60, "inventory": [[2.88, 3.04]]}
    base, burst, ok = moments.around(m, 2.0); assert ok and base == 20 and burst > 40
    assert moments.around(m, 8.0)[:2] == (180.0, 0.0) and moments.around(m, 200 / 60 + .2) == (100, 0.0, False)
    assert moments.around({"levels": [0, 255, 100, 80]}, 2) == (100, 0.0, False)
    assert moments.menu(m, 2.95, 3.7) and not moments.menu(m, 3.05, 3.7) and moments.menu(m, 2.0, 2.9)
    for name in ("ref_blackout", "cinematic", "ref_outline", "year_two", "ht2_focus", "clean_combo", "zayyloll", "crystal_noir"):
        for s in planner.build(killers(), S["music"], templates.resolve(name), 24)["shots"]:
            for c in s["cues"]:
                if c["fx"] in director.HIDES:
                    assert not any(c["t"] - c["len"] < h["t"] < c["t"] - 1e-3 for h in s["impacts"]), (name, c)
    for name in templates.load()[0]:                        # nor does anything that hides the picture last into the next hit
        for s in planner.build(killers(), S["music"], templates.resolve(name), 24)["shots"]:
            hits = [h["t"] for h in s["impacts"]]
            assert not [c for c in s["cues"] if c["fx"] in director.COVERS and any(c["t"] + 0.02 < h < c["t"] + c["len"] for h in hits)], name
            assert s["trans"]["kind"] == "cut" or hits[0] - s["start"] >= 0.17, (name, s["trans"], hits[0] - s["start"])
    light = lambda ms: sum(c["p"] for n in ("dreamwave", "ref_pink", "kill_impact") for s in planner.build(ms, S["music"], templates.resolve(n), 24)["shots"] for c in s["cues"] if fx.FAMILY[c["fx"]] in ("light", "glow"))
    dark, loud = killers(), killers()
    for q in dark: q["lum"] = [60] * 540
    for q in loud:
        q["lum"] = [60] * 540
        for e in q["events"]:
            k = int(round(e["t"] * 20)); q["lum"][k:k + 2] = [130] * 2
    for q in dark + loud: q["motion_dt"] = .05
    fine = [{**q, "lum": list(np.repeat(q["lum"][:200], 3)), "motion_dt": 1 / 60} for q in loud]; calm = [{**q, "lum": [60] * 600, "motion_dt": 1 / 60} for q in dark]
    for q in fine + calm: q["dx"], q["dy"] = [0] * 600, [0] * 600
    assert light(fine) < 0.7 * light(calm), (light(fine), light(calm))


def test_only_shown_pictures_are_unpacked():
    """A shot with slow motion reads only the recorded pictures it shows, and they are the right ones."""
    idx = list(range(0, 400, 4)) + [401, 403, 404, 406] + list(range(407, 440))
    runs = render.runs_of(idx); got = [x for a, b, s in runs for x in range(a, b + 1, s)]
    assert set(idx) <= set(got) and got == sorted(set(got)) and len(got) < len(idx) + 12, (runs, len(got))
    assert render.runs_of([5]) == [[5, 5, 1]]
    coded(D / "runs.mp4"); m = media.probe(D / "runs.mp4")
    every = [int(f.sum()) for f in media.frames(m, 0.5, 2.0)]
    some = [int(f.sum()) for f in media.frames(m, 0.5, 2.0, runs=[[0, 100, 4], [110, 130, 1]])]
    assert some == [every[i] for i in [*range(0, 101, 4), *range(110, 131)]], (len(some), len(every))


def test_blur_does_not_flicker():
    """A 60 fps recording in a 120 fps video shows every picture twice. Both must be blurred alike, and a still picture gets sharp again."""
    from montage import blur
    rng = np.random.default_rng(3); wide = cv2.resize(rng.integers(0, 255, (60, 200, 3), np.uint8), (2400, 720), interpolation=cv2.INTER_CUBIC)
    pics = [wide[:, 30 * (k // 2):30 * (k // 2) + 1280] for k in range(40)]
    sharp = lambda x: float(np.abs(cv2.Laplacian(x[:600], cv2.CV_32F)).mean())
    for spec in (None, blur.STYLES["allyly"]["spec"]):
        s = render.shutter_for({"blur": 0.8, "blur_spec": spec}, 120, 60)
        tone = getattr(s, "tone", lambda x: x)                 # a style may add contrast, that is not sharpness
        left = [sharp(s.step(f)) / sharp(tone(f)) for f in pics]
        assert max(left[8:]) < 0.97 and np.abs(np.diff(left[8:])).max() < 0.08, (spec, [round(x, 2) for x in left])
        end = [sharp(s.step(pics[-1])) / sharp(tone(pics[-1])) for _ in range(12)]
        assert end[-1] > 0.97, end


def test_auto_leaves_most_of_the_fight_clean():
    """Auto says less than a style you pick: one clear thing per kill, a combination only on the best one, nothing between hits."""
    from montage import approach, director
    auto = {"spare": True, "approach": "aggressive"}
    for way in approach.ALL:
        a, b = director.philosophy({**auto, "approach": way}), director.philosophy({"approach": way})
        assert a["density"] <= min(1, 1.1 * b["density"]) + 1e-9 and a["small"] <= 0.2 * b["small"] + 1e-9 and a["pulse"] == 0 and b is approach.ALL[way]
    cues = [{"fx": f} for f in ("dim", "kick", "crush", "drift")]
    assert [c["fx"] for c in director.spare(cues, "major")] == ["kick"] and len(director.spare(cues, "hero")) == 3
    assert director.spare([{"fx": "drift"}], "major") and not director.spare([], "major")
    assert templates.resolve("auto")["parts"][0]["main"]["spare"] and not templates.resolve("kill_impact")["parts"][0]["main"]["spare"]


def test_ratings_teach_the_next_edit():
    """Ratings become conclusions, every conclusion can be taken back, and without the demo nothing changes."""
    from montage import taste, approach
    seen = {"way": "stage", "fx": ["wave", "echo"], "join": "whip"}
    n = taste.note([], "1:a", False, ["many", "wrong", "before", "slower", "nonsense"], seen)
    n = taste.note(n, "1:b", False, ["many", "wrong", "join", "after"], seen); n = taste.note(n, "1:c", True, ["many"], {"way": "stage", "fx": ["kick"], "join": "cut"})
    t = taste.learn(n)
    assert t["fx"]["wave"] < taste.NEVER and t["fx"]["kick"] > 1 and t["amount"] < 0.6 and t["before"] == 0.5 and t["after"] == 0.35 and t["slow"] > 1 and t["join"]["whip"] < 1, t
    assert len(taste.note(n, "1:a", True, [], seen)) == 3 and len(taste.note(n, "1:a", None, [], seen)) == 2      # changed your mind
    assert "wave" not in taste.learn(n, {"fx:wave": time.time() + 1})["fx"] and "echo" in taste.learn(n, {"fx:wave": time.time() + 1})["fx"]
    plain = templates.resolve("kill_impact")["parts"][0]["main"]
    try:
        taste.NOW = t; v = templates.resolve("kill_impact")["parts"][0]["main"]
        assert {"wave", "echo"} <= set(v["off"]) and v["spare"] and v["ask"][0] == plain["ask"][0] + 0.5 and v["velocity"] > plain["velocity"]
        taste.NOW = taste.learn(taste.note([], "1:edit", False, [], {"whole": True, "way": "aggressive", "fx": [], "join": "cut"}))
        bad = approach.pick("minecraft", 0.8, ["drop"], 0.1)
    finally:
        taste.NOW = {}
    assert approach.pick("minecraft", 0.8, ["drop"], 0.1).index("aggressive") < bad.index("aggressive") and templates.resolve("kill_impact")["parts"][0]["main"] == plain


def test_my_edits():
    """Finished videos are listed newest first; nothing outside that list can be opened."""
    from montage import project
    home, old = D / "edithome", project.HOME
    try:
        shutil.rmtree(home, ignore_errors=True); project.HOME = home; (home / "exports").mkdir(parents=True)
        P = project.Project(); assert P.edits() == []
        for k, n in enumerate(("Old one", "New one")):
            f = home / "exports" / f"{n}.mp4"; media.run([media.tool("ffmpeg"), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=1:s=320x180:r=30", str(f)]); os.utime(f, (1e9 + k, 1e9 + k))
        (home / "exports" / "notes.txt").write_text("x"); (home / "exports" / "x.part.mp4").write_text("x")
        assert [e["name"] for e in P.edits()] == ["New one", "Old one"]
        assert P.edit_thumb(P.edits()[0]["path"]).stat().st_size > 500                # shorter than four seconds as well
        for bad in (str(home / "exports" / "notes.txt"), str(D / "slow.mp4"), ""):
            try:
                P.edit_file(bad); raise AssertionError(bad)
            except ValueError:
                pass
    finally:
        project.HOME = old


def test_look_is_kept_and_checked():
    """Colours and tips are saved for the program; anything that is not a colour is left out."""
    import json
    from montage import project, window
    p = project.Project.__new__(project.Project); p.prefs = {}
    got = p.look({"accent": "#12ab34", "base": "</script>", "mark": "#FFFFFF", "tips": False, "size": 9, "rail": "big", "clips": 0.1, "mine": [["#000000", "#111111", "#222222"], ["x", "y", "z"], 5]})
    assert got == {"accent": "#12ab34", "tips": False, "size": 1.5, "rail": 1, "clips": 0.5, "mine": [["#000000", "#111111", "#222222"]]}, got
    assert p.look() == got and project.Project.look(type("X", (), {"prefs": json.loads((project.HOME / "prefs.json").read_text("utf8"))})()) == got
    assert window.bar("#1b1630") == 0x3C2227 and window.bar(None) == window.BAR and window.bar("#ffffff") == 0xFFFFFF


def test_songs_folder():
    """Songs in the folder and songs used before can be picked. Files that are gone, and anything not listed, cannot."""
    from montage import project
    home, old = D / "songhome", project.HOME
    try:
        shutil.rmtree(home, ignore_errors=True); project.HOME = home; (home / "songs").mkdir(parents=True)
        P = project.Project(); P.analyse = lambda *a: None
        a, b = home / "songs" / "Zebra.wav", home / "elsewhere.wav"
        for f in (a, b):
            media.run([media.tool("ffmpeg"), "-y", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(f)])
        (home / "songs" / "notes.txt").write_text("x")
        assert [s["name"] for s in P.songs()] == ["Zebra"] and not P.songs()[0]["now"]
        P.add([str(b)], "music"); assert [(s["name"], s["now"]) for s in P.songs()] == [("elsewhere", True), ("Zebra", False)]
        P.use_song(P.songs()[1]["path"]); assert P.data["music"]["name"].startswith("Zebra") and P.songs()[1]["now"]
        b.unlink(); assert len(P.songs()) == 1
        for bad in (str(b), str(home / "songs" / "notes.txt")):
            try:
                P.use_song(bad); raise AssertionError("took " + bad)
            except ValueError:
                pass
    finally:
        project.HOME = old


def test_motion_blur_is_your_choice():
    """Off by default in every style. Pasted settings of the blur program work, nonsense is refused, hits stay on their frame."""
    from montage import blur
    for n in templates.load()[0]:
        assert all(p["main"]["blur"] == 0 for p in templates.resolve(n)["parts"]), (n, "a style blurs without being asked")
    assert render.shutter_for(templates.at(templates.resolve("ref_one_take"), 0), 60, 60) is None
    text = "[blur v2.45]\n- blur\nblur: true\nblur amount: 1.15\nblur output fps: 60\nblur weighting: gaussian\nblur gamma: 1\n- filters\nfilters: true\nbrightness: 1.01\nsaturation: 1\ncontrast: 1.08\n" \
           "- advanced blur\nblur weighting gaussian std dev: 1\nblur weighting gaussian mean: 2\nblur weighting gaussian bound: [0,2]\nrife model: rife-v4.26_ensembleFalse"
    assert blur.parse(text) == blur.STYLES["allyly"]["spec"], blur.parse(text)
    for bad in ("hello", "blur amount: much", "blur amount: 0", text.replace("blur: true", "blur: false"), text.replace(": gaussian\n", ": magic\n"), text.replace("[0,2]", "[0]")):
        try:
            blur.parse(bad)
            raise AssertionError(("accepted", bad[:40]))
        except ValueError as e:
            assert len(str(e)) > 20
    for kind in blur.KINDS + ([1, 2, 3],):
        w = blur.curve({**blur.PLAIN, "weighting": kind}, 48)
        assert len(w) == 48 and abs(w.sum() - 1) < 1e-9 and w.min() >= 0, kind
    w = blur.curve(blur.STYLES["allyly"]["spec"], 48)
    assert (np.diff(w) > 0).all(), "the newest moment has to count most"
    base = cv2.GaussianBlur(cv2.resize(np.random.default_rng(4).integers(0, 255, (68, 130, 3), np.uint8), (2080, 1088), interpolation=cv2.INTER_CUBIC), (0, 0), 1.2)
    a, b = base[:1080, 0:1920].copy(), base[:1080, 40:1960].copy()                       # the camera turns: everything moves 40 pixels to the left
    for card in (True, False):
        gpu.ON = card
        for name, x in blur.STYLES.items():
            s = render.shutter_for({"blur": 1.0, "blur_spec": x["spec"]}, 60, 60)
            first, out = s.step(a.copy()), s.step(b.copy())
            assert out.shape == b.shape and out.dtype == np.uint8
            detail = lambda p: np.abs(np.diff(p[200:800, 300:1600].astype(int), axis=1)).mean()
            assert detail(out) < 0.8 * detail(first), (name, card, "no blur", detail(out), detail(first))
            still = [s.step(b.copy()) for _ in range(12)][-1]                          # a few pictures later, so that a repeated one does not flicker
            assert detail(still) > 0.95 * detail(first), (name, card, "blur although nothing moves")
    gpu.ON = True


def test_saturation_stays_normal():
    """100% in every style unless you change it, and the slider works, with colour grading at 0 as well."""
    ms, img = killers(), np.full((180, 320, 3), (60, 90, 170), np.uint8)
    for n in templates.load()[0]:
        assert all(p["main"]["sat"] == 1 for p in templates.resolve(n)["parts"]), n
    p = planner.build(ms, S["music"], templates.resolve("ref_neon"), 24)
    assert all(render.graded(templates.at(templates.resolve("ref_neon"), 0), s)["sat"] == 1 for s in p["shots"]), "loud parts still change it"
    pt, shot = effects.Painter((320, 180), (320, 180), "crop"), {**p["shots"][0], "cues": []}

    def colour(sat, grading):
        v = templates.at(templates.resolve("impact", {"saturation": sat, "grading": grading, "effects": 0, "shake": 0}), 0)
        out = pt.draw(img.copy(), effects.frame_state(shot["start"] + .5, shot, {"trans": {"kind": "cut", "power": 0}}, v), v, effects.grade_tables([5, 235, 100, 80], v), 0, [5, 235, 100, 80])
        return float(np.ptp(out[80:100, 150:170].astype(int), axis=2).mean())
    assert abs(colour(1, 0) - 110) < 1.5, "the recording's own colours changed"
    for g in (0, .8):
        assert colour(0, g) < 3 and colour(.5, g) < .6 * colour(1, g) and colour(1.5, g) > 1.2 * colour(1, g), g


def test_colours_are_as_strong_as_recorded():
    """Contrast and tint of a style change the light, never how strong a colour is. Measured on colourful pictures in every style."""
    rng = np.random.default_rng(5)
    img = cv2.resize(rng.integers(30, 225, (18, 32, 3), np.uint8), (320, 180), interpolation=cv2.INTER_CUBIC)

    def strong(x):
        c = cv2.cvtColor(x, cv2.COLOR_BGR2YCrCb).astype(float)
        return float(np.hypot(c[..., 1] - 128, c[..., 2] - 128).mean())
    pt = effects.Painter((320, 180), (320, 180), "crop")
    for n in templates.load()[0]:
        v = templates.at(templates.resolve(n), 0)
        for levels in ([5, 235, 100, 80], [2, 160, 50, 60], [20, 250, 165, 80]):
            k = strong(pt.colour(img.copy(), {**v, "sharpen": 0}, effects.grade_tables(levels, v))) / strong(img)
            assert .97 < k < 1.03 or v["look"] != "none", (n, levels, k)
        more = templates.at(templates.resolve(n, {"saturation": 1.1}), 0)
        k = strong(pt.colour(img.copy(), {**more, "sharpen": 0, "look": "none"}, effects.grade_tables(levels, more))) / strong(pt.colour(img.copy(), {**v, "sharpen": 0, "look": "none"}, effects.grade_tables(levels, v)))
        assert 1.04 < k < 1.12, (n, "+10%", k)


def test_automatic_does_not_repeat_itself():
    """Six automatic edits of the same clips: another way of editing every time, and hardly an idea of the edit before."""
    from montage import auto
    ms, recent, ways = killers(), [], []
    st = {**Project().data["settings"], "length": 24}
    old, auto.BUDGET = auto.BUDGET, 3
    try:
        for seed in range(1, 7):
            p, made = auto.choose(copy.deepcopy(ms), S["music"], {**st, "seed": seed}, "minecraft", avoid={"recent": recent[:6]} if recent else None)
            e = {"way": made["parts"][0]["values"]["approach"], "ideas": sorted(set(p["ideas"].values())), "effects": sorted({c["fx"] for s in p["shots"] for c in s["cues"]})}
            assert e["way"] not in ways[-3:], (ways, e["way"])
            if recent and e["ideas"]:
                both = set(e["ideas"]) & set(recent[0]["ideas"])
                assert len(both) <= max(1, .35 * len(e["ideas"])), (both, e["ideas"])
            ways.append(e["way"]); recent.insert(0, e)
    finally:
        auto.BUDGET = old
    q = Project(); q.open()
    q.data.update(media=copy.deepcopy(ms), music=copy.deepcopy(S["music"]))
    q.settings({"music_start": 6.0, "style": "kill_impact"})
    q.generate(); assert not wait(q)["error"], q.job
    assert abs(q.data["plan"]["music_start"] - 6) < 1.1, "the edit starts somewhere else in the song"
    q.settings({"music_start": None}); assert q.data["settings"]["music_start"] is None and q.data["stale"]
    q.open()


def test_graphics_card_paints_the_same():
    """The card and the processor give the same picture. Without a usable card everything still works."""
    img = cv2.GaussianBlur(np.random.default_rng(2).integers(0, 255, (1080, 1920, 3), np.uint8), (0, 0), 1.5)
    if not gpu.ready():
        assert gpu.warp(img, np.float32([[1, 0, 0], [0, 1, 0]]), (1920, 1080), cv2.INTER_CUBIC) is None
        return
    for k, x, rot in ((1.02, 0, 0), (1.3, 90, 2), (1.0, 300, 0)):
        m = cv2.getRotationMatrix2D((960, 540), rot, k); m[0, 2] += x
        for how in (cv2.INTER_CUBIC, cv2.INTER_LINEAR):
            a, b = gpu.warp(img, np.float32(m), (1920, 1080), how), cv2.warpAffine(img, np.float32(m), (1920, 1080), flags=how, borderMode=cv2.BORDER_REFLECT_101)
            assert a is not None and cv2.absdiff(a.get(), b).max() <= 2, (k, x, rot, how)


def test_zooms_are_rare():
    """A clip without an effect is not zoomed at all, and at most about a third of the clips zoom, never two in a row."""
    ms = killers(9)
    for name in ("impact", "kill_impact", "combo_rush", "ref_blackout", "ref_quick_cuts", "smooth_flow", "cinematic"):
        look = templates.resolve(name); p = planner.build(ms, S["music"], look, 40); n = len(p["shots"])
        def closest(i, s):                                  # what is seen, not what it is called: the picture itself, without the transitions
            v = templates.at(look, (s["start"] - p["music_start"]) / p["length"], i)
            return max(effects.moment(t, {**s, "trans": {"kind": "cut", "power": 0}}, {"trans": {"kind": "cut", "power": 0}}, v)["scale"] for t in np.arange(s["start"], s["end"], .03))
        with_cue = [i for i, s in enumerate(p["shots"]) if s["cues"] and closest(i, s) > 1.1]
        assert len(with_cue) <= -(-n // 3) + 1, (name, "too many zooms", with_cue, n)
        for i, s in enumerate(p["shots"]):
            v, nxt = templates.at(look, (s["start"] - p["music_start"]) / p["length"], i), p["shots"][i + 1] if i + 1 < n else None
            if s["cues"] or s["trans"]["kind"] != "cut" or nxt and nxt["trans"]["kind"] != "cut" or v["shake_shape"] == "sway":
                continue
            most = max(effects.moment(t, s, nxt, v)["scale"] for t in np.arange(s["start"], s["end"], .05))
            assert most < 1.06, (name, i, "zooms without a reason", most)


def test_every_kill_is_shown():
    """Five clips with a longer, showier fight before the kill: all five kills, whole, on strong beats, in every template."""
    def ev(t, chain, k, kind="crystal"):
        return {"t": t, "type": kind, "strength": 1.2 if "kill" in kind else .65 + .08 * chain, "conf": 1, "on": True, "id": k, "chain": chain}
    ms = []
    for n, kill in enumerate((11.1, 1.7, 16.9, 4.4, 4.3)):
        showy = [ev(.4 + .3 * j, j + 1, j) for j in range(5 if kill > 4 else 1)]
        combo = [ev(kill - .3, 1, 20), ev(kill, 2, 21, "double tap kill")] if n % 2 else [ev(kill, 1, 21, "kill")]
        ms.append({"id": f"k{n}", "name": f"k{n}", "path": f"k{n}", "duration": kill + 1.1, "fps": 30, "grid_fps": 60, "events": showy + combo,
                   "blocked": [], "inventory": [], "hidden": [], "uses": [], "sig": None, "dx": [0] * 400, "dy": [0] * 400, "motion_dt": .05, "detector": "crystal"})
    lib = [n for n, x in templates.load()[0].items() if x["category"] != "Valorant"]
    for name in lib:
        look = templates.resolve(name)
        p = planner.build(ms, S["music"], look, 30)
        kills = [(s, i) for s in p["shots"] for i in s["impacts"] if "kill" in i["type"]]
        assert len(kills) == 5, (name, len(kills), p["notes"])
        v = look["parts"][0]["main"]
        for s, i in kills:
            more = v["linger"] + v["fade_out"] - .3         # some styles hold the kill longer
            most, seen, lasts = 1.32 + v["linger"] + max(v["fade_out"], .5) if s is p["shots"][-1] else 1.22 + v["linger"], planner.src_end(s) - i["src"], s["end"] - i["t"]
            assert .42 <= lasts and seen <= most, (name, "recording shown after the kill", seen, most)
            assert lasts <= most + 1.05 * bool(s.get("rate")), (name, "too long after the kill", lasts, most)      # slow motion stretches it
            assert i["t"] - s["start"] >= .9 and abs(i["off_ms"]) < 20 and s["end"] - s["start"] < 4.5 + v["lead"] + more + .8 * (s is p["shots"][-1]) + 1.05 * bool(s.get("rate")), (name, s["start"], i)
        assert not [x for x in planner.inspect(p, ms, S["music"], look) if x["hard"] and not x["ok"]], name
    # Auto: the same promise, at least as good as every single style, and it reacts to the song
    from montage import auto
    st = {"length": 30, "seed": 1, "sliders": templates.SLIDERS}
    p, made = auto.choose(ms, S["music"], st, "minecraft")
    assert sum("kill" in i["type"] for s in p["shots"] for i in s["impacts"]) == 5 and len(made["why"]) == 4, made["why"]
    best = max(auto.judge(planner.build(ms, S["music"], templates.resolve(n), 30), ms, S["music"])[0] for n in ("kill_impact", "smooth_flow", "combo_rush"))
    assert auto.judge(p, ms, S["music"])[0] >= best - .25, (auto.judge(p, ms, S["music"]), best)
    calm = {**S["music"], "energy": [e * .15 for e in S["music"]["energy"]], "onsets": S["music"]["onsets"][::6], "bpm": 80, "drops": []}
    force = lambda mu: np.mean([auto.force(x["values"]) for x in auto.compose(templates.load()[0], "minecraft", mu, 0, 12, {"pace": 0, "listen": "song"}, "aggressive")[0]])
    assert force(S["music"]) > force(calm) + .1, (force(S["music"]), force(calm))


def test_everything_on_the_beat():
    """Every kill sits on a beat of the song, and so do the cuts."""
    ms, beats = killers(6), np.array([b["t"] for b in S["music"]["beats"]])
    off = lambda x: float(np.abs(beats - x).min())
    kills, cuts = [], []
    for name in [n for n, x in templates.load()[0].items() if x["category"] != "Valorant"]:
        p = planner.build(copy.deepcopy(ms), S["music"], templates.resolve(name), 30)
        kills += [(name, round(off(s["main"]), 3)) for s in p["shots"]]
        cuts += [(name, round(off(s["start"]), 3)) for s in p["shots"][1:]]
    late = [k for k in kills if k[1] > .045]
    assert len(late) <= .03 * len(kills), (len(late), len(kills), late[:8])
    loose = [c for c in cuts if c[1] > .045]
    assert len(loose) <= .1 * len(cuts), (len(loose), len(cuts), loose[:8])
    # The grid of a song has beats nobody plays. A kill goes on one only if no drum on a beat is within its reach
    m = copy.deepcopy(S["music"]); quiet = {round(b["t"], 3) for b in m["beats"][1::4]}
    m["onsets"] = [o for o in m["onsets"] if not any(abs(o["t"] - q) < .06 for q in quiet)]
    real, silent, asked = planner.options, [], [0]

    def watched(c, a, style, acc, *rest, **more):
        lo, hi, main = c["room"][0], c["need"][0], c["main"]["t"]
        there = [h for h in acc if a + main - hi <= h["t"] <= a + main - lo and h["beat"] and h["felt"]]
        for h, b in real(c, a, style, acc, *rest, **more):
            asked[0] += 1
            if there and not h["felt"]:
                silent.append((round(h["t"], 2), len(there)))
            yield h, b
    planner.options = watched
    try:
        for name in ("raw_sync", "kill_impact", "smooth_flow", "cinematic"):
            planner.build(copy.deepcopy(ms), m, templates.resolve(name), 30)
    finally:
        planner.options = real
    assert asked[0] > 100 and not silent, (asked, silent[:8])


def test_frame_rate_follows_the_recording():
    from montage.project import blank
    e = blank()["export"]
    assert e["fps"] == 0 and [render.settle(e, [{"fps": f}, {"fps": 30}])["fps"] for f in (240, 119.9, 60, 30)] == [120, 120, 60, 30]
    assert render.settle({"fps": 60}, [{"fps": 240}])["fps"] == 60


def test_the_editor_uses_what_it_knows():
    """knowledge/effects.json decides, a repetition is what looks the same, and there is one peak."""
    assert set(fx.KNOWN) == set(fx.FX) and all({"look", "push", "drums", "sections", "use", "avoid", "against"} <= set(e) for e in fx.KNOWN.values())
    parts = lambda w: fx.IDEAS[w][1]
    assert fx.alike(fx.look(parts("punch_in")), fx.look(parts("punch_stay"))) > .7 > .3 > fx.alike(fx.look(parts("punch_in")), fx.look(parts("silence")))
    ms, twins, pairs, shared = killers(9), 0, 0, []
    for name in ("kill_impact", "smooth_flow", "cinematic", "glitch", "combo_rush", "ref_blackout"):
        a, b = (planner.build(copy.deepcopy(ms), S["music"], templates.resolve(name), 40, seed) for seed in (1, 2))
        for p in (a, b):
            big = [x for x in review.groups(p["shots"]) if fx.IDEAS[x[1]][0] in ("hero", "major")]
            twins += sum(review.alike(x, y) > .8 for x, y in zip(big, big[1:])); pairs += len(big) - 1
        x, y = ({g[1] for g in review.groups(p["shots"])} for p in (a, b))
        shared.append(len(x & y) / max(len(x | y), 1))
    assert twins <= .1 * pairs and np.mean(shared) < .6, (twins, pairs, shared)
    # the file is not decoration: another entry in it is another edit
    look = templates.resolve("kill_impact"); before = planner.build(copy.deepcopy(ms), S["music"], look, 40)["ideas"]
    old = copy.deepcopy(fx.KNOWN)
    try:
        for e in fx.KNOWN.values():
            e["drums"] = {"kick": .1, "snare": .1} if e["family"] in ("shake", "graphic") else {}
        assert planner.build(copy.deepcopy(ms), S["music"], look, 40)["ideas"] != before
    finally:
        fx.KNOWN.clear(); fx.KNOWN.update(old)


def test_the_edit_ends_calmly():
    """The last kill can be looked at for a good second before the fade, if the recording goes on that long."""
    ms = killers(8)
    for m in ms:
        m["duration"] = max(e["t"] for e in m["events"]) + 2.4
    for name in templates.load()[0]:
        look = templates.resolve(name); p = planner.build(copy.deepcopy(ms), S["music"], look, 30); s = p["shots"][-1]
        if not any("kill" in i["type"] for i in s["impacts"]):
            continue
        kill, v = max(i["t"] for i in s["impacts"] if "kill" in i["type"]), templates.at(look, 1, len(p["shots"]) - 1)
        assert s["end"] - kill >= 1.6, (name, "cut off after the last kill", s["end"] - kill)
        assert effects.frame_state(kill + .9, s, None, v)["black"] == 0, (name, "fades out before the kill was seen")


def test_switches_and_strengths():
    """Everything in the Adjust tab does what it says, in every style, also with a different variation."""
    ms, lib = killers(8), [n for n, x in templates.load()[0].items() if x["category"] != "Valorant"]
    page = (Path(planner.__file__).parent / "web" / "index.html").read_text("utf8")
    for k in templates.SLIDERS:
        assert f'["{k}",' in page, (k, "cannot be reached in the app")
    assert set(fx.FX) == {f for names in fx.KINDS.values() for f in names}, "an effect without a switch"
    seen, joined = set(), set()

    def edit(name, seed=1, **k):
        look = templates.resolve(name, k); p = planner.build(copy.deepcopy(ms), S["music"], look, 30, seed)
        assert not [x for x in planner.inspect(p, ms, S["music"], look) if x["hard"] and not x["ok"]], (name, k)
        return p, look
    for n, name in enumerate(lib):
        p, look = edit(name, 1 + n % 2)
        seen |= {c["fx"] for s in p["shots"] for c in s["cues"]}; joined |= {s["trans"]["kind"].split()[0] for s in p["shots"]}
        kinds = list(fx.KINDS)[n % 2::2]                    # half of the effects and transitions off, the other half in the next style
        cuts = [c for c in templates.CUTS if c != "cut"][n % 2::2]
        p, look = edit(name, 1 + n % 2, **{f"fx_{k}": 0 for k in kinds}, **{f"tr_{c}": 0 for c in cuts}, fx_freeze=0)
        gone = {f for k in kinds for f in fx.KINDS[k]}
        assert not gone & {c["fx"] for s in p["shots"] for c in s["cues"]}, (name, "a switched off effect is used")
        assert not set(cuts) & {s["trans"]["kind"].split()[0] for s in p["shots"]}, (name, "a switched off transition is used")
        assert "freeze" not in [s.get("tempo") for s in p["shots"]], (name, "froze although it is off")
    assert len(seen) > 14 and len(joined) > 6, (seen, joined)
    p, look = edit("impact", **{f"fx_{k}": 0 for k in fx.KINDS})
    assert not any(s["cues"] for s in p["shots"]), "effects although all are off"
    assert {s["trans"]["kind"] for s in edit("smooth_flow", joins=0)[0]["shots"]} == {"cut"}
    count = lambda j: sum(s["trans"]["kind"] != "cut" for n in ("impact", "kill_impact", "combo_rush") for s in edit(n, joins=j)[0]["shots"])
    assert count(2) > count(.3), "the share of transitions does not change"
    power = lambda **k: sum(c["p"] for s in edit("impact", **k)[0]["shots"] for c in s["cues"] if c["fx"] in fx.ZOOMS)
    assert power(zoom=0) < .05 < power() < power(zoom=1.6), (power(zoom=0), power(), power(zoom=1.6))
    # seconds: longer before and after the kill, never faster than real time (checked in edit)
    size = lambda **k: np.mean([s["end"] - s["start"] for s in edit("combo_rush", **k)[0]["shots"]])
    assert size(before=1.2) > size() + .4 and size(after=1) > size() + .15, (size(before=1.2), size(after=1), size())
    ends = lambda **k: (lambda s: s["end"] - s["impacts"][-1]["t"])(edit("combo_rush", **k)[0]["shots"][-1])
    assert ends(fade=1) >= ends(), "the fade cut the ending short"
    # colours: neutral changes nothing, each one goes its way, and they work without the colours of the style
    img, lv = np.dstack([np.tile(np.linspace(20, 235, 320), (180, 1))] * 3).astype(np.uint8), [5, 235, 100, 80]

    def paint(**k):
        v = templates.at(templates.resolve("impact", {"grading": 0, "effects": 0, "shake": 0, **k}), 0)
        shot = {"start": 0., "end": 2., "ov": {}, "cues": [], "impacts": [], "trans": {"kind": "cut", "power": 0}}
        return effects.Painter((320, 180), (320, 180), "crop").draw(img.copy(), effects.frame_state(.5, shot, {"trans": {"kind": "cut", "power": 0}}, v), v, effects.grade_tables(lv, v), 0, lv).astype(int)
    plain = paint(vignette=0)
    assert np.abs(plain - img).max() <= 1, "neutral settings change the picture"
    assert paint(brightness=.5).mean() > plain.mean() + 8 and paint(brightness=-.5).mean() < plain.mean() - 8
    assert paint(contrast=.6).std() > plain.std() + 3 and paint(contrast=-.6).std() < plain.std() - 3
    warm, cold = paint(warmth=.6), paint(warmth=-.6)
    assert (warm[..., 2] - warm[..., 0]).mean() > 8 and (cold[..., 0] - cold[..., 2]).mean() > 8
    assert paint(vignette=1)[:12, :12].mean() < plain[:12, :12].mean() - 3 and paint(bars=1)[:10].max() < 5 and paint(grain=1)[90].std() != plain[90].std()


def test_settings_change_the_result():
    """Every slider has to do something real."""
    mus, look = S["music"], lambda **k: templates.resolve("impact", k)
    # one weak clip: a lone crystal next to clips with chains and kills
    weak = copy.deepcopy(S["media"][0])
    weak.update(id="weak", sig=None, events=[{"t": 3.0, "type": "crystal", "strength": .5, "conf": .6, "on": True, "id": 0, "chain": 1}])
    pack = S["media"] + [weak]
    ids = lambda k: {s["media"] for s in planner.build(pack, mus, look(pickiness=k), 40)["shots"]}
    assert "weak" in ids(0) and "weak" not in ids(.6), (ids(0), ids(.6))
    p = planner.build(S["media"], mus, look(), 14)
    loud = lambda **k: sound.mix(p, S["media"], mus, look(**k))
    assert np.abs(loud(music=0, sfx=0, game=1)).max() > .02, "game sound volume does nothing"
    assert np.abs(loud(music=0, sfx=0, game=0)).max() < 1e-6, "game sound is on by default"
    assert np.sqrt((loud(music=1.0) ** 2).mean()) > 1.3 * np.sqrt((loud(music=.4) ** 2).mean())
    assert np.abs(loud(music=0)).max() < 1e-6, "added sounds are on by default"
    assert np.abs(loud(music=0, sfx=1)).max() > .05, "the added effects slider does nothing"
    from montage.project import blank, upgrade
    old = blank(); old.pop("quiet"); old["settings"]["sliders"]["sfx"] = 1
    new = upgrade(copy.deepcopy(old)); assert new["settings"]["sliders"]["sfx"] == 0
    new["settings"]["sliders"]["sfx"] = .4; assert upgrade(new)["settings"]["sliders"]["sfx"] == .4, "your own setting was lost"
    st = lambda **k: templates.at(look(**k), 0)
    s, hit = p["shots"][0], p["shots"][0]["main"]
    load = lambda kinds, **k: sum(c["p"] for x in planner.build(S["media"], mus, look(**k), 14)["shots"] for c in x["cues"] if fx.FAMILY[c["fx"]] in kinds)
    assert load({"zoom", "light", "colour", "glow", "graphic"}, effects=1) > 1.5 * load({"zoom", "light", "colour", "glow", "graphic"}, effects=.3)
    assert load({"shake"}, shake=0) == 0
    slow = lambda v: [x for x in planner.build(S["media"], mus, templates.resolve("smooth_flow", {"slowmo": v}), 14)["shots"] if x.get("tempo")]
    assert slow(1.5) and not slow(0), "the slow motion slider does nothing"
    assert all(x["trans"]["kind"] == "cut" for x in planner.build(S["media"], mus, look(transitions=0), 14)["shots"])
    # a fast refill in the middle of a fight is worth more, a menu is worth less
    m = {"id": "r", "duration": 9, "events": [{"t": t, "type": "crystal", "strength": .7, "conf": .9, "on": True, "id": k, "chain": 1} for k, t in enumerate((3, 4.2))],
         "blocked": [], "inventory": [[3.3, 3.5]], "hidden": []}
    best = lambda uses: max(c["score"] for c in planner.plays([{**m, "uses": uses}], st()) if len(c["events"]) == 2)
    fast = best([{"t": 3.5, "type": "retotem", "took": .2}])
    slow = best([{"t": 3.5, "type": "retotem", "took": .6}])
    assert fast > slow > best([]), (fast, slow, best([]))


def test_cancel_leaves_nothing():
    stop = threading.Event()
    threading.Timer(1.5, stop.set).start()
    try:
        render.render(S["plan"], S["media"], S["music"], templates.resolve("vhs"), {**EXPORT, "height": 1080}, D / "stopped.mp4", stop)
        raise AssertionError("was not cancelled")
    except render.Cancelled:
        pass
    assert not list(D.glob("stopped*"))


def test_originals_are_protected():
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in S["paths"].values()]
    try:
        render.render(S["plan"], S["media"], S["music"], templates.resolve("impact"), EXPORT, S["paths"]["clip_a"])
        raise AssertionError("overwrote a recording")
    except media.MediaError:
        pass
    assert before == [(p.stat().st_size, p.stat().st_mtime_ns) for p in S["paths"].values()]


def wait(p):
    time.sleep(.2)
    quiet = 0
    while quiet < 3:
        quiet = 0 if p.job and p.job["running"] else quiet + 1
        time.sleep(.1)
    return p.job


def test_project():
    p = Project()
    p.add([S["paths"]["clip_a"], S["paths"]["clip_b"]])
    p.add([S["paths"]["clip_c"], D / "s128.wav"])           # added while the first analysis runs
    assert not wait(p)["error"], p.job
    assert all(m.get("events") for m in p.data["media"]) and p.data["music"]["bpm"], "something was left waiting"
    p.settings({"length": 14, "style": "impact", "sliders": {"shake": 0.5, "warmth": -9, "fx_zoom": 5}})
    assert p.data["settings"]["sliders"]["warmth"] == -1 and p.data["settings"]["sliders"]["fx_zoom"] == 1, "outside of its range"
    p.settings({"sliders": {"warmth": 0}})
    p.generate(); assert not wait(p)["error"], p.job
    p.settings({"sliders": {k: templates.SLIDERS[k] for k in templates.LENGTHS}}); assert not p.data["stale"], "a reset without a change asks for a new edit"
    p.settings({"sliders": {"before": .5}}); assert p.data["stale"]; p.settings({"sliders": {"before": 0}}); p.data["stale"] = False
    first = copy.deepcopy(p.data["plan"])
    p.shot(1, "set", values={"transition": "zoom", "effects": .5})
    assert p.data["plan"]["shots"][1]["trans"]["kind"] == "zoom"
    p.shot(1, "set", values={"nudge": 60})
    assert abs(p.data["plan"]["shots"][1]["src"] - first["shots"][1]["src"] - .06) < 1e-6, "nudge must move the footage, not the speed"
    p.history(True); p.history(True); assert p.data["plan"] == first
    for kind in ("freeze", "settle", "real"):               # what you choose is what you get, or you are told why not
        try:
            p.shot(1, "set", values={"tempo": kind})
        except ValueError as e:
            assert kind == "real" and "real speed" in str(e), e
        else:
            assert p.data["plan"]["shots"][1].get("tempo") == (None if kind == "real" else kind), (kind, p.data["plan"]["shots"][1].get("tempo"))
            p.history(True)
    assert p.data["plan"] == first
    p.shot(1, "lock"); p.generate(variation=True); assert not wait(p)["error"], p.job
    assert first["shots"][1]["cluster"] in [s["cluster"] for s in p.data["plan"]["shots"]], "a locked play was lost"
    p.versions(["impact", "cinematic", "combo_rush"]); assert not wait(p)["error"], p.job
    assert len(p.data["versions"]) >= 2 and p.data["versions"][0]["plan"]["shots"] != p.data["versions"][1]["plan"]["shots"]
    assert all(v["song"] and v["clips"] for v in p.data["versions"])
    p.versions(); assert not wait(p)["error"], p.job
    ways = [templates.at(templates.resolve(v["settings"]["style"]), 0)["approach"] for v in p.data["versions"]]
    assert len(ways) == len(set(ways)) >= 2, ways           # really different ways of editing
    p.use_version(1); assert p.data["settings"]["style"] == p.data["versions"][1]["settings"]["style"]
    p.settings({"export": {"height": 360}})
    p.quick(); assert not wait(p)["error"], p.job
    assert p.report and Path(p.report["file"]).exists() and all(s["seconds"] is not None for s in p.job["stages"])
    # Another song must not analyse the clips again
    p.add([D / "s150.wav"]); assert not wait(p)["error"], p.job
    assert [s["name"] for s in p.job["stages"]] == ["Listening to the song"], p.job["stages"]
    p.event("m0", "add", t=4.2); p.analyse(True); wait(p)
    assert any(e["t"] == 4.2 for e in p.data["media"][0]["events"]), "a hand-marked hit was lost"
    p.save("My test"); saved = copy.deepcopy(p.data)
    assert Project().data == saved, "autosave differs"
    p.open(); assert not p.data["media"]
    p.open("My test"); assert p.data == saved


def test_old_projects_and_templates():
    from montage.project import upgrade
    old = upgrade({"settings": {"style": "Minecraft CPvP", "sliders": {"velocity": 2, "shake": .4}, "length": 20, "seed": 3},
                   "export": {"quality": 18, "fps": 120}, "plan": {"shots": [{"keys": []}]}, "media": []})
    assert old["settings"]["style"] == "kill_impact" and old["plan"] is None and old["export"]["quality"] == "original"
    assert "velocity" not in old["settings"]["sliders"] and old["settings"]["sliders"]["shake"] == .4 and old["export"]["fps"] == 120
    p = Project()
    new = p.template("duplicate", id="impact")["id"]
    p.template("favourite", id=new)
    t = next(x for x in p.library()["templates"] if x["id"] == new)
    assert t["mine"] and t["favourite"]
    p.template("delete", id=new)
    assert new not in templates.load()[0] and new not in p.prefs["favourites"]


def test_errors_are_readable():
    p = Project(); p.open()
    bad = D / "broken.mp4"; bad.write_bytes(b"not a video" * 99)
    for paths in ([bad], [D / "missing.mp4"]):
        try:
            p.add(paths); raise AssertionError("accepted a bad file")
        except ValueError as e:
            assert paths[0].name in str(e)
    mf.save_wav(D / "silent.wav", np.zeros(mf.SR * 5))
    try:
        music.analyse(D / "silent.wav"); raise AssertionError("accepted silence")
    except ValueError as e:
        assert "silent" in str(e)
    try:
        p.generate(); raise AssertionError("generated without clips")
    except ValueError:
        pass


SETUP = ("import", "events", "beats")                       # make the clips and the song every other test uses
APART = (("exported_video_runs_at_1x:0/3",), ("exported_video_runs_at_1x:1/3",), ("exported_video_runs_at_1x:2/3",),
         ("project", "old_projects_and_templates", "errors_are_readable"),
         ("kill_lines", "variable_frame_rate"),
         ("render_sync_and_cache", "cancel_leaves_nothing", "originals_are_protected", "file_sizes", "slow_motion_is_honest"),
         ("vertical_and_plain", "blended_clips_keep_their_speed", "references_become_templates", "crystal_detector"))


def one(name):
    """Run one test and say how it went."""
    global PART
    name, _, part = name.partition(":")
    PART = tuple(map(int, part.split("/"))) if part else (0, 1)
    t, title = time.time(), name.replace("_", " ") + (f", part {PART[0] + 1} of {PART[1]}" if part else "")
    try:
        globals()["test_" + name]()
        print(f"PASS  {title}  ({time.time() - t:.1f} s)", flush=True)
        return True
    except Exception as e:
        print(f"FAIL  {title}: {type(e).__name__} {e}", flush=True)
        if not isinstance(e, AssertionError):
            traceback.print_exc(file=sys.stdout)
        return False


def side(names, state):
    """A group of tests in a process of its own, with its own files and its own program folder."""
    env = {**os.environ, "MONTAGE_WORKERS": "2", "PYTHONIOENCODING": "utf8"}
    r = subprocess.run([sys.executable, __file__, "--side", str(state), *names], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    text = r.stdout.decode("utf8", "replace").rstrip()
    print(text, flush=True)
    done = sum(x.startswith(("PASS  ", "FAIL  ")) for x in text.splitlines())
    if done != len(names):                                  # a crash is a failure, never a silent gap
        print(f"FAIL  {', '.join(names)}: the test process stopped after {done} of {len(names)} tests", flush=True)
    return sum(x.startswith("FAIL  ") for x in text.splitlines()) + (len(names) - done)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--side"]:
        state = Path(sys.argv[2])
        S.update(pickle.loads(state.read_bytes()))
        for f in state.parent.glob("s*.wav"):
            shutil.copy(f, D / f.name)
        failed = sum(not one(n) for n in sys.argv[3:])
        TMP.cleanup()
        sys.exit(bool(failed))
    hw, began = media.hardware(), time.time()
    print("Graphics card:", hw["gpu"] or "none found")
    print("Working encoders:", ", ".join(hw["encoders"]))
    print("Graphics card decoding:", "working" if hw["nvdec"] else "not available", "\n")
    every = [n[5:] for n in globals() if n.startswith("test_")]
    failed = sum(not one(n) for n in SETUP)
    if failed:
        print("\nThe test footage could not be prepared, so the other tests were not run.")
        TMP.cleanup()
        sys.exit(1)
    state = D / "state.pickle"
    state.write_bytes(pickle.dumps(S))
    wish = [n for n in sys.argv[1:] if n not in SETUP]
    if wish:
        groups = [[n] for n in wish]
    else:
        apart = {n.partition(":")[0] for g in APART for n in g}
        assert apart <= set(every), apart - set(every)
        groups = list(APART) + [[n for n in every if n not in apart and n not in SETUP]]
    with ThreadPoolExecutor(max(1, min(len(groups), (os.cpu_count() or 4) // 4))) as ex:
        failed += sum(ex.map(lambda g: side(g, state), groups))
    print(f"\nAll {len(every)} tests passed" if not failed and not wish else f"\n{failed} failed", f"in {time.time() - began:.0f} s.")
    TMP.cleanup()
    sys.exit(bool(failed))
