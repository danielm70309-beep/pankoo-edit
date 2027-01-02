"""Project state, background jobs and saving. The window only ever talks to this."""
import copy
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import traceback
from pathlib import Path

from . import approach, auto, blur, example, fx, music, planner, pool, reference, render, templates, taste
from .media import NOWIN, ROOT, MediaError, hardware, probe, tool

HOME = Path(os.environ.get("MONTAGE_HOME", ROOT))
VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts"}
SOUND = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
KINDS = {"cut", "stack", "ring", "zoom", "spin", "flash", "dip", "glitch", "smear", "dissolve", "window", "strip", "flare", "blink", "luma", "pixels", "circle", "clock", "blocks", "blinds", "flip3d", "portal", "frame", "iris", "swipe left", "swipe right", "rgb"} | {f"warp {b}" for b in ("left", "right", "up", "down", "up left", "up right", "down left", "down right")} | {f"push {b}" for b in ("left", "right", "up", "down")} | {"wipe left", "wipe right"} | {f"{a} {b}" for a in ("whip", "slide") for b in ("left", "right", "up", "down")}
DETECTOR = 19                                                # raise when analysis results change


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), "utf8")
    os.replace(tmp, path)                                   # never leaves a half-written project


def tidy(name):
    """A file name Windows accepts."""
    s = re.sub(r"\.mp4$", "", str(name).strip(), flags=re.I)
    s = " ".join(re.sub(r"[^\w .,()\[\]!&'+\-]", " ", s).split()).strip(" .")[:80].strip(" .")
    return s + " edit" if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", s) else s


def blank():
    return {"version": 1, "name": "Untitled", "game": "minecraft", "media": [], "music": None, "references": [],
            "settings": {"style": "auto", "second": None, "share": 0.3, "sliders": dict(templates.SLIDERS), "blur": "natural", "length": 30, "seed": 1, "order": [], "force": [], "music_start": None},
            "export": {"aspect": "16:9", "height": 0, "fps": 0, "codec": "h264", "quality": "original", "max_mb": 50,
                       "framing": "crop", "gpu": True, "name": ""},
            "plan": None, "stale": False, "next_id": 0, "quiet": True, "faithful": True}


def own(e):
    """A moment you set yourself. It survives every new analysis."""
    return e["type"] == "marked by hand" or bool(e.get("hand"))


def marks(m, found):
    """Your marks in a clip. A kill you marked because an older version missed it makes way once the same kill is found to the picture."""
    sure = [e["t"] for e in found if "kill" in e["type"] and e.get("conf", 0) >= .85] if m.get("detector_version") != DETECTOR else []
    return [e for e in m.get("events") or [] if own(e) and ("kill" not in e["type"] or not any(abs(e["t"] - t) < .5 for t in sure))]


def upgrade(d):
    """Open projects from older versions. Their timelines changed gameplay speed, so those are dropped."""
    loud = not d.get("quiet")                               # saved when added sounds were still on by default
    d = {**blank(), "faithful": False, **d, "quiet": True}
    s = {**blank()["settings"], **d["settings"]}
    s["style"] = templates.OLD.get(s["style"], s["style"])
    if s["style"] not in templates.load()[0] or not d["media"]:
        s["style"] = "kill_impact"
    s["sliders"] = {k: s["sliders"].get(k, v) for k, v in templates.SLIDERS.items()}
    s["second"] = None                                      # mixing two styles is gone from the program
    if loud:                                                # they stay off unless you raise them yourself
        s["sliders"]["sfx"] = 0
    d["settings"], e = s, {**blank()["export"], **d["export"]}
    e["quality"] = {"14": "high", "18": "balanced", "23": "small"}.get(str(e["quality"]), e["quality"])
    if d.get("faithful") is not True:                       # from 0.16.3 on the quality of the recording is the normal thing. A limit of your own stays
        if e["quality"] != "custom":
            e["quality"] = "original"
        if e["height"] == 1080:
            e["height"] = 0
        if e["fps"] == 60:
            e["fps"] = 0
    d["faithful"] = True
    d["export"] = {k: e[k] for k in blank()["export"]}
    d.pop("reference", None)
    d.pop("versions", None)
    if d["plan"] and d["plan"].get("v") != 4:
        d["plan"] = None
        s["style"] = "kill_impact"                          # older timelines did not know where the kills were
    for m in d["media"]:
        if m.get("detector_version") != DETECTOR:
            m["events"] = [e for e in m.get("events") or [] if own(e)] or None
            m["old"] = bool(m["events"])
        elif d["game"] == "valorant" and not m.get("feed"):   # analysed before kills were read from the kill feed
            m["events"] = [e for e in m.get("events") or [] if own(e)] or None
            m["old"] = bool(m["events"])
    return d


def lend(s):
    """A style may ask for sliders, see approach.py. What it moved goes back when you leave it, what you set yourself stays."""
    for k, v in (s.pop("lent", None) or {}).items():
        if s["sliders"].get(k) == v:
            s["sliders"][k] = templates.SLIDERS[k]
    t = templates.load()[0].get(s["style"])
    asks = approach.ALL.get(t["values"]["approach"], {}).get("asks", {}) if t else {}
    s["lent"] = {k: v for k, v in asks.items() if s["sliders"].get(k) == templates.SLIDERS[k]}
    s["sliders"].update(s["lent"])


class Project:
    def __init__(self):
        self.lock = threading.RLock()
        self.data = blank()
        self.job, self.cancel = None, threading.Event()
        self.undo, self.redo, self.after = [], [], None
        self.showing, self.show = threading.Lock(), threading.Event()      # the little videos in Style, one at a time
        self.preview = self.report = None
        self.rev = 0
        self.message = ""
        self.prefs = {"favourites": [], "size_learned": 0.55}
        try:
            self.prefs.update(json.loads((HOME / "prefs.json").read_text("utf8")))
        except (OSError, ValueError):
            pass
        self.taught()
        auto = HOME / "projects" / "autosave.json"
        if auto.exists():
            try:
                self.data = upgrade(json.loads(auto.read_text("utf8")))
                if self.data["media"]:
                    self.message = "Your last project was restored."
            except (ValueError, OSError):
                self.message = "The autosave could not be read, so this is a new project."

    # ---------- basics ----------

    def changed(self):
        self.rev += 1
        write_json(HOME / "projects" / "autosave.json", self.data)

    def view(self):
        with self.lock:
            d = {k: v for k, v in self.data.items()}
            d["media"] = [{k: v for k, v in m.items() if k not in ("dx", "dy", "sig", "lum")} for m in d["media"]]
            job = {k: v for k, v in self.job.items()} if self.job else None
            return {"project": d, "job": job, "rev": self.rev, "preview": self.preview, "report": self.report,
                    "undo": len(self.undo), "redo": len(self.redo), "message": self.message,
                    "clusters": self.play_list(), "estimate": self.size(),
                    "file_name": self.file_name(), "songs": self.songs(), "edits": self.edits(), "side": self.side(), "taste": self.taste_view()}

    def file_name(self):
        """What the next export is called: the name you typed, the project, or else the song. Numbered if it exists."""
        d = self.data
        stem = tidy(d["export"].get("name") or "") or (tidy(d["name"]) if d["name"] != "Untitled" else "") or \
            (tidy(Path(d["music"]["name"]).stem) if d["music"] else "") or "Edit"
        n, name = 1, stem
        while (HOME / "exports" / f"{name}.mp4").exists():
            n += 1
            name = f"{stem} {n}"
        return name

    def play_list(self):
        media = [m for m in self.data["media"] if m.get("events")]
        try:
            beat = 60 / max((self.data["music"] or {}).get("bpm") or 120, 60)
            found = planner.plays(media, templates.at(self.style(), 0), beat, combo=(self.data["plan"] or {}).get("combo"))
        except (ValueError, KeyError):
            return {}
        return {c["id"]: {"media": c["media"], "types": c["tags"], "score": round(c["score"], 2), "t": c["events"][0]["t"]} for c in found}

    def size(self):
        media, plan = self.data["media"], self.data["plan"]
        if not media:
            return None
        return render.estimate({**self.data["export"], "size_factor": self.prefs["size_learned"]}, media,
                               plan["length"] if plan else float(self.data["settings"]["length"]))

    def poll(self):
        with self.lock:
            return {"rev": self.rev, "job": dict(self.job) if self.job else None}

    def start(self, name, work, yields=False):
        now = self.job
        if now and now["running"] and now.get("yields"):    # a preview nobody asked for never stands in the way
            self.cancel.set()
            end = time.time() + 20
            while now["running"] and time.time() < end:
                time.sleep(0.05)
        with self.lock:
            if self.job and self.job["running"]:
                raise ValueError(f"Still busy: {self.job['name']}. Cancel it or wait.")
            self.cancel.clear()
            self.show.set()                                 # an export never waits for a little example
            self.job = {"name": name, "running": True, "progress": 0.0, "eta": None, "error": None, "started": time.time(),
                        "stages": [], "fps": None, "yields": yields}
        job = self.job

        def go():
            try:
                work(job)
                job["note"] = "Cancelled" if self.cancel.is_set() else "Done"
            except render.Cancelled:
                job["note"] = "Cancelled"
            except (MediaError, ValueError) as e:
                job["error"] = str(e)
            except Exception as e:
                job["error"] = f"{type(e).__name__}: {e}. Details are in logs/errors.txt"
                (HOME / "logs").mkdir(parents=True, exist_ok=True)
                with open(HOME / "logs" / "errors.txt", "a", encoding="utf8") as f:
                    f.write(time.strftime("\n%Y-%m-%d %H:%M:%S ") + name + "\n" + traceback.format_exc())
            finally:
                job["running"], job["elapsed"] = False, round(time.time() - job["started"], 1)
                self.stage(job, None)
                with self.lock:
                    self.rev += 1
            with self.lock:
                after, self.after = self.after, None
            if after and job.get("note") == "Done":
                self.start("Quick edit and export", after)
                return
            # Anything dropped in while this ran is analysed next
            if job["name"] == "Analysing" and job.get("note") == "Done" and self.pending():
                try:
                    self.analyse()
                except ValueError:
                    pass
        threading.Thread(target=go, daemon=True).start()

    def stop(self):
        """Cancel. The job ends at its next step, and until then the page says so."""
        with self.lock:
            if self.job and self.job["running"]:
                self.cancel.set()
                self.job["stopping"] = True
                self.rev += 1

    def halted(self):
        if self.cancel.is_set():
            raise render.Cancelled()

    def stage(self, job, name):
        """Start the next step of a job and close the one before."""
        now = time.time()
        if job["stages"] and job["stages"][-1]["seconds"] is None:
            job["stages"][-1]["seconds"] = round(now - job["stages"][-1]["began"], 1)
        if name:
            job["stages"].append({"name": name, "began": now, "seconds": None})
            job["detail"] = name

    def style(self, settings=None):
        s = settings or self.data["settings"]
        look = templates.resolve(s["style"], s["sliders"], s.get("second"), s.get("share", 0),
                                 s.get("sections"), s.get("override"), (s.get("auto") or {}).get("parts"),
                                 blur=(self.blurs().get(s.get("blur")) or {}).get("spec"))
        return {**look, "force": list(s.get("force") or [])}

    def blurs(self):
        """All motion blur styles, the shipped ones and those you pasted."""
        return {**blur.STYLES, **{k: {**v, "mine": True} for k, v in (self.prefs.get("blurs") or {}).items()}}

    def paste_blur(self, op, text="", name="", id=None):
        """Settings copied from the blur program become a style of your own."""
        with self.lock:
            mine = self.prefs.setdefault("blurs", {})
            if op == "delete":
                mine.pop(id, None)
                write_json(HOME / "prefs.json", self.prefs)
                if self.data["settings"].get("blur") == id:
                    self.settings({"blur": "natural"})
                return
            spec, name = blur.parse(text), " ".join(str(name).split())[:40] or "My blur"
            key = "my_" + (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "blur")
            mine[key] = {"name": name, "about": "Pasted from the blur program.", "spec": spec}
            write_json(HOME / "prefs.json", self.prefs)
            self.settings({"blur": key})

    def clip(self, mid):
        for m in self.data["media"]:
            if m["id"] == mid:
                return m
        raise ValueError("That clip is no longer in the project.")

    def ready(self):
        media = [m for m in self.data["media"] if m.get("events") is not None]
        if not media:
            raise ValueError("Add at least one clip and analyse it first.")
        if not self.data["music"]:
            raise ValueError("Add a song first.")
        return media

    # ---------- importing and analysing ----------

    def add(self, paths, kind=None):
        problems = []
        for p in paths:
            p = Path(str(p).strip().strip('"'))
            try:
                if not p.is_file():
                    raise MediaError("file not found")
                info = probe(p.resolve())
                if kind in (None, "clip") and info["video"] and p.suffix.lower() not in SOUND:
                    if info["duration"] < 1:
                        raise MediaError("shorter than one second")
                    with self.lock:
                        if any(m["path"] == info["path"] for m in self.data["media"]):
                            continue
                        info["id"] = f"m{self.data['next_id']}"
                        self.data["next_id"] += 1
                        self.data["media"].append(info)
                elif kind == "reference" and info["video"]:
                    if not any(r["path"] == info["path"] for r in self.data["references"]):
                        self.data["references"].append({"pending": info, "path": info["path"], "name": info["name"]})
                elif info["audio_tracks"]:
                    self.data["music"] = {"pending": True, "path": info["path"], "name": info["name"]}
                    self.data["settings"]["music_start"] = None      # that was a place in the other song
                    self.data["plan"], self.preview = None, None
                    self.prefs["songs"] = ([info["path"]] + [x for x in self.prefs.get("songs") or [] if x != info["path"]])[:100]
                    write_json(HOME / "prefs.json", self.prefs)
                else:
                    raise MediaError("no usable video or audio inside")
            except (MediaError, OSError) as e:
                problems.append(f"{p.name}: {str(e).splitlines()[-1]}")
        self.changed()
        try:
            self.analyse()
        except ValueError:
            pass                                            # a job is running; Analyse is still available
        if problems:
            raise ValueError("Could not add " + "; ".join(problems))

    def songs(self):
        """Everything you can pick with one click: the songs folder, and every song you used before that is still there."""
        folder, now = HOME / "songs", (self.data["music"] or {}).get("path")
        used = [Path(p) for p in ([now] if now else []) + list(self.prefs.get("songs") or [])]
        try:
            mine = [f for d in (folder, HOME / "imports") if d.is_dir() for f in d.iterdir() if f.suffix.lower() in SOUND]
        except OSError:
            mine = []
        out = {}
        for p in used + mine:
            key = os.path.normcase(str(p))
            try:
                if key not in out and p.is_file():
                    out[key] = {"name": p.stem, "path": str(p), "now": key == os.path.normcase(now or "")}
            except OSError:
                pass                                        # a drive that is not plugged in
        return sorted(out.values(), key=lambda x: x["name"].lower())

    def use_song(self, path):
        if path not in [x["path"] for x in self.songs()]:
            raise ValueError("That song is not there any more.")
        self.add([path], "music")

    def remove(self, what):
        with self.lock:
            if what == "music":
                self.data[what] = None
            elif what.startswith("ref:"):                   # the learned template stays in the library
                self.data["references"] = [r for r in self.data["references"] if r["path"] != what[4:]]
                self.changed()
                return
            else:
                self.data["media"] = [m for m in self.data["media"] if m["id"] != what]
            self.data["plan"], self.preview = None, None
            self.undo.clear(); self.redo.clear()
            self.changed()

    def cache_path(self, path, extra):
        st = os.stat(path)
        extra = "valorant feed" if extra == "valorant" else extra
        key = f"{path}|{st.st_size}|{st.st_mtime_ns}|{extra}|{DETECTOR}"
        return HOME / "cache" / (hashlib.sha1(key.encode()).hexdigest() + ".json")

    def cached(self, path, extra, work):
        f = self.cache_path(path, extra)
        if f.exists():
            try:
                return json.loads(f.read_text("utf8"))
            except ValueError:
                pass
        out = work()
        if not self.cancel.is_set():
            write_json(f, out)
        return out

    def analyse(self, again=False):
        if self.pending(again):
            self.start("Analysing", lambda job: self.analysis(job, again, 1.0))

    def pending(self, again=False):
        mus, refs = self.data["music"], [r for r in self.data["references"] if r.get("pending")]
        todo = [m for m in self.data["media"] if again or m.get("events") is None or m.get("old")]
        return todo or (mus and mus.get("pending")) or refs

    def analysis(self, job, again, share):
        """Everything that still needs analysing. Finished results are kept per file, for every project."""
        game, bad = self.data["game"], []
        mus = self.data["music"]
        if mus and mus.get("pending"):
            self.stage(job, "Listening to the song")
            res = self.cached(mus["path"], "music", lambda: music.analyse(mus["path"]))
            with self.lock:
                if self.data["music"] is mus:
                    self.data["music"] = {**res, "name": mus["name"]}
                self.changed()
        todo = [m for m in self.data["media"] if again or m.get("events") is None or m.get("old")]
        if todo:
            self.stage(job, "Finding plays in the clips")
            fresh, done = [], [0.0] * len(todo)
            seconds = sum(m["duration"] for m in todo)

            def store(m, res):
                with self.lock:
                    mine = marks(m, res["events"])
                    for k, e in enumerate(mine):            # hits you marked survive a new analysis
                        e["id"] = 1000 + k
                    m.update(checks=[], unread=None)
                    m.update(res, detector_version=DETECTOR, old=False)
                    found = [e for e in res["events"] if not any(planner.decisive(e2) and abs(e2["t"] - e["t"]) < 0.12 for e2 in mine)]      # yours replaces the found one
                    m["checks"] = [c for c in m["checks"] if not any(abs(c["t"] - e["t"]) < 1.2 for e in mine)]
                    m["events"] = sorted(found + mine, key=lambda e: e["t"])
                    self.data["stale"] = bool(self.data["plan"])
                    self.changed()
            for m in todo:
                f = self.cache_path(m["path"], game)
                try:
                    store(m, json.loads(f.read_text("utf8")))
                    done[todo.index(m)] = m["duration"]
                except (OSError, ValueError):
                    fresh.append(m)
            hw, began = hardware()["nvdec"], time.time()

            def tick(i, p):
                k = todo.index(fresh[i])
                done[k] = p * fresh[i]["duration"]
                f = sum(done) / seconds
                job["progress"] = share * f
                el = time.time() - began
                new = sum(done[todo.index(m)] for m in fresh)
                if new > 0:
                    job["eta"] = el / new * (sum(m["duration"] for m in fresh) - new)
            keep = ("path", "name", "duration", "audio_tracks", "video", "width", "height", "fps", "grid_fps", "matrix")

            def one(m):
                return {"kind": "analyse", "info": {k: m[k] for k in keep if k in m}, "game": game, "hw": hw}
            try:
                results = pool.run([one(m) for m in fresh], pool.suggested("analyse"), self.cancel, tick)
            except MediaError:                              # find the broken file, keep the others
                results = []
                for i, m in enumerate(fresh):
                    try:
                        results += pool.run([one(m)], 1, self.cancel, lambda _, p, i=i: tick(i, p))
                    except MediaError as e:
                        results.append(None)
                        bad.append(f"{m['name']}: {e}")
            if self.cancel.is_set():
                raise render.Cancelled()
            for m, res in zip(fresh, results):
                if res:
                    if not res.get("unread"):               # an incomplete reading is shown, but never kept for later
                        write_json(self.cache_path(m["path"], game), res)
                    store(m, res)
                else:
                    with self.lock:
                        self.data["media"] = [x for x in self.data["media"] if x is not m]
                        self.changed()
        refs = [r for r in self.data["references"] if r.get("pending")]
        if refs:
            self.learn(job, refs, share, bad)
        if bad:
            raise ValueError("Removed clips that could not be read. " + "; ".join(bad))

    def learn(self, job, refs, share, bad):
        """Measure finished edits and keep what was learned as templates, for this and every later project."""
        self.stage(job, "Learning from the reference edits")
        done, todo = [0.0] * len(refs), []
        for i, r in enumerate(refs):
            f = self.cache_path(r["path"], "reference 2")
            if f.exists():
                self.keep(r, json.loads(f.read_text("utf8")))
                done[i] = 1.0
            else:
                todo.append(i)

        def tick(k, p):
            done[todo[k]] = p
            job["progress"] = share * sum(done) / len(done)
        hw = hardware()["nvdec"]
        results = []
        for i in range(0, len(todo), 2):                    # two at a time; one broken file must not stop the rest
            part = todo[i:i + 2]
            jobs = [{"kind": "reference", "info": refs[x]["pending"], "hw": hw} for x in part]
            try:
                results = pool.run(jobs, 2, self.cancel, lambda k, p, i=i: tick(i + k, p))
            except MediaError:
                results = []
                for x, one in zip(part, jobs):
                    try:
                        results += pool.run([one], 1, self.cancel)
                    except MediaError as e:
                        results.append(None)
                        bad.append(f"{refs[x]['name']}: {e}")
            if self.cancel.is_set():
                raise render.Cancelled()
            for x, res in zip(part, results):
                if res:
                    write_json(self.cache_path(refs[x]["path"], "reference 2"), res)
                    self.keep(refs[x], res)
                else:
                    with self.lock:
                        self.data["references"] = [r for r in self.data["references"] if r is not refs[x]]
                        self.changed()

    def keep(self, ref, res):
        folder = HOME / "learned"
        write_json(folder / (hashlib.sha1(f"{res['name']}{res['facts']['seconds']}".encode()).hexdigest()[:16] + ".json"), res)
        every = []
        for f in sorted((templates.SHIPPED.parent / "knowledge" / "learned").glob("*.json")) + sorted(folder.glob("*.json")):
            try:
                x = json.loads(f.read_text("utf8"))
                if x["name"] not in [e["name"] for e in every]:
                    every.append({**x, "values": reference.learn(x["facts"])})
            except (ValueError, KeyError, OSError):
                pass
        lib = templates.load()[0]
        name = reference.title(res["name"])
        ident = re.sub(r"[^a-z0-9]+", "_", "learned " + name.lower()).strip("_")[:50]

        def put(items, name, ident):
            t = reference.template(items, name, ident)
            t["version"] = lib[ident]["version"] + 1 if ident in lib else 1
            templates.save(t, True)
        put([res], name, ident)
        if len(every) > 1:
            put(every, "My style", "my_style")
        with self.lock:
            ref.pop("pending", None)
            ref.update(facts=res["facts"], template=ident)
            self.data["settings"]["style"] = "my_style" if len(every) > 1 else ident
            self.data["stale"] = bool(self.data["plan"])
            self.changed()

    # ---------- corrections ----------

    def event(self, mid, op, **k):
        with self.lock:
            m = self.clip(mid)
            events = m.setdefault("events", [])
            if op == "add":
                t = float(k["t"])
                if not 0 <= t <= m["duration"]:
                    raise ValueError("That time is outside the clip.")
                kind = k.get("type") if k.get("type") in ("kill", "player death") else "marked by hand"
                near = [e for e in events if abs(e["t"] - t) < 0.12 and e["type"] != "own totem pop"] if kind != "marked by hand" else []
                for e in near:                              # the hit that was found there is this very moment
                    events.remove(e)
                events.append({"t": round(t, 4), "type": kind, "strength": 1.2 if near or kind != "marked by hand" else 1.1,
                               "conf": 1.0, "flick": False, "visual_lock": False, "on": True, "hand": True, "chain": 1,
                               "id": max([e["id"] for e in events] or [-1]) + 1})
                m["checks"] = [c for c in m.get("checks") or [] if abs(c["t"] - t) > 1.2]
                events.sort(key=lambda e: e["t"])
            elif op == "dismiss":                           # you looked at it: nothing happened there
                m["checks"] = [c for c in m.get("checks") or [] if abs(c["t"] - float(k["t"])) > 0.01]
            else:
                e = next((e for e in events if e["id"] == int(k["id"])), None)
                if not e:
                    raise ValueError("That event is gone.")
                if op == "toggle":
                    e["on"] = not e.get("on", True)
                elif op == "move":
                    e["t"] = round(min(max(float(k["t"]), 0), m["duration"]), 4)
                    events.sort(key=lambda e: e["t"])
            self.data["stale"] = bool(self.data["plan"])
            self.changed()

    def beats(self, op, value=0):
        with self.lock:
            m = self.data["music"]
            if not m or m.get("pending"):
                raise ValueError("Add a song first.")
            b = m["beats"]
            if op == "shift":
                for x in b:
                    x["t"] = round(max(0, x["t"] + float(value) / 1000), 4)
            elif op == "half":
                keep = b[::2] if sum(x["s"] for x in b[::2]) >= sum(x["s"] for x in b[1::2]) else b[1::2]
                m["beats"] = [{**x, "down": i % 4 == 0} for i, x in enumerate(keep)]
                m["bpm"] = round(m["bpm"] / 2, 2)
            elif op == "double":
                out = []
                for x, y in zip(b, b[1:] + [None]):
                    out.append(x)
                    if y:
                        out.append({"t": round((x["t"] + y["t"]) / 2, 4), "s": round(min(x["s"], y["s"]) * .5, 3), "down": False})
                m["beats"], m["bpm"] = out, round(m["bpm"] * 2, 2)
            elif op == "drop":
                t = float(value)
                near = min(b, key=lambda x: abs(x["t"] - t))["t"] if b else t
                old = [d for d in m["drops"] if abs(d["t"] - near) < 0.15]
                m["drops"] = [d for d in m["drops"] if d not in old] if old else m["drops"] + [{"t": near, "s": 2.0}]
            self.data["stale"] = bool(self.data["plan"])
            self.changed()

    # ---------- the edit ----------

    def remember(self):
        self.undo = (self.undo + [copy.deepcopy(self.data["plan"])])[-40:]
        self.redo.clear()

    def generate(self, variation=False, watch=False):
        """Arranges the clips. watch: and shows the result right after it."""
        self.ready()

        plan = self.data["plan"]
        variation = variation or bool(plan) and not self.data.get("stale")      # arranged again without a change: another edit, not the same one

        def work(job):
            if variation:
                self.data["settings"]["seed"] += 1
            self.arrange(job, variation)
            if watch and not self.cancel.is_set():
                job.update(name="Making the preview", yields=True)
                self.output(job, False, False, 0.0)
        self.start("Arranging", work)

    def arrange(self, job, variation=False, settings=None, final=False):
        media = self.ready()
        if self.data["music"].get("pending") or any(m.get("events") is None for m in media):
            raise ValueError("The analysis is not finished yet.")
        self.stage(job, "Choosing plays and cuts")
        planner.halt.set(self.halted)
        s, old = settings or self.data["settings"], self.data["plan"]
        recent = None
        if s["style"] == "auto":                             # arranged again it stays the same kind of edit, a new one looks for something else
            recent = [e for e in self.prefs.get("recent") or [] if variation or not old or e.get("id") != old.get("entry")]
        locked = old["shots"] if old and any(x["locked"] for x in old["shots"]) else None
        avoid = {"ideas": old.get("ideas") or {}, "joins": old.get("joins") or []} if variation and old else {}      # a new version has to be a new version
        was = (old or {}).get("avoid") or {}
        past = ([{"ideas": sorted(set((old.get("ideas") or {}).values())), "joins": old.get("joins") or []}] if variation and old else []) + (was.get("past") or [])
        if past:
            avoid["past"] = past[:8]
        if recent:
            avoid["recent"] = recent[:6]
        if s["style"] == "auto":
            self.stage(job, "Trying different edits")
            begin = job["progress"]
            plan, made = auto.choose(media, self.data["music"], s, self.data["game"], locked,
                                          lambda p: job.update(progress=min(.99, begin + (.12 if final else .95) * p)), self.cancel.is_set, avoid, s.get("order"))
            if self.cancel.is_set():
                raise render.Cancelled()
            s, plan["auto"] = {**s, "auto": made}, made
            if settings is not None:
                settings["auto"] = made
        else:
            plan = planner.build(media, self.data["music"], self.style(s), float(s["length"]), s["seed"], s.get("music_start"), locked, avoid=avoid, order=s.get("order"))
        planner.require(plan, media, self.data["music"], self.style(s))
        plan["order"] = list(s.get("order") or [])
        if settings is None:
            with self.lock:
                self.remember()
                self.data.update(plan=plan, stale=False)
                if s["style"] == "auto":
                    plan["entry"] = int(self.prefs.get("entry") or 0) + 1
                    self.prefs["entry"] = plan["entry"]
                    self.prefs["recent"] = ([{"id": plan["entry"], "way": plan["auto"]["parts"][0]["values"]["approach"], "ideas": sorted(set((plan.get("ideas") or {}).values())),
                                              "effects": sorted({c["fx"] for x in plan["shots"] for c in x["cues"]})}] + recent)[:8]
                    write_json(HOME / "prefs.json", self.prefs)
                if "auto" in s:
                    self.data["settings"]["auto"] = s["auto"]
                self.preview = self.report = None
                self.changed()
        return plan

    def sequence(self, ids):
        """All clips of the project, those in `ids` first and in that order."""
        have = [m["id"] for m in self.data["media"]]
        ids = [i for i in dict.fromkeys(ids) if i in have]
        return ids + [i for i in have if i not in ids]

    def refit(self, replacements=None):
        self.data["plan"] = planner.refit(self.data["plan"], self.ready(), self.data["music"], self.style(), replacements)

    def finish(self):
        planner.finish(self.data["plan"], self.data["media"], self.data["music"], self.style())

    def quick(self):
        """One button: whatever is missing is analysed, then arranged, rendered and checked."""
        if not self.data["media"] or not self.data["music"]:
            raise ValueError("Add clips and a song first.")

        def work(job):
            need = bool(self.pending())
            if need:
                self.analysis(job, False, 0.45)
            if self.cancel.is_set():
                raise render.Cancelled()
            plan = self.data["plan"]
            if not plan or self.data["stale"] or need:
                self.arrange(job, final=True)
            elif plan.get("exported"):                      # this one is finished already: Automatic makes a new one
                if self.data["settings"]["style"] == "auto":
                    self.data["settings"]["seed"] += 1
                self.arrange(job, self.data["settings"]["style"] == "auto", final=True)
            self.output(job, True, False, 0.45 if need else 0.03)
        with self.lock:
            if self.job and self.job["running"] and self.job["name"] == "Analysing":
                self.job["next"] = "Quick edit and export"  # pressed early: it continues by itself
                self.after = work
                return
        self.start("Quick edit and export", work)

    def shot(self, i, op, **k):
        with self.lock:
            plan = self.data["plan"]
            if not plan or not 0 <= int(i) < len(plan["shots"]):
                raise ValueError("There is no such shot.")
            i, before = int(i), copy.deepcopy(plan)
            shots, order = plan["shots"], self.data["settings"].get("order") or []
            try:
                if op == "lock":
                    shots[i]["locked"] = not shots[i]["locked"]
                elif op == "swap":
                    j = int(k["other"])
                    a, b = shots[i]["cluster"], shots[j]["cluster"]
                    self.refit({i: b, j: a})
                elif op == "replace":
                    self.refit({i: k["cluster"]})
                elif op == "move":                          # to another place; every shot keeps its moment and gets the time it needs
                    seq = [x["media"] for x in shots]
                    seq.insert(min(max(int(k["to"]), 0), len(seq) - 1), seq.pop(i))
                    self.data["settings"]["order"] = seq = self.sequence(seq)
                    self.again(before, seq, "In this order the clips do not all fit this part of the song. Choose My order in the Clips tab and arrange again.")
                elif op == "more":                          # more of the fight in front of this clip, the others stay
                    m = self.clip(shots[i]["media"])
                    was, m["more"] = m.get("more") or 0, round(min(max(float(k["value"]), 0), 8), 2)
                    try:
                        self.again(before, [x["media"] for x in shots], "With that much more the edit no longer fits this part of the song. Choose an earlier start of the song.")
                    except Exception:
                        m["more"] = was
                        raise
                elif op == "remove":                        # later shots move up by whole shots; the song keeps its place
                    if len(shots) < 2:
                        raise ValueError("The edit needs at least one shot.")
                    rest = [x["cluster"] for x in shots if x is not shots[i]]
                    keep = {c: next(x for x in shots if x["cluster"] == c) for c in rest}
                    for c in rest:
                        keep[c]["locked"] = True
                    st = self.data["settings"]
                    media = self.ready()
                    pool_ = [{**m, "events": [e for e in m["events"]]} for m in media]
                    plan = planner.build(pool_, self.data["music"], self.style(), plan["length"] - (shots[i]["end"] - shots[i]["start"]),
                                         st["seed"], plan["music_start"], [keep[c] for c in rest], {self.clip(shots[i]["media"]).get("same_as", shots[i]["media"])}, order=st.get("order"), combo=plan.get("combo"))
                    if any(x["cluster"] == before["shots"][i]["cluster"] for x in plan["shots"]):
                        raise ValueError("Without this shot the rest does not fit the music. Replace it instead.")
                    for x in plan["shots"]:
                        old = next((y for y in before["shots"] if y["cluster"] == x["cluster"]), None)
                        x["locked"] = bool(old and old["locked"])
                    self.data["plan"] = plan
                elif op == "set":
                    limits = {"effects": (0, 1.5), "nudge": (-400, 400)}
                    for key, v in k["values"].items():
                        if key == "transition":
                            shots[i]["ov"].pop(key, None) if v == "auto" else None
                            if v in KINDS:
                                shots[i]["ov"][key] = v
                        elif key == "effect":               # what happens on the kill of this shot
                            shots[i]["ov"].pop(key, None)
                            if v in fx.PICKS or v == "none":
                                shots[i]["ov"][key] = v
                        elif key == "tempo":                # what time does after the fight of this shot
                            shots[i]["ov"].pop(key, None)
                            if v in ("real", "settle", "brake", "breath", "freeze"):
                                shots[i]["ov"][key] = v
                        elif key in limits:
                            shots[i]["ov"][key] = min(max(float(v), limits[key][0]), limits[key][1])
                            if key == "nudge":              # another piece of the recording, never another speed
                                self.slide(i, shots[i]["ov"][key])
                    self.finish()
                    if k["values"].get("tempo") == "real" and shots[i].get("tempo"):
                        raise ValueError("The recording has too little footage after this kill to fill the shot at real speed. Turn slow motion down and arrange again.")
            except Exception:
                self.data["plan"], self.data["settings"]["order"] = before, list(order)
                raise
            if self.data["settings"].get("order") and op in ("swap", "replace"):
                self.data["settings"]["order"] = self.sequence([x["media"] for x in self.data["plan"]["shots"]])
            self.data["plan"].pop("exported", None)
            self.data["plan"]["order"] = list(self.data["settings"].get("order") or [])
            self.undo = (self.undo + [before])[-40:]
            self.redo.clear()
            self.preview = None
            self.changed()

    def again(self, before, seq, sorry):
        """The same moments in the order `seq`, placed on the song afresh, so every shot gets the time it needs."""
        st, media, shots = self.data["settings"], self.ready(), before["shots"]
        plan = planner.build(media, self.data["music"], self.style(), max(float(st["length"]), before["length"]), st["seed"], before["music_start"],
                             [{**x, "locked": True} for x in shots], avoid=before.get("avoid"), order=seq, combo=before.get("combo"))
        if {x["cluster"] for x in plan["shots"]} != {x["cluster"] for x in shots}:
            raise ValueError(sorry)
        planner.require(plan, media, self.data["music"], self.style())
        for x in plan["shots"]:
            x["locked"] = next(y["locked"] for y in shots if y["cluster"] == x["cluster"])
        plan.update({k: before[k] for k in ("auto", "entry") if k in before})
        self.data["plan"] = plan

    def slide(self, i, ms):
        s = self.data["plan"]["shots"][i]
        m = self.clip(s["media"])
        base = s.setdefault("src0", s["src"])
        new = base + ms / 1000
        if new < 0 or new + s["end"] - s["start"] > m["duration"] - 0.02:
            raise ValueError("The recording has no more footage in that direction.")
        d = new - s["src"]
        s["src"] = round(new, 5)
        for x in s["impacts"]:
            x["t"] = round(x["t"] - d, 5)
            x["off_ms"] = round(x["off_ms"] - d * 1000, 1)
        s["main"] = round(s["main"] - d, 5)
        s["impacts"] = [x for x in s["impacts"] if s["start"] <= x["t"] <= s["end"]]
        if not s["impacts"]:
            raise ValueError("The hit would leave the shot.")
        if planner.repeats(self.data["plan"]["shots"], {m["id"]: m for m in self.data["media"]}):
            raise ValueError("That would show the same moment as another shot.")

    def history(self, back):
        with self.lock:
            a, b = (self.undo, self.redo) if back else (self.redo, self.undo)
            if a:
                b.append(copy.deepcopy(self.data["plan"]))
                self.data["plan"] = p = a.pop()
                if p and p.get("auto"):                     # the look belongs to the edit it was made for
                    self.data["settings"]["auto"] = p["auto"]
                if p and "order" in p:
                    self.data["settings"]["order"] = list(p["order"])
                self.preview = None
                self.changed()

    def settings(self, values):
        with self.lock:
            d = self.data
            if "game" in values and values["game"] in ("minecraft", "valorant") and values["game"] != d["game"]:
                d["game"] = values["game"]
                d["settings"]["style"] = "auto"
                d["stale"] = bool(d["plan"])
                for m in d["media"]:
                    m["events"] = None
            for k in ("style", "second", "share", "length", "music_start", "seed"):
                if k in values:
                    if k in ("style", "second") and values[k] and values[k] not in templates.load()[0]:
                        raise ValueError("Unknown template.")
                    if k == "share":
                        values[k] = min(max(float(values[k]), 0), 0.5)
                    if k == "music_start" and values[k] is not None:
                        values[k] = round(min(max(float(values[k]), 0), max(0, ((d["music"] or {}).get("duration") or 9e9) - 5)), 3)
                    if k == "length":
                        values[k] = min(max(float(values[k]), 5), 600)
                    d["settings"][k] = values[k]
            if "style" in values:
                lend(d["settings"])
            if "order" in values:                         # ids of the clips, or nothing for automatic
                new = self.sequence(values["order"]) if values["order"] else []
                d["stale"] = d["stale"] or bool(d["plan"]) and new != d["settings"]["order"]
                d["settings"]["order"] = new
            if "force" in values:                           # effects and transitions that must be in the edit
                new = [k for k in dict.fromkeys(values["force"] or []) if k in fx.PICKS or k == "front" or k in templates.CUTS and k != "cut"][:40]
                d["stale"] = d["stale"] or bool(d["plan"]) and set(new) != set(d["settings"].get("force") or [])
                d["settings"]["force"] = new
            if "blur" in values:
                if values["blur"] not in self.blurs():
                    raise ValueError("Unknown blur style.")
                d["settings"]["blur"] = values["blur"]
                if not d["settings"]["sliders"].get("blur"):        # choosing a style means you want to see it
                    d["settings"]["sliders"]["blur"] = 1.0
            if "sliders" in values:                         # a reset names all of them: only what really changes counts
                values = {**values, "sliders": {k: v for k, v in values["sliders"].items() if d["settings"]["sliders"].get(k) != v}}
            for k, v in values.get("sliders", {}).items():
                if k in templates.SLIDERS:
                    d["settings"]["sliders"][k] = min(max(float(v), templates.RANGE.get(k, (0, 2))[0]), templates.RANGE.get(k, (0, 2))[1])
            for k, v in values.get("export", {}).items():
                if k in d["export"]:
                    d["export"][k] = min(max(float(v), 3), 4000) if k == "max_mb" else tidy(v) if k == "name" else v
            if d["plan"] and any(k in values for k in ("style", "second", "share", "length", "music_start")):
                d["stale"] = True
            elif d["plan"] and set(templates.LENGTHS) & set(values.get("sliders", {})):
                d["stale"] = True
            elif d["plan"] and values.get("sliders"):
                self.finish()
                d["plan"].pop("exported", None)
                if "slowmo" in values["sliders"]:           # the shot lengths were planned with it: arranging again uses it fully
                    d["stale"] = True
            if set(values) != {"export"} or set(values["export"]) != {"name"}:
                self.preview = None
            self.changed()
        busy = self.job and self.job["running"]             # the clips are being read already: nothing to start, nothing to complain about
        if any(m.get("events") is None for m in self.data["media"]) and ("game" in values or not busy):
            self.analyse()

    # ---------- output ----------

    def make(self, final, plain=False):
        self.ready()
        if not self.data["plan"]:
            raise ValueError("Generate the edit first.")
        self.start("Exporting" if final else "Rendering preview", lambda job: self.output(job, final, plain, 0.0))

    def output(self, job, final, plain, base):
        with self.lock:
            media = self.ready()
            plan, export = copy.deepcopy(self.data["plan"]), dict(self.data["export"])
            mus, look, rev = self.data["music"], self.style(), self.rev
        export.pop("name", None)
        export["size_factor"] = self.prefs["size_learned"]
        if final:
            target = HOME / "exports" / f"{self.file_name()}.mp4"
        else:
            fast = "h264_nvenc" in hardware()["encoders"] and export.get("gpu", True)      # as sharp as the export, if the graphics card does the work
            export.update(height=min(1080 if fast else 720, render.out_size(export, media)[0], render.out_size(export, media)[1]), fps=60, codec="h264",
                          quality="max" if fast else "high", preset="veryfast", draft=True)
            target = HOME / "cache" / f"preview_{rev}{'_plain' if plain else ''}.mp4"
            for old in (HOME / "cache").glob("preview_*.mp4"):
                try:
                    old.unlink()
                except OSError:
                    pass                                    # still open in the player
        self.stage(job, "Rendering the shots")

        def tick(p, eta, fps):
            job.update(progress=base + (0.97 - base) * p, eta=eta + 3, fps=round(fps, 1))
        rep = render.render(plan, media, mus, look, export, target, self.cancel, tick, plain, HOME / "cache" / "shots")
        with self.lock:
            if final:
                self.report = rep
                if self.data["plan"] == plan:
                    self.data["plan"]["exported"] = True
                    write_json(HOME / "projects" / "autosave.json", self.data)
                guess = render.estimate({**export, "size_factor": 1.0}, media, plan["length"])["mb"]
                if export["quality"] != "custom" and guess > 0:     # learn how your footage compresses
                    f = min(max(rep["megabytes"] / guess, 0.3), 1.1)
                    self.prefs["size_learned"] = round(0.5 * self.prefs["size_learned"] + 0.5 * f, 3)
                    write_json(HOME / "prefs.json", self.prefs)
            else:
                if self.data["plan"] and self.data["plan"]["shots"] == plan["shots"]:      # not if it was changed meanwhile
                    self.preview = {"file": str(target), "plain": plain, "ok": rep["ok"]}

    # ---------- templates ----------

    def side(self, width=None):
        """Width of the left panel in the window, 0 for the normal one, 1 for closed."""
        if width is not None:
            self.prefs["side"] = 0 if not width else 1 if float(width) < 90 else int(round(min(max(float(width), 150), 1100)))
            write_json(HOME / "prefs.json", self.prefs)
        return int(self.prefs.get("side") or 0)

    def look(self, v=None):
        """Colours of the program and tips on or off. They belong to the program, not to a project."""
        ok = lambda c: isinstance(c, str) and re.fullmatch("#[0-9a-f]{6}", c)
        if v is not None:
            new = {k: v[k] for k in ("accent", "base", "mark") if ok(v.get(k))}
            new["tips"] = bool(v.get("tips", True))
            for k, low, high in (("size", 0.75, 1.5), ("rail", 0.6, 1.6), ("clips", 0.5, 2.0)):      # how large the program is drawn
                n = v.get(k, 1)
                new[k] = round(min(max(float(n), low), high), 2) if isinstance(n, (int, float)) and n == n else 1
            new["mine"] = [list(t) for t in v.get("mine") or [] if isinstance(t, list) and len(t) == 3 and all(map(ok, t))][:12]
            self.prefs["look"] = new
            write_json(HOME / "prefs.json", self.prefs)
        return self.prefs.get("look") or {}

    def taught(self):
        """Work out again what your ratings mean. Every edit from now on uses it."""
        mine = self.prefs.get("taste") or {}
        taste.NOW = taste.learn(mine.get("notes") or [], mine.get("forgot")) if taste.ON and mine.get("notes") else {}

    def taste_view(self):
        if not taste.ON:
            return None
        notes, plan = (self.prefs.get("taste") or {}).get("notes") or [], self.data["plan"]
        mine = f"{(plan or {}).get('uid')}:"
        return {"learned": taste.NOW, "ratings": len(notes), "rated": {n["key"][len(mine):]: {k: n[k] for k in ("good", "why", "text")} for n in notes if plan and n["key"].startswith(mine)}}

    def rate(self, op, **k):
        """You say what you think about a clip of the edit, or about all of it."""
        if not taste.ON:
            raise ValueError("Ratings are only in the demo.")
        with self.lock:
            mine = self.prefs.setdefault("taste", {})
            notes, plan = mine.get("notes") or [], self.data["plan"]
            if op == "forget":                              # one conclusion, or everything
                mine["forgot"] = {} if k.get("what") == "all" else {**(mine.get("forgot") or {}), str(k["what"]): time.time()}
                notes = [] if k.get("what") == "all" else notes
            else:
                if not plan:
                    raise ValueError("Make an edit first, then rate it.")
                plan.setdefault("uid", f"{time.time():.3f}")
                way = templates.at(self.style(), 0)["approach"]
                if op == "edit":
                    seen, what = {"whole": True, "way": way, "fx": [], "join": "cut"}, "edit"
                else:
                    s = plan["shots"][int(k["i"])]
                    seen, what = {"way": way, "fx": sorted({c["fx"] for c in s["cues"] if c["fx"] != "drift"}), "join": s["trans"]["kind"].split()[0], "tempo": s.get("tempo"),
                                  "style": self.data["settings"]["style"]}, s["media"]
                notes = taste.note(notes, f"{plan['uid']}:{what}", k.get("good"), k.get("why") or [], seen, k.get("text") or "")
            mine["notes"] = notes
            write_json(HOME / "prefs.json", self.prefs)
            self.taught()
            self.data["stale"] = bool(plan)
            self.changed()

    def library(self):
        lib, broken = templates.load()
        fav = set(self.prefs["favourites"])
        return {"templates": [{**{k: t[k] for k in templates.INFO}, "mine": t["mine"], "favourite": t["id"] in fav, "values": t["values"]}
                              for t in lib.values()], "broken": broken, "defaults": dict(templates.SLIDERS), "numbers": {k: v for k, v in templates.NUMBERS.items()},
                "words": {k: list(v) for k, v in templates.WORDS.items()}, "cuts": list(templates.CUTS), "picks": dict(fx.PICKS),
                "blurs": [{"id": k, "name": v["name"], "about": v["about"], "mine": bool(v.get("mine"))} for k, v in self.blurs().items()]}

    def template(self, op, **k):
        lib = templates.load()[0]
        if op == "import":
            return {"id": templates.save({**json.loads(k["text"]), "id": None} if isinstance(k["text"], str) else k["text"])}
        if op == "save":
            t = k["template"]
            if t.get("id") in lib and lib[t["id"]]["mine"]:
                t["version"] = lib[t["id"]]["version"] + 1
            elif t.get("id") in lib:
                t["id"] = None
            new = templates.save(t)
            with self.lock:
                self.changed()
            return {"id": new}
        t = lib.get(k["id"])
        if not t:
            raise ValueError("That template no longer exists.")
        if op == "favourite":
            f = self.prefs["favourites"]
            f.remove(t["id"]) if t["id"] in f else f.append(t["id"])
            write_json(HOME / "prefs.json", self.prefs)
        elif op == "duplicate":
            return {"id": templates.save({**t, "id": None, "name": t["name"][:50] + " copy", "category": "Mine", "version": 1})}
        elif op == "delete":
            if not t["mine"]:
                raise ValueError("Built-in templates stay. You can duplicate and change them.")
            if self.data["settings"]["style"] == t["id"]:
                raise ValueError("This template is in use. Choose another one first.")
            (templates.MINE / f"{t['id']}.json").unlink(missing_ok=True)
            if t["id"] in self.prefs["favourites"]:         # a later style with the same name starts fresh
                self.prefs["favourites"].remove(t["id"])
                write_json(HOME / "prefs.json", self.prefs)
        with self.lock:
            self.rev += 1
        return {}

    def clear_cache(self):
        if self.job and self.job["running"]:
            raise ValueError("Wait for the current job first.")
        n = 0
        for f in (HOME / "cache").rglob("*"):
            if f.is_file():
                try:
                    n += f.stat().st_size
                    f.unlink()
                except OSError:
                    pass
        self.preview = None
        with self.lock:
            self.rev += 1
        return {"mb": round(n / 1e6)}

    def example(self, key):
        """A few seconds of one effect on your own clips, made when you ask for it."""
        self.show.set()                                     # you clicked on another one: the one before is not needed any more
        with self.showing:
            self.show.clear()
            with self.lock:
                if self.job and self.job["running"] and not self.job.get("yields"):
                    raise ValueError(f"{self.job['name']} is running. The effects can be shown when it is done.")
                plan, media, music, look = copy.deepcopy(self.data["plan"]), copy.deepcopy(self.data["media"]), self.data["music"], self.style()
            try:
                return example.make(key, plan, media, music, look, HOME / "cache" / "examples", self.show).name
            except render.Cancelled:
                raise ValueError("Another effect was chosen.") from None

    def example_file(self, name):
        file = HOME / "cache" / "examples" / Path(name).name
        if file.suffix != ".mp4" or not file.is_file():
            raise ValueError("This example is no longer there.")
        return file

    def edits(self):
        """Your finished videos, newest first."""
        out = []
        for d in (HOME / "exports", *(Path(x) for x in (os.environ.get("PANKOO_EXPORTS") or "").split("|") if x)):
            try:
                for f in d.iterdir():
                    if f.suffix.lower() == ".mp4" and ".part" not in f.name and f.stat().st_size:
                        out.append({"name": f.stem, "path": str(f), "mb": round(f.stat().st_size / 2 ** 20, 1), "at": f.stat().st_mtime})
            except OSError:
                continue
        return sorted(out, key=lambda e: -e["at"])[:300]

    def edit_file(self, path):
        """Only a video that is in the list can be opened."""
        if not any(e["path"] == path for e in self.edits()):
            raise ValueError("This edit is no longer there.")
        return path

    def edit_thumb(self, path):
        path = self.edit_file(path)
        f = self.cache_path(path, f"edit 400 {os.path.getmtime(path):.0f}").with_suffix(".jpg")
        for at in ("4", "0"):                               # a very short video has no fourth second
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-ss", at, "-i", path, "-frames:v", "1", "-vf", "scale=400:-2", str(f)], **NOWIN)
        return f

    def thumb(self, mid, t):
        m = self.clip(mid)
        f = self.cache_path(m["path"], f"thumb 400 {t:.2f}").with_suffix(".jpg")
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", m["path"], "-frames:v", "1",
                            "-vf", "scale=400:-2", str(f)], **NOWIN)
        return f

    # ---------- files ----------

    def save(self, name):
        name = re.sub(r"[^\w .\-]", "", name).strip(" .")[:60]
        if not name:
            raise ValueError("Give the project a name.")
        with self.lock:
            self.data["name"] = name
            write_json(HOME / "projects" / f"{name}.json", self.data)
            self.changed()

    def names(self):
        return sorted(p.stem for p in (HOME / "projects").glob("*.json") if p.stem != "autosave")

    def open(self, name=None):
        if self.job and self.job["running"]:
            raise ValueError("Wait for the current job, or cancel it.")
        with self.lock:
            if name is None:
                self.data = blank()
            else:
                if name not in self.names():
                    raise ValueError("That project does not exist.")
                self.data = upgrade(json.loads((HOME / "projects" / f"{name}.json").read_text("utf8")))
            self.undo, self.redo, self.preview, self.report, self.message = [], [], None, None, ""
            self.changed()
            gone = [m["name"] for m in self.data["media"] if not Path(m["path"]).exists()]
        if gone:
            raise ValueError("These recordings have moved or been deleted: " + ", ".join(gone))
