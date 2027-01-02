"""Render a plan. Every shot is an independent piece that is cached and rendered in
parallel; the finished file joins them without encoding anything twice."""
import hashlib
import json
import math
import os
import queue
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import blur, gpu, planner, pool, shape, templates
from .effects import Painter, Shutter, Smear, frame_state, aim, grade_tables, in_front, portal, reveal, stack, visible
from .media import NOWIN, SR, MediaError, ahead, frames, hardware, probe, run, tool, whole

ENGINE = 47                                                 # raise when rendered pictures change
# name: (x264/x265 quality, graphics card quality, megabit per second for H.264 at 1080p60)
# original: looks the same as the recording also enlarged (measured on gameplay at 1080p120: VMAF 96 to 99.7, less than 1 below master) at less than half the size of master
QUALITY = {"master": (13, 14, 150.0), "original": (16, 21, 90.0), "max": (16, 19, 28.0), "high": (19, 23, 17.0), "balanced": (21, 26, 12.0), "small": (25, 31, 6.0)}
CODEC = {"h264": ("h264_nvenc", "libx264", 1.0), "h265": ("hevc_nvenc", "libx265", 0.62), "av1": ("av1_nvenc", "libsvtav1", 0.52)}


def audio_kbit(export):
    """The sound is a hundredth of the file: no reason to save on it, unless the file has to be small."""
    return 320 if export.get("quality", "original") in ("master", "original") else 192


class Cancelled(Exception):
    pass


def out_size(export, media):
    first = media[0]
    ratio = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1, "4:5": 4 / 5}.get(export.get("aspect"), first["width"] / first["height"])
    short = int(export.get("height") or 0) or min(first["width"], first["height"])
    w, h = (short * ratio, short) if ratio >= 1 else (short, short / ratio)
    return int(round(w / 2)) * 2, int(round(h / 2)) * 2


def bitrate(export, w, h, seconds):
    """Megabit per second to aim for."""
    if export.get("quality") == "custom":
        total = float(export.get("max_mb") or 50) * 8 * 0.90     # room for the container
        return max(0.8, total / max(seconds, 1) - audio_kbit(export) / 1000)
    q = QUALITY.get(export.get("quality"), QUALITY["original"])[2]
    fps = float(export.get("fps") or 60)
    return q * CODEC[export.get("codec", "h264")][2] * (w * h / 2073600) ** 0.75 * (fps / 60) ** 0.6


def settle(export, media):
    """Frames per second 0 means: like the recordings, up to 120."""
    if float(export.get("fps") or 0):
        return export
    most = max((m.get("fps") or 60 for m in media), default=60)
    return {**export, "fps": 120 if most >= 100 else 60 if most >= 45 else 30}


def estimate(export, media, seconds):
    export = settle(export, media)
    w, h = out_size(export, media)
    top = (bitrate(export, w, h, seconds) + audio_kbit(export) / 1000) * seconds / 8
    learned = min(max(float(export.get("size_factor") or 0.55), 0.3), 1.1) if export.get("quality") != "custom" else 0.95
    return {"mb": round(top * learned, 1), "limit_mb": round(top * 1.15 + 0.2, 1), "width": w, "height": h}


BUFFER = 0.35                                               # seconds of bits an encoder may spend ahead


def encoder_args(export, w, h, seconds, piece=None):
    """piece: length of the shot this is for. Every shot is a file of its own and starts with a full bit buffer, so a
    short one would come out far over the target. Its rate is lowered by what the buffer adds."""
    enc, codec = hardware()["encoders"], export.get("codec", "h264")
    gpu, cpu, _ = CODEC[codec]
    rate, custom = bitrate(export, w, h, seconds), export.get("quality") == "custom"
    crf, cq, _ = QUALITY.get(export.get("quality"), QUALITY["original"])
    fair = piece / (piece + BUFFER) if piece else 1.0
    k = lambda x: f"{int(rate * fair * x * 1000)}k"
    if gpu in enc and export.get("gpu", True):
        # original has bits to spare: the quick way is twice as fast there and looks the same (VMAF 0.1 apart)
        preset, passes = {"master": ("p6", "fullres"), "original": ("p4", "disabled")}.get(export.get("quality"), ("p5", "qres"))
        args = ["-c:v", gpu, "-preset", preset, "-tune", "hq", "-rc", "vbr", "-multipass", passes, "-b:v", k(1), "-maxrate", k(1.04),
                "-bufsize", k(BUFFER), "-spatial-aq", "1", "-temporal-aq", "1", "-rc-lookahead", "24"]
        if codec == "h264":
            args += ["-profile:v", "high", "-bf", "3", "-b_ref_mode", "middle"]
        if not custom:
            args += ["-cq", str(cq)]                        # calm shots may use less than the limit
        used = gpu
    else:
        if cpu not in enc:
            raise MediaError(f"No working {codec} encoder on this computer.")
        preset = {"libsvtav1": "8"}.get(cpu, export.get("preset", "medium" if cpu == "libx264" else "fast"))
        args = ["-c:v", cpu, "-preset", preset]
        if custom:
            args += ["-b:v", k(1)] + ([] if cpu == "libsvtav1" else ["-maxrate", k(1.04), "-bufsize", k(BUFFER)])
        else:
            args += ["-crf", str(crf + (11 if codec == "av1" else 2 if codec == "h265" else 0))]
            if cpu != "libsvtav1":
                args += ["-maxrate", k(1.0), "-bufsize", k(BUFFER)]
        if cpu == "libx264":
            args += ["-profile:v", "high"]
        if cpu == "libx265":
            args += ["-x265-params", "log-level=error"]
        used = cpu
    return args + (["-tag:v", "hvc1"] if codec == "h265" else []), used


def take(m, src, n, fps, hw):
    """n frames of a recording at 1.0x, beginning at `src`. Frame k shows the recording at src + k / fps."""
    grid = m["grid_fps"]
    first = int(round(src * grid))
    ratio = grid / fps
    if abs(ratio - round(ratio)) < 1e-6 and ratio >= 1:
        r = int(round(ratio))
        last, k = None, 0
        for f in frames(m, first / grid, (n * r + 2) / grid, hw=hw, every=r):
            last, k = f, k + 1
            yield f
            if k == n:
                return
        if last is None or n - k > 3:
            raise MediaError(f"{m['name']}: the recording ends too early at {src:.2f} s.")
        for _ in range(n - k):                              # at most three frames at the very end of a file
            yield last
        return
    stream, at, cur = frames(m, first / grid, n / fps + 4 / grid, hw=hw), -1, None
    for k in range(n):                                      # other rates: the nearest real frame
        want = int(round(k * ratio))
        while at < want:
            f = next(stream, None)
            if f is None:
                break
            cur, at = f, at + 1
        if cur is None:
            raise MediaError(f"{m['name']}: no picture at {src:.2f} s.")
        yield cur
    stream.close()


def between(a, b, u, flow):
    """The picture a fraction u after a: both real frames are moved along the measured motion and mixed."""
    u, (h, w) = float(u), a.shape[:2]
    size = (w // 4, h // 4)
    ga, gb = (cv2.cvtColor(cv2.resize(x, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for x in (a, b))
    f = flow.calc(ga, gb, None)
    f = cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.5), (w, h)) * 4
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    p = cv2.remap(a, x - f[..., 0] * u, y - f[..., 1] * u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    q = cv2.remap(b, x + f[..., 0] * (1 - u), y + f[..., 1] * (1 - u), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if float(cv2.absdiff(p, q).mean()) > 9:                 # an explosion or a cut: no honest picture in between
        return a if u < 0.5 else b
    out = cv2.addWeighted(p, 1 - u, q, u, 0)
    x0, x1, y0 = int(0.335 * w), int(0.665 * w), int(0.865 * h)
    out[y0:, x0:x1] = (a if u < 0.5 else b)[y0:, x0:x1]     # hearts and hotbar are never mixed
    return out


def runs_of(idx):
    """Frame numbers in order -> [[first, last, step], ...] that contain all of them. Where the steps change all the time, every frame is taken."""
    out, i = [], 0
    while i < len(idx):
        j, step = i + 1, idx[i + 1] - idx[i] if i + 1 < len(idx) else 1
        while j + 1 < len(idx) and idx[j + 1] - idx[j] == step:
            j += 1
        j = min(j, len(idx) - 1)
        if step > 1 and j - i >= 5:
            out.append([idx[i], idx[j], step]); i = j + 1
        elif out and out[-1][2] == 1 and idx[i] - out[-1][1] <= 8:
            out[-1][1] = idx[i]; i += 1
        else:
            out.append([idx[i], idx[i], 1]); i += 1
    return out if len(out) <= 40 else [[idx[0], idx[-1], 1]]


def footage(m, shot, t, n, fps, hw):
    """n frames of a shot from song time t on. Real speed takes real frames; slowed parts get pictures in between where
    the recording has none."""
    rate = shot.get("rate")
    times = planner.source_time(shot, t + np.arange(n) / fps)
    if not rate or np.abs(planner.speed_at(shot, t + np.arange(n) / fps) - 1).max(initial=0) < 1e-6:
        yield from take(m, float(times[0]) if n else 0.0, n, fps, hw)
        return
    grid, speed = m["grid_fps"], planner.speed_at(shot, t + np.arange(n) / fps)
    at = np.maximum(times * grid, 0)
    real = np.where(speed > 0.999)[0]
    if len(real):                                           # real-speed frames sit exactly on recorded ones
        at = np.maximum(at + np.round(at[real[0]]) - at[real[0]], 0)
    first = int(at[0])
    plan = []                                               # per picture: the recorded frame, or the two it lies between
    for want, v in zip(at, speed):
        i = int(want + 1e-4)
        u = want - i
        plan.append((i + (u >= 0.5), None, 0.0) if v > 0.999 or u < 0.12 or u > 0.88 else (i, i + 1, u))
    runs = runs_of(sorted({x - first for i, j, _ in plan for x in (i, j) if x is not None}))
    stream = frames(m, first / grid, (at[-1] - first + 4) / grid, hw=hw, runs=runs)
    comes, have, last = iter([x for a, b, s in runs for x in range(a, b + 1, s)]), {}, None
    flow, newest = None, None

    def frame(x):
        """Recorded frame x. Past the end of the file the last one stays."""
        nonlocal newest
        while x not in have and (k := next(comes, None)) is not None:
            f = next(stream, None)
            newest = f if f is not None else newest
            if newest is None:
                raise MediaError(f"{m['name']}: no picture at {(first + x) / grid:.2f} s.")
            have[k] = newest
        return have[x]
    try:
        for i, j, u in plan:
            p = frame(i - first)
            q = frame(j - first) if j is not None else None
            for x in [x for x in have if x < i - first]:
                del have[x]
            if q is None:
                yield p
                continue
            key = (i, round(u, 3))
            if last is None or last[0] != key:              # time stands still in a freeze: the same picture again
                flow = flow or cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
                last = (key, between(p, q, u, flow))
            yield last[1]
    finally:
        stream.close()


def shutter_for(style, fps, grid, plain=False):
    """The motion blur you chose, or None."""
    amount = style.get("blur", 0)
    if amount < 0.02 or plain:
        return None
    dt, spec = max(1 / fps, 1 / grid), style.get("blur_spec")
    return blur.Streak(spec, amount, dt) if spec else Shutter(amount, dt)


class Feeder:
    """Hands pictures to the encoder from a thread of its own, so the next one can be painted meanwhile."""

    def __init__(self, pipe):
        self.pipe, self.box, self.error = pipe, queue.Queue(4), None
        self.thread = threading.Thread(target=self.go, daemon=True)
        self.thread.start()

    def go(self):
        while (x := self.box.get()) is not None:
            if self.error is None:
                try:
                    self.pipe.write(x)
                except (OSError, ValueError) as e:          # keep emptying the box, or the painter would wait for ever
                    self.error = e

    def put(self, x):
        if self.error is not None:
            raise BrokenPipeError
        self.box.put(x)

    def close(self):
        self.box.put(None)
        self.thread.join()
        if self.error is not None:
            raise BrokenPipeError
        self.pipe.close()


def segment(job, progress=None):
    """Runs in a worker process: decode, paint and encode one shot."""
    s, nxt, m, style = job["shot"], job["next"], job["info"], job["style"]
    fps, n, k0, t0 = job["fps"], job["frames"], job["first"], job["t0"]
    w, h = job["size"]
    target = Path(job["target"])
    gpu.ON = job["hw"]
    painter = Painter((m["width"], m["height"]), (w, h), job["framing"])
    style = graded(style, s)
    table = grade_tables(m["levels"], style)
    plain, tr, smear = job["plain"], s["trans"], None
    if tr["kind"] == "smear" and job.get("before") and not plain:
        b = job["before"]
        b["style"] = graded(b["style"], b["shot"])
        old = next(footage(b["info"], b["shot"], b["shot"]["end"] - 1 / fps, 1, fps, False))
        tone = shutter_for(b["style"], fps, b["info"]["grid_fps"])
        old = tone.tone(old) if hasattr(tone, "tone") else old
        p = Painter((b["info"]["width"], b["info"]["height"]), (w, h), job["framing"])
        state = frame_state(b["shot"]["end"] - 1 / fps, b["shot"], {"trans": {"kind": "cut", "power": 0}}, b["style"])      # not None: that is the end of the edit, which is black
        smear = Smear(p.draw(old, state, b["style"], grade_tables(b["info"]["levels"], b["style"]), k0 - 1, b["info"]["levels"]).copy(),
                      style["span"], tr["power"] * min(style["trans"], 1))
    shutter = shutter_for(style, fps, m["grid_fps"], plain)
    under, form = None, None
    if tr["kind"].split()[0] in planner.OVERLAP and job.get("before") and not plain:
        b = job["before"]
        b["style"] = graded(b["style"], b["shot"])
                                                          # the clip before goes on under this one for a moment
        bs, bm = b["shot"], b["info"]
        count = min(int(round(tr["span"] * fps)), n)
        moving = min(count, max(1, int(tr.get("hold", 9) * fps)))      # after that an inventory opens or the recording ends: the last good picture stays
        form, rest = None, None
        if tr["kind"] == "portal" and tr.get("looked"):
            form = shape.stood(m["path"], planner.src_start(s), tr["at"]) if tr.get("at") else shape.spot(m["path"], planner.src_start(s), tr["looked"])
        if form is not None:                                # the clip stands still on the picture it goes on with afterwards
            rest = next(iter(footage(m, s, t0 + (k0 + count) / fps, 1, fps, job["hw"])), None)
            form = form if rest is None else (form[0], shape.full(shape.fit(form[4], form[1], rest), rest), form[2], form[3])
        under = {"n": count, "moving": moving, "taken": 0, "take": ahead(footage(bm, bs, t0 + k0 / fps, moving, fps, job["hw"])), "painter": Painter((bm["width"], bm["height"]), (w, h), job["framing"]),
                 "table": grade_tables(bm["levels"], b["style"]), "levels": bm["levels"], "shot": bs, "style": b["style"],
                 "shutter": shutter_for(b["style"], fps, bm["grid_fps"])}
    slides = []                                             # clips that are only seen for a moment in between, see director.slides
    for x, xm in zip((tr.get("slides") or []) if under else [], job.get("slides") or []):
        first, count = int(round(x["t"] * fps)), int(round(x["len"] * fps))
        xs = {**s, "src": x["src"], "start": s["start"] + x["t"], "end": s["start"] + x["t"] + x["len"], "cues": [], "trans": {"kind": "cut", "power": 0}}
        xs.pop("rate", None)
        slides.append({"first": first, "last": first + count, "raw": None, "take": ahead(footage(xm, xs, t0 + k0 / fps + x["t"], count, fps, job["hw"])), "shot": xs, "levels": xm["levels"],
                       "painter": Painter((xm["width"], xm["height"]), (w, h), job["framing"]), "table": grade_tables(xm["levels"], style), "shutter": shutter_for(style, fps, xm["grid_fps"])})
    tail = None                                             # the closing picture, see director.closing
    if s.get("front") and job.get("front") and not plain:
        x, xm = s["front"], job["front"]
        first, stop = (math.ceil((x[q] - t0) * fps - 1e-6) - k0 for q in ("t", "still"))
        xs = {**s, "src": x["src"], "start": x["t"], "end": x["still"] + 0.1, "cues": [], "trans": {"kind": "cut", "power": 0}}
        xs.pop("rate", None), xs.pop("front")
        tail = {"first": first, "stop": stop, "shot": xs, "levels": xm["levels"], "pic": None, "mask": None, "take": ahead(footage(xm, xs, t0 + (k0 + first) / fps, 1 if x.get("one") else stop - first + 1, fps, job["hw"])), "raw": None,
                "painter": Painter((xm["width"], xm["height"]), (w, h), job["framing"]), "table": grade_tables(xm["levels"], style)}

        def outline(now):
            """The enemy on the picture `now`, placed like the picture itself."""
            form = shape.stood(xm["path"], x["src"], x["at"])
            if form is None:
                return np.zeros((h, w), np.float32)
            m1 = form[1] if now is None else shape.full(shape.fit(form[4], form[1], now), now)
            m1 = cv2.resize(np.float32(m1 > 0), (xm["width"], xm["height"]), interpolation=cv2.INTER_LINEAR)
            return cv2.GaussianBlur(cv2.warpAffine(m1, tail["painter"].matrix(1, 0, 0, 0), (w, h), flags=cv2.INTER_LINEAR), (0, 0), h / 900)
        tail["seen"] = tail["mask"] = outline(None)
    part = target.with_suffix(f".{os.getpid()}.part.mp4")
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(
            [tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-vf", "format=gbrp,zscale=m=709:r=limited:c=left:f=bicubic:param_a=0:param_b=0.6:d=none,format=yuv420p", *job["encoder"],
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
             "-g", str(int(fps * 3)), "-video_track_timescale", "90000", str(part)],
            stdin=subprocess.PIPE, stderr=log, **NOWIN)
        feeder, source = Feeder(p.stdin), ahead(footage(m, s, t0 + k0 / fps, n, fps, job["hw"]))
        try:
            for k, img in enumerate(source):
                t = t0 + (k0 + k) / fps
                state = frame_state(t, s, nxt, style)
                img = shutter.step(img) if shutter else img
                if under and form is not None and rest is not None and k < under["n"]:
                    img = rest
                sliding = under and k < under["n"] and tr["kind"] == "stack"
                if sliding:
                    enters = [x["t"] for x in tr.get("slides") or []] + [tr.get("last", 0.0)]
                    how = (enters, (k + 1) / fps, tr.get("grow", max(tr["span"] - 0.3, 0.2)), under["moving"] >= 0.3 * min(under["n"], fps * (enters[1] if len(enters) > 1 else 9)))
                    seen = visible(*how)
                out = painter.draw(img, state, style, table, k0 + k, m["levels"], plain) if not sliding or seen[-1] else None
                if smear and t - s["start"] < style["span"]:
                    out = np.ascontiguousarray(smear.step(out, t - s["start"]).astype(np.uint8))
                if under and k < under["n"]:
                    u = under
                    want = k + 1
                    ends = u["n"] if tr["kind"] != "stack" else min(u["n"], int(fps * (([x["t"] for x in tr.get("slides") or []] + [tr.get("last", 0.0)] + [9.0])[1] + 0.2)))      # of a stack it is only seen until the second clip has slid in
                    if u["moving"] < ends:                  # little footage left: it gets slower and never stands still
                        want = math.ceil(u["moving"] * (1 - (1 - min((k + 1) / ends, 1)) ** min(ends / u["moving"], 2)))
                    while u["taken"] < min(want, u["moving"]):
                        raw, u["taken"] = next(u["take"]), u["taken"] + 1
                        raw = u["shutter"].step(raw) if u["shutter"] else raw
                    if sliding and not seen[0]:
                        old = None
                    elif k < u["moving"] or form is not None or "hold" in tr:
                        old = raw
                        old = u["painter"].draw(old, frame_state(t, u["shot"], {"trans": tr}, u["style"]), u["style"], u["table"], k0 + k, u["levels"])
                    if tr["kind"] == "stack":
                        ims = [old]
                        for x, there in zip(slides, seen[1:]):
                            if x["first"] <= k < x["last"]:
                                x["raw"] = next(x["take"])
                                x["raw"] = x["shutter"].step(x["raw"]) if x["shutter"] else x["raw"]
                                x["seen"] = None if not there else x["painter"].draw(x["raw"], frame_state(t, x["shot"], None, style), style, x["table"], k0 + k, x["levels"]).copy()
                            ims.append(x.get("seen"))
                        out = np.ascontiguousarray(stack([*ims, out], *how))
                    elif form is not None:
                        out = np.ascontiguousarray(portal(old, out, form[1], (k + 1) / (u["n"] + 1), 1 / (u["n"] + 1), form[3]))
                    else:
                        out = np.ascontiguousarray(reveal(old, out, tr["kind"], (k + 1) / (u["n"] + 1), span=tr["span"]))
                if tail and k >= tail["first"]:
                    raw = next(tail["take"], tail["raw"]) if k <= tail["stop"] else None
                    if raw is not None:
                        tail["raw"] = raw
                        tail["pic"] = tail["painter"].draw(raw, frame_state(t, tail["shot"], {"trans": {"kind": "cut", "power": 0}}, style), style, tail["table"], k0 + k, tail["levels"]).copy()
                        if k == tail["stop"]:
                            tail["mask"] = outline(raw)
                    if k <= tail["stop"]:
                        out = np.ascontiguousarray(cv2.warpAffine(tail["pic"], aim(tail["seen"], (k - tail["first"]) / max(tail["stop"] - tail["first"], 1)), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
                    else:
                        out = np.ascontiguousarray(in_front(tail["pic"], tail["mask"], aim(tail["seen"], 1), t - s["front"]["still"], t - s["front"]["out"]))
                feeder.put(out)
                if progress and k % 5 == 0:
                    progress(k / n)
            feeder.close()
            if p.wait():
                raise BrokenPipeError
        except (BrokenPipeError, OSError) as e:
            p.kill(); p.wait()
            log.seek(0)
            part.unlink(missing_ok=True)
            raise MediaError(f"The encoder stopped: {log.read().decode('utf8', 'replace')[-400:] or e}") from None
        except BaseException:
            p.kill(); p.wait()
            part.unlink(missing_ok=True)
            raise
        finally:
            feeder.box.put(None)                            # ends its thread, also after an error
            source.close()
            if under:
                under["take"].close()
            if tail:
                tail["take"].close()
    os.replace(part, target)
    return {"file": str(target), "bytes": target.stat().st_size}


def graded(style, shot):
    """The contrast of one shot: calm parts of the song are softer, hard parts stronger, as far as the style wants it."""
    _, contrast = shot.get("grade") or (1.0, 0.0)
    return {**style, "contrast": style["contrast"] + contrast * style.get("paint", 1.0)}


def jobs_for(plan, media, music, look, export, folder, plain):
    export = settle(export, media)
    by_id = {m["id"]: m for m in media}
    w, h = out_size(export, media)
    fps, t0, L = float(export.get("fps") or 60), plan["music_start"], plan["length"]
    total = int(round(L * fps))
    hw = hardware()["nvdec"] and export.get("gpu", True)

    def slim(m):
        out = {k: m[k] for k in ("path", "name", "width", "height", "grid_fps", "matrix", "levels", "duration", "id")}
        fit = max(w / m["width"], h / m["height"])
        if export.get("draft") and fit < 0.7:               # a small preview reads the recording at its own size
            out.update(width=round(m["width"] * fit / 2) * 2, height=round(m["height"] * fit / 2) * 2)
        return out
    styles = [templates.at(look, (s["start"] - t0) / L, i) for i, s in enumerate(plan["shots"])]
    edges = [int(round((s["start"] - t0) * fps)) for s in plan["shots"]] + [total]
    out = []
    for i, s in enumerate(plan["shots"]):
        nxt = plan["shots"][i + 1] if i + 1 < len(plan["shots"]) else None
        m = by_id[s["media"]]
        encoder, name = encoder_args(export, w, h, L, (edges[i + 1] - edges[i]) / fps)
        st = os.stat(m["path"])
        job = {"kind": "render", "shot": s, "next": nxt and {"trans": nxt["trans"]}, "info": slim(m), "style": styles[i], "fps": fps,
               "frames": edges[i + 1] - edges[i], "first": edges[i], "t0": t0, "size": [w, h], "framing": export.get("framing", "crop"),
               "plain": plain, "encoder": encoder, "hw": bool(hw)}
        if s["trans"]["kind"].split()[0] in ("smear", *planner.OVERLAP) and i:
            p = plan["shots"][i - 1]
            job["before"] = {"shot": p, "info": slim(by_id[p["media"]]), "style": styles[i - 1]}
            job["slides"] = [slim(by_id[x["media"]]) for x in s["trans"].get("slides") or []]
        if s.get("front"):
            job["front"] = slim(by_id[s["front"]["media"]])
        quiet = ("breath", "music", "sfx", "game", "duck", "riser", "sound", "pickiness")      # these never change the picture
        slim_job = {**job, "style": {k: v for k, v in job["style"].items() if k not in quiet}}
        key = json.dumps([ENGINE, slim_job, st.st_size, st.st_mtime_ns], sort_keys=True)
        job["target"] = str(folder / f"{hashlib.sha1(key.encode()).hexdigest()}.mp4")
        out.append(job)
    return out, name, total, fps, (w, h), bool(hw)


def work(job):
    """How much there is to do for a shot, in pictures: while two clips are seen, both are drawn."""
    tr = job["shot"]["trans"]
    return job["frames"] + (2 * tr.get("span", 0) * job["fps"] if job.get("before") else 0) + sum(x["len"] * job["fps"] for x in tr.get("slides") or [])


def prune(folder, limit=6e9):
    files = sorted(folder.glob("*.mp4"), key=lambda f: f.stat().st_mtime)
    size = sum(f.stat().st_size for f in files)
    while files and size > limit:
        f = files.pop(0)
        size -= f.stat().st_size
        f.unlink(missing_ok=True)


def render(plan, media, music, look, export, target, cancel=None, progress=None, plain=False, cache=None, workers=None):
    from . import sound                                     # not at the top: the workers that draw the pictures start twice as fast without it
    export = settle(export, media)
    began = time.time()
    before = planner.require(plan, media, music, look)      # speed, repeats, gaps, desktop: nothing gets past this
    by_id = {m["id"]: m for m in media}
    for s in plan["shots"]:
        if not Path(by_id[s["media"]]["path"]).exists():
            raise MediaError(f"The original recording is missing: {by_id[s['media']]['path']}")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if any(target.resolve() == Path(m["path"]).resolve() for m in media + [music]):
        raise MediaError("The export would overwrite an original file. Choose another name.")
    holder = None if cache else tempfile.TemporaryDirectory()
    folder = Path(cache or holder.name)
    folder.mkdir(parents=True, exist_ok=True)
    stages, clock = {}, time.time()
    try:
        jobs, enc, total, fps, (w, h), hw = jobs_for(plan, media, music, look, export, folder, plain)
        fresh = [j for j in jobs if not Path(j["target"]).exists()]
        todo = sum(j["frames"] for j in fresh)
        done = [0.0] * len(fresh)

        def step(i, p):
            done[i] = p * fresh[i]["frames"]
            d, el = sum(done), time.time() - clock
            if progress and todo:
                progress(d / todo, el / max(d, 1) * (todo - d), d / max(el, 0.1))
        with ThreadPoolExecutor(1) as side:                 # the sound is mixed while the pictures are made
            mixed = side.submit(sound.mix, plan, media, music, look, cancel)
            if fresh:
                fresh.sort(key=lambda j: -work(j))          # the most work first keeps the cores busy to the end
                pool.run(fresh, workers or pool.suggested("render"), cancel, step)
            audio = mixed.result()
        if audio is None or cancel and cancel.is_set():
            raise Cancelled()
        stages["pictures"] = time.time() - clock
        clock = time.time()
        part = target.with_name(target.stem + ".part.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            names = Path(tmp) / "list.txt"
            names.write_text("".join("file '" + Path(j["target"]).resolve().as_posix().replace("'", "'\\''") + "'\n" for j in jobs), "utf8")
            wav = Path(tmp) / "mix.f32"
            audio.tofile(wav)
            run([tool("ffmpeg"), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(names), "-f", "f32le", "-ar", str(SR),
                 "-ac", "2", "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", f"{audio_kbit(export)}k",
                 "-t", f"{total / fps:.6f}", "-movflags", "+faststart", str(part)])
        os.replace(part, target)
        for j in jobs:
            os.utime(j["target"])
        stages["joining"] = time.time() - clock
        clock = time.time()
        report = check(target, w, h, fps, total, audio, export, plan, cancel, look)
        stages["checking"] = time.time() - clock
    finally:
        if holder:
            holder.cleanup()
    if cache:
        prune(folder)
    report["checks"] = before + report["checks"]
    report.update(ok=all(i["ok"] for i in report["checks"]), encoder=enc, hardware_decode=hw, seconds=round(time.time() - began, 1),
                  render_fps=round(todo / max(stages.get("pictures", 1), .1), 1), reused=len(jobs) - len(fresh), shots=len(jobs), file=str(target),
                  megabytes=round(target.stat().st_size / 1e6, 1), stages={k: round(v, 1) for k, v in stages.items()})
    return report


def flashes(light, fps, step=25):
    """Times at which the whole picture got clearly brighter. One rise counts once, over however many frames it is spread (at most a tenth of a second)."""
    out, low, high, up, reach = [], [], 0.0, False, max(1, int(round(fps / 10)))
    for i, x in enumerate(light):
        if up:
            high = max(high, x)
            if x < high - 0.6 * step:                       # it fell again: the next rise is a new flash
                up, low = False, [x]
        else:
            low = (low + [x])[-reach - 1:]
            if x - min(low) > step:
                out.append(i / fps); up, high = True, x
    return np.array(out)


def check(path, w, h, fps, total, audio, export, plan, cancel=None, look=None):
    """Decode the finished file and measure it."""
    from . import critic
    items = []
    add = lambda name, ok, note: items.append({"name": name, "ok": bool(ok), "note": note})
    info = probe(path)
    add("Size and frame rate", info["width"] == w and info["height"] == h and abs(info["fps"] - fps) < 0.05,
        f"{info['width']}x{info['height']} at {info['fps']:g} fps")
    eye, skip = critic.Eye(), max(1, round(fps / critic.RATE))
    n, bright, blown, prev, still, worst = 0, [], [], None, 0, 0
    for f in ahead(whole({**info, "grid_fps": fps}, fps, (160, 90), bool(hardware()["nvdec"]), cancel), 90):
        if n % skip == 0:
            eye.see(n / fps, f)
        g = f.mean(2, dtype=np.float32)
        bright.append(g.mean())
        blown.append((f.min(2) > 248).mean())
        still = still + 1 if prev is not None and np.abs(g - prev).max() < 0.7 else 0
        worst, prev, n = max(worst, still), g, n + 1
    add("Every frame decodes", abs(n - total) <= 1 and abs(info["duration"] - total / fps) < 0.1, f"{n} of {total} frames, {info['duration']:.2f} s")
    b = np.array(bright or [0])
    ups = flashes(b, fps)
    per_s = max([int(((ups >= j) & (ups < j + 1)).sum()) for j in ups] or [0])
    add("Flashing is safe", per_s <= 3, f"at most {per_s} flashes of light in any second")
    add("Picture is not washed out", float(np.mean(np.array(blown or [0]) > 0.35)) < 0.02, f"{np.mean(blown or [0]) * 100:.1f}% of the picture is pure white on average")
    freezes = sum(s.get("tempo") == "freeze" for s in plan["shots"])
    add("No frozen picture", worst <= fps * (0.75 if freezes else 0.35), f"longest still stretch {worst / fps * 1000:.0f} ms" + (f", {freezes} freeze frame planned" if freezes else ""))
    add("Sound does not clip", float(np.abs(audio).max()) < 0.95, f"peak {20 * np.log10(np.abs(audio).max() + 1e-9):.1f} dB")
    size, limit = Path(path).stat().st_size / 1e6, float(export.get("max_mb") or 0)
    if export.get("quality") == "custom":
        add("File size", size <= limit * 1.02, f"{size:.1f} MB, limit {limit:.0f} MB")
    else:
        top = estimate(export, [{"width": w, "height": h}], total / fps)["limit_mb"]
        add("File size", size <= top * 1.05, f"{size:.1f} MB ({size * 8 / max(info['duration'], .1):.1f} Mbit/s)")
    try:                                                    # advice may never stop an export
        advice = critic.advise(eye.table(), critic.loudness(path), float(templates.at(look, 0).get("blur") or 0) if look else 0.0) if n > 60 else []
    except Exception:
        advice = []
    return {"checks": items, "advice": advice}
