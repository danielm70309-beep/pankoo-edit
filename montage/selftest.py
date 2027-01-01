"""Pankoo Edits.exe --selftest: makes a recording and a song, analyses, edits and exports them through the real pipeline
and writes what worked, on which encoder and how fast, to logs/selftest.json."""
import json
import os
import time
import traceback
import wave

import numpy as np

from . import VERSION, media, music, planner, pool, render, templates
from .project import HOME


def footage(path, fps=120, seconds=14):
    """Moving noise is as hard to encode as gameplay. The frame number is drawn in as twelve light or dark blocks."""
    bits = ",".join(f"drawbox=x={500 + 80 * b}:y=500:w=80:h=80:t=fill:color=white:enable='mod(floor(n/{2 ** b}),2)'" for b in range(12))
    media.run([media.tool("ffmpeg"), "-y", "-v", "error", "-f", "lavfi", "-i",
               f"testsrc2=s=1920x1080:r={fps}:d={seconds},noise=alls=9:allf=t,drawbox=x=500:y=500:w=960:h=80:t=fill:color=black,{bits}",
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", str(path)])


def song(path, bpm=140, seconds=40):
    sr, y = 48000, np.zeros(48000 * seconds)
    t = np.arange(9000) / sr
    kick = np.sin(2 * np.pi * np.cumsum(45 + 120 * np.exp(-t / .03)) / sr) * np.exp(-t / .08)
    hat = np.random.default_rng(1).normal(0, 1, 2000) * np.exp(-np.arange(2000) / 300)
    for k in range(int((seconds - 1) * bpm / 60)):
        i = int((0.3 + k * 60 / bpm) * sr)
        y[i:i + 9000] += kick * (1 if k > 32 else .4)
        j = i + int(30 / bpm * sr)
        y[j:j + 2000] += hat[:len(y[j:j + 2000])] * .15
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
        f.writeframes((np.clip(y * .7, -1, 1) * 32767).astype(np.int16).tobytes())


def main():
    out, log = {"version": VERSION, "ok": False}, HOME / "logs" / "selftest.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    folder = HOME / "cache" / "selftest"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        out["hardware"] = media.hardware()
        footage(folder / "clip.mp4"); song(folder / "song.wav")
        m, mus = media.probe(folder / "clip.mp4"), music.analyse(folder / "song.wav")
        t = time.time()
        found = pool.run([{"kind": "analyse", "info": m, "game": "minecraft", "hw": out["hardware"]["nvdec"]}], 1)[0]
        out["analysis_seconds"], out["clip_seconds"] = round(time.time() - t, 1), m["duration"]
        m.update(found, blocked=[], inventory=[], hidden=[], uses=[])
        ms = [{**m, "id": f"t{k}", "sig": None, "events": [{"t": a + d, "type": "crystal", "strength": .7 + d, "conf": .9, "on": True, "id": j, "chain": 1 + j}
                                                               for j, d in enumerate((0, .3))]} for k, a in enumerate((2.0, 6.0, 10.0))]
        look = templates.resolve("kill_impact", {"effects": 0, "shake": 0, "transitions": 0, "slowmo": 0})
        plan = planner.build(ms, mus, look, 12)
        r = render.render(plan, ms, mus, look, {"aspect": "16:9", "height": 1080, "fps": 120, "codec": "h264", "quality": "balanced", "framing": "crop", "gpu": True},
                          folder / "test.mp4")
        out.update({k: r[k] for k in ("encoder", "hardware_decode", "render_fps", "seconds", "megabytes", "ok")}, length=plan["length"])
        out["failed_checks"] = [c for c in r["checks"] if not c["ok"]]
        good = seen = 0                                     # read the frame numbers back: exactly one new recording frame per output frame
        info, last = media.probe(folder / "test.mp4"), None
        cuts = [s["start"] - plan["music_start"] for s in plan["shots"]] + [plan["length"]]
        for n, f in enumerate(media.frames(info, 0, info["duration"], size=(1920, 1080))):
            t = n / 120
            if min(abs(t - c) for c in cuts) < .05 or t > plan["length"] - .5:      # not across a cut, not in the final fade
                last = None
                continue
            code = sum(int(f[530:550, 530 + 80 * b:550 + 80 * b].mean() > 120) << b for b in range(12))
            if last is not None:
                seen += 1
                good += code == last + 1
            last = code
        out["speed_frames_checked"], out["speed_frames_right"] = seen, good
        out["ok"] = bool(not [c for c in out["failed_checks"] if c["name"] != "File size"] and seen > 50 and good >= .99 * seen)
    except Exception:
        out["error"] = traceback.format_exc()[-1500:]
    log.write_text(json.dumps(out, indent=1), "utf8")
    for f in folder.glob("*"):
        try:
            f.unlink()
        except OSError:
            pass
    return 0 if out["ok"] else 1
