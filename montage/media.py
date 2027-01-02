"""FFmpeg access: probing, decoding, audio loading and hardware detection."""
import functools
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

SR = 48000
ROOT = Path(__file__).resolve().parent.parent
NOWIN = {"creationflags": 0x08000000} if os.name == "nt" else {}   # no console flashes


class MediaError(RuntimeError):
    pass


@functools.lru_cache(None)
def tool(name):
    exe = name + (".exe" if os.name == "nt" else "")
    home = Path(os.environ.get("MONTAGE_HOME", ROOT))
    for p in (home / "ffmpeg" / exe, ROOT / "ffmpeg" / exe, Path(sys.executable).parent / "ffmpeg" / exe):
        if p.exists():
            return str(p)
    found = shutil.which(name)
    if not found:
        raise MediaError(f"{name} was not found. Unzip Pankoo Edits again, with the ffmpeg folder next to the program." if getattr(sys, "frozen", False) else f"{name} was not found. Run START.bat again to repair the installation.")
    return found


def run(args, **kw):
    r = subprocess.run(args, capture_output=True, **NOWIN, **kw)
    if r.returncode:
        raise MediaError(r.stderr.decode("utf8", "replace").strip()[-600:] or "ffmpeg failed")
    return r.stdout


def _rate(text):
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path):
    data = json.loads(run([tool("ffprobe"), "-v", "error", "-show_format", "-show_streams",
                           "-of", "json", str(path)]))
    v = next((s for s in data["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    a = [s for s in data["streams"] if s["codec_type"] == "audio"]
    info = {"path": str(path), "name": Path(path).name,
            "duration": float(data["format"].get("duration") or 0),
            "bitrate": int(data["format"].get("bit_rate") or 0),
            "audio_tracks": len(a), "video": bool(v)}
    if v:
        nominal, avg = _rate(v.get("r_frame_rate", "0")), _rate(v.get("avg_frame_rate", "0"))
        fps = avg or nominal or 60.0
        w, h = v["width"], v["height"]
        rot = next((abs(int(d["rotation"])) for d in v.get("side_data_list", []) if "rotation" in d), 0)
        if rot in (90, 270):
            w, h = h, w
        # Instant Replay and similar recorders write variable frame rate. Everything
        # downstream uses a constant grid, so pick the common rate just above.
        vfr = bool(nominal and avg and abs(nominal - avg) / max(nominal, avg) > 0.01)
        grid = next((r for r in (24, 25, 30, 50, 60, 90, 120, 144, 165, 240) if r >= fps * 0.985), 240)
        info.update(width=w, height=h, fps=round(fps, 3), vfr=vfr,
                    grid_fps=float(grid if vfr or abs(grid - fps) < 0.1 else round(fps, 3)),
                    codec=v.get("codec_name"),
                    matrix=v.get("color_space") if v.get("color_space") not in (None, "unknown", "gbr")
                    else ("bt709" if h >= 720 else "smpte170m"),
                    hdr=v.get("color_transfer") in ("smpte2084", "arib-std-b67"))
        if v.get("duration"):
            info["duration"] = float(v["duration"])
    return info


def load_audio(path, start=0.0, dur=None, sr=SR, channels=2):
    args = [tool("ffmpeg"), "-v", "error", "-ss", f"{max(start, 0):.6f}"]
    if dur is not None:
        args += ["-t", f"{dur:.6f}"]
    args += ["-i", str(path), "-map", "0:a:0"]
    out = ["-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"]
    try:
        raw = run(args + out)
    except MediaError:                                      # TikTok changes the channel names in the middle of the file
        raw = run(args + ["-af", "channelmap=0|1:stereo"] + out)
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def frames(info, start, dur, fps=None, size=None, hw=False, cancel=None, graph=None, every=1, report=None, runs=None):
    """Yield BGR frames on a constant frame grid beginning exactly at `start` seconds.
    runs: [[first, last, step], ...], only these frames of the grid. The others never leave the decoder, which saves most of the work.
    report: a dict that receives FFmpeg's exit code and what it complained about."""
    fps = fps or info["grid_fps"]
    w, h = size or (info["width"], info["height"])
    matrix = {"bt470bg": "bt601", "smpte170m": "bt601", "bt2020nc": "bt2020"}.get(
        info.get("matrix"), info.get("matrix") or "bt709")
    if matrix not in ("bt709", "bt601", "bt2020", "fcc", "smpte240m"):
        matrix = "bt709"
    vf = f"fps={fps}:start_time=0,scale={w}:{h}:in_color_matrix={matrix}:flags=" + ("area" if size else "bicubic+accurate_rnd+full_chroma_int")
    planes = not size and not graph and matrix == "bt709" and not w % 2 and not h % 2
    if planes:                                              # the same picture as above to within one level, for half of the processor's time
        vf = f"fps={fps}:start_time=0,zscale=w={w}:h={h}:min=709:cin=left:m=gbr:r=full:f=bicubic:param_a=0:param_b=0.6:d=none"
    if graph:                                               # own filter chain, must end at `size`
        vf = f"fps={fps}:start_time=0,{graph}"
    if every > 1:                                           # exactly every n-th recorded frame
        vf = f"fps={fps}:start_time=0,select='not(mod(n\\,{every}))'," + vf.split(",", 1)[1]
    if runs:
        pick = "+".join(f"between(n\\,{a}\\,{b})" + (f"*not(mod(n-{a}\\,{s}))" if s > 1 else "") for a, b, s in runs)
        vf = f"fps={fps}:start_time=0,select='{pick}'," + vf.split(",", 1)[1]
    args = [tool("ffmpeg"), "-v", "error"] + (["-hwaccel", "cuda"] if hw else [])
    # Some recorders change the description of the picture in mid-file. FFmpeg would build the filters anew then, and the new
    # ones fill everything from second 0 with a still picture
    args += ["-reinit_filter", "0", "-ss", f"{max(start, 0):.6f}", "-i", info["path"], "-t", f"{dur:.6f}", "-an", "-sn",
             "-vf", vf, "-fps_mode", "passthrough", "-pix_fmt", "gbrp" if planes else "bgr24", "-f", "rawvideo", "-"]
    log = tempfile.TemporaryFile() if report is not None else None
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log or subprocess.DEVNULL,
                         bufsize=w * h * 3, **NOWIN)
    n = w * h * 3
    try:
        while not (cancel and cancel.is_set()):
            buf = p.stdout.read(n)
            if len(buf) < n:
                if report is not None:                      # the end of the recording, or a decoder that gave up?
                    report["code"] = p.wait()
                    log.seek(0)
                    report["error"] = log.read().decode("utf8", "replace").strip()[-300:]
                break
            if planes:
                g, b, r = np.frombuffer(buf, np.uint8).reshape(3, h, w)
                yield cv2.merge([b, g, r])
            else:
                yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.kill()
        p.wait()
        if log:
            log.close()


def whole(info, fps, size, hw=False, cancel=None, graph=None, note=None):
    """Every frame of a recording. A decoder that stops early is noticed, and the rest is read without the graphics card.
    What cannot be read at all is written into note["missing"] as [from, to] in seconds: never a silent gap."""
    want, n = int(info["duration"] * fps + 1e-6), 0
    slack = max(2, int(0.05 * fps))                         # containers are often a frame or two longer than the picture
    for card in ([True, False, False] if hw else [False, False]):
        start = n / fps
        if n and want - n <= slack:
            break
        end = {}
        for f in frames(info, start, info["duration"] - start, fps, size, card, cancel, graph, report=end):
            n += 1
            yield f
        if cancel and cancel.is_set():
            return
    if want - n > slack and note is not None:
        note["missing"] = [round(n / fps, 3), round(info["duration"], 3)]
        note["why"] = end.get("error") or "the picture ends before the recording does"


def ahead(source, n=6):
    """The same pictures, fetched by a thread of its own while the last one is still being worked on."""
    box, stop = queue.Queue(n), threading.Event()

    def put(x):
        while not stop.is_set():
            try:
                box.put(x, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def fetch():
        try:
            for x in source:
                if not put((x, None)):
                    break
            else:
                put((None, StopIteration()))
        except BaseException as e:
            put((None, e))
        finally:
            source.close()
    t = threading.Thread(target=fetch, daemon=True)
    t.start()
    try:
        while True:
            x, end = box.get()
            if isinstance(end, StopIteration):
                return
            if end is not None:
                raise end
            yield x
    finally:
        stop.set()
        t.join(5)


@functools.lru_cache(None)
def hardware():
    """Actually try each encoder. Being listed by ffmpeg does not mean it works."""
    out = {"cpu_threads": os.cpu_count(), "gpu": None, "encoders": [], "nvdec": False}
    try:
        out["gpu"] = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"]).decode().strip().splitlines()[0]
    except (OSError, MediaError, IndexError):
        pass
    for enc in ("h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264", "libx265", "libsvtav1"):
        try:
            run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=s=640x360:r=30:d=0.2",
                 "-pix_fmt", "yuv420p", "-c:v", enc, "-f", "null", "-"], timeout=30)
            out["encoders"].append(enc)
        except (MediaError, subprocess.TimeoutExpired):
            pass
    if out["gpu"] and "h264_nvenc" in out["encoders"]:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "t.mp4")
            try:
                run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=s=640x360:r=30:d=0.2",
                     "-pix_fmt", "yuv420p", "-c:v", "h264_nvenc", f])
                run([tool("ffmpeg"), "-v", "error", "-xerror", "-hwaccel", "cuda", "-hwaccel_output_format",
                     "cuda", "-i", f, "-f", "null", "-"])
                out["nvdec"] = True
            except MediaError:
                pass
    return out
