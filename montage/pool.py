"""Run jobs in separate worker processes, so every processor core is used and a
cancelled job stops at once. The same program is started with --worker."""
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from .media import ROOT, MediaError, hardware

QUIET = {"creationflags": 0x08000000 | 0x4000} if os.name == "nt" else {}      # no console, and everything else on the PC goes first


def command():
    if getattr(sys, "frozen", False):
        return [sys.executable, "--worker"]
    exe = sys.executable
    if exe.lower().endswith("pythonw.exe"):
        exe = exe[:-5] + ".exe"
    return [exe, str(ROOT / "app.py"), "--worker"]


def suggested(kind):
    n = os.cpu_count() or 2
    n = min(n, 2 * int(os.environ.get("MONTAGE_WORKERS") or n))      # the test suite runs several edits at once
    if kind != "render":
        return max(1, min(n // 2, 8))
    try:                                                    # the card encodes a limited number of videos at once, and a recorder may need one
        most = 7 if float(hardware()["gpu"].split(",")[1]) >= 551 else 5
    except (AttributeError, IndexError, ValueError):
        most = 5
    return max(1, min(n * 7 // 12, most))


def run(jobs, workers, cancel=None, progress=None):
    """jobs: list of dicts. Returns their results in order. progress(job index, 0..1)."""
    results, errors, live = [None] * len(jobs), [], []
    todo, lock = list(enumerate(jobs)), threading.Lock()
    lanes = max(1, min(workers, len(jobs)))
    cores = min(os.cpu_count() or 2, 2 * int(os.environ.get("MONTAGE_WORKERS") or 99))
    threads = str(min(max(1, cores // lanes), 4))           # few shots: each may use more than one core

    def lane():
        p = None
        try:
            while not errors and not (cancel and cancel.is_set()):
                with lock:
                    if not todo:
                        break
                    i, job = todo.pop(0)
                if p is None:
                    env = {**os.environ, "PYTHONIOENCODING": "utf8", "MONTAGE_THREADS": threads}
                    p = subprocess.Popen(command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, encoding="utf8", env=env, cwd=str(Path(ROOT)), **QUIET)
                    with lock:
                        live.append(p)
                p.stdin.write(json.dumps(job) + "\n")
                p.stdin.flush()
                while True:
                    line = p.stdout.readline()
                    if not line:
                        if not (cancel and cancel.is_set()):
                            errors.append("A background worker stopped unexpectedly.")
                        return
                    msg = json.loads(line)
                    if "p" in msg:
                        if progress:
                            progress(i, msg["p"])
                    elif "error" in msg:
                        errors.append(msg["error"])
                        return
                    else:
                        results[i] = msg["result"]
                        if progress:
                            progress(i, 1.0)
                        break
        except (OSError, ValueError) as e:
            errors.append(str(e))
        finally:
            if p:
                try:
                    p.stdin.close()
                    p.wait(5)
                except (OSError, subprocess.TimeoutExpired):
                    p.kill()

    def watch(done):
        while not done.wait(0.15):
            if cancel and cancel.is_set() or errors:
                with lock:
                    for p in live:
                        if p.poll() is None:
                            p.kill()
    done = threading.Event()
    w = threading.Thread(target=watch, args=(done,), daemon=True)
    w.start()
    row = [threading.Thread(target=lane) for _ in range(lanes)]
    [t.start() for t in row]
    [t.join() for t in row]
    done.set()
    if errors and not (cancel and cancel.is_set()):
        raise MediaError(errors[0])
    return results


def worker():
    """Body of a worker process: one JSON job per line in, progress and results out."""
    import cv2
    cv2.setNumThreads(int(os.environ.get("MONTAGE_THREADS") or 1))
    out = sys.stdout

    def say(x):
        out.write(json.dumps(x) + "\n")
        out.flush()
    for line in sys.stdin:
        job = json.loads(line)
        try:
            last = [0.0]

            def progress(p):
                if p - last[0] > 0.02:
                    last[0] = p
                    say({"p": round(p, 3)})
            if job["kind"] == "analyse":                    # loaded when needed: what analysing takes is not worth waiting for before an export
                from . import gameplay
                say({"result": gameplay.analyse(job["info"], job["game"], None, progress, job["hw"])})
            elif job["kind"] == "reference":
                from . import reference
                say({"result": reference.analyse(job["info"], None, progress, job["hw"])})
            else:
                from . import render
                say({"result": render.segment(job, progress)})
        except MediaError as e:
            say({"error": str(e)})
        except Exception as e:
            import traceback
            say({"error": f"{type(e).__name__}: {e} ({traceback.format_exc().strip().splitlines()[-3].strip()})"})
