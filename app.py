"""Pankoo Edits launcher. Serves the interface to this computer only."""
import base64
import json
import mimetypes
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

if getattr(sys, "frozen", False):
    def _home():
        """Next to the program. In a folder that Windows protects, your files go to your own user folder instead."""
        d = Path(sys.executable).parent
        try:
            t = d / f".write{os.getpid()}"
            t.write_bytes(b"")
            t.unlink()
            return d
        except OSError:
            d = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Pankoo Edits"
            d.mkdir(parents=True, exist_ok=True)
            return d
    if "MONTAGE_HOME" not in os.environ:
        os.environ["MONTAGE_HOME"] = str(_home())


def pick(kind):
    """Native Windows file dialog, run as its own process."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    video, sound = "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.ts", "*.mp3 *.wav *.flac *.m4a *.aac *.ogg *.opus"
    types = {"clip": [("Recordings", video)], "music": [("Songs", sound), ("Video with sound", video)],
             "reference": [("Edits", video)], "style": [("Videos and style files", video + " *.json"), ("Videos", video), ("Style files", "*.json")]}[kind]
    if kind != "music":
        out = filedialog.askopenfilenames(title="Add recordings" if kind == "clip" else "Add edits you like", filetypes=types)
    else:
        out = [filedialog.askopenfilename(title="Choose a file", filetypes=types)]
    sys.stdout.buffer.write(json.dumps([p for p in out if p]).encode())


if len(sys.argv) > 2 and sys.argv[1] == "--pick":
    pick(sys.argv[2])
    sys.exit()

if sys.stderr is None:                                      # started without a console
    _logs = Path(os.environ.get("MONTAGE_HOME", Path(__file__).parent)) / "logs"
    _logs.mkdir(parents=True, exist_ok=True)
    sys.stderr = open(_logs / "errors.txt", "a", encoding="utf8", buffering=1)

if "--worker" in sys.argv:
    from montage.pool import worker
    worker()
    sys.exit()

if "--selftest" in sys.argv:
    from montage.selftest import main
    code = main()
    if "--no-window" in sys.argv:
        sys.exit(code)
elif (getattr(sys, "frozen", False) or os.environ.get("PANKOO_DEMO") == "1") and "--no-window" not in sys.argv and not any(a in sys.argv for a in ("--worker", "--pick")):
    from montage.window import front
    if front():                                             # already open: show that window instead of a second one
        sys.exit()

from montage import VERSION, templates                         # noqa: E402
from montage.media import NOWIN, MediaError, hardware        # noqa: E402
from montage.project import HOME, SOUND, VIDEO, Project      # noqa: E402

KEY = secrets.token_urlsafe(24)
WEB = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "montage" / "web" / "index.html"
ICON = "data:image/png;base64," + base64.b64encode((WEB.parent / "icon.png").read_bytes()).decode()
P = Project()


def choose(kind):
    me = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, os.path.abspath(__file__)]
    if me[0].lower().endswith("pythonw.exe"):
        me[0] = me[0][:-5] + ".exe"
    r = subprocess.run(me + ["--pick", kind], capture_output=True, **NOWIN)
    if r.returncode:
        raise ValueError("The file dialog could not open. Drag the files into the window instead.")
    return json.loads(r.stdout or b"[]")


def show_exports(kind="exports"):
    d = HOME / ("songs" if kind == "songs" else "exports")
    d.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(d)


def act(name, a):
    if name == "browse":
        paths = choose(a["kind"])
        if a["kind"] == "style":                              # a style file is read as it is, a video is measured and becomes a style
            for p in [p for p in paths if p.lower().endswith(".json")]:
                P.template("import", text=Path(p).read_text("utf-8-sig"))
            paths, a["kind"] = [p for p in paths if not p.lower().endswith(".json")], "reference"
        if paths:
            P.add(paths, a["kind"])
    elif name == "remove": P.remove(a["what"])
    elif name == "analyse": P.analyse(True)
    elif name == "settings": P.settings(a)
    elif name == "blur": P.paste_blur(a["op"], a.get("text", ""), a.get("name", ""), a.get("id"))
    elif name == "event": P.event(a.pop("media"), a.pop("op"), **a)
    elif name == "beats": P.beats(a["op"], a.get("value", 0))
    elif name == "generate": P.generate(variation=a.get("variation", False), watch=True)
    elif name == "shot": P.shot(a.pop("i"), a.pop("op"), **a)
    elif name == "quick": P.quick()
    elif name == "library": return P.library()
    elif name == "demo": return {"file": P.example(a["key"])}
    elif name == "template": return P.template(a.pop("op"), **a)
    elif name == "clear_cache": return P.clear_cache()
    elif name == "undo": P.history(True)
    elif name == "redo": P.history(False)
    elif name == "preview": P.make(False, a.get("plain", False))
    elif name == "export": P.make(True)
    elif name == "cancel": P.stop()
    elif name == "save": P.save(a["name"])
    elif name == "open": P.open(a.get("name"))
    elif name == "folder": show_exports(a.get("kind"))
    elif name == "reveal":
        f = P.edit_file(a["path"])
        if os.name == "nt":
            subprocess.Popen(f'explorer /select,"{f}"')
    elif name == "use_song": P.use_song(a["path"])
    elif name == "rate": P.rate(a.pop("op"), **a)
    elif name == "side":
        P.side(a["width"])
    elif name == "look":
        look = P.look(a)
        if window:
            window.paint(look.get("base"))
    elif name == "system":
        return {**hardware(), "version": VERSION, "folder": str(HOME)}
    elif name == "quit":
        P.cancel.set()
        threading.Timer(0.5, window.close if window else server.shutdown).start()
    else:
        raise ValueError("Unknown action")
    return {}


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):      # a player closing a connection is normal
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, code, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self, q):
        """Only this window: right host, and the random key made at start-up."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        key = self.headers.get("X-Key") or (q.get("k") or [""])[0]
        if host in ("127.0.0.1", "localhost") and secrets.compare_digest(key.encode(), KEY.encode()):
            return True
        self.close_connection = True
        self.reply(403, {"error": "Open Pankoo Edits from its launcher."})
        return False

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if not self.allowed(q):
            return
        try:
            if u.path == "/":
                page = WEB.read_text("utf8").replace("__KEY__", KEY).replace("__ICON__", ICON).replace("__LOOK__", json.dumps(P.look()))
                self.reply(200, page.encode(), "text/html; charset=utf-8")
            elif u.path == "/state":
                self.reply(200, {**P.view(), "projects": P.names()})
            elif u.path == "/poll":
                self.reply(200, P.poll())
            elif u.path == "/thumb":
                self.send_file(P.thumb(q["m"][0], float(q["t"][0])))
            elif u.path == "/edit":
                self.send_file(P.edit_file(q["f"][0]))
            elif u.path == "/editthumb":
                self.send_file(P.edit_thumb(q["f"][0]))
            elif u.path == "/clip":
                self.send_file(P.clip(q["m"][0])["path"])
            elif u.path == "/example":
                self.send_file(P.example_file(q["f"][0]))
            elif u.path == "/music" and P.data["music"]:
                self.send_file(P.data["music"]["path"])
            elif u.path == "/preview" and P.preview:
                self.send_file(P.preview["file"])
            elif u.path == "/export" and P.report:
                self.send_file(P.report["file"])
            else:
                self.reply(404, {"error": "Not found"})
        except (ValueError, KeyError, OSError, MediaError) as e:
            try:
                self.reply(404, {"error": str(e)})
            except OSError:
                pass

    def send_file(self, path):
        size = os.path.getsize(path)
        a, b, part = 0, size - 1, self.headers.get("Range")
        if part and part.startswith("bytes="):
            lo, _, hi = part[6:].split(",")[0].partition("-")
            a, b = (int(lo), min(int(hi or b), b)) if lo else (max(0, size - int(hi)), b)
            if a > b:
                return self.reply(416, {"error": "Bad range"})
        self.send_response(206 if part else 200)
        self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if part:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(a)
            left = b - a + 1
            try:
                while left > 0:
                    chunk = f.read(min(left, 1 << 18))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except OSError:
                self.close_connection = True                # player skipped elsewhere

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if not self.allowed({}):                            # the key must be in the header here
            return
        n = int(self.headers.get("Content-Length") or 0)
        try:
            if u.path == "/upload":                         # dragged files are copied into the app folder
                name = Path(unquote(q["name"][0]).replace("\\", "/")).name
                if Path(name).suffix.lower() not in VIDEO | SOUND:
                    self.close_connection = True
                    return self.reply(400, {"error": f"{name} is not a video or song type I can open."})
                d = HOME / ("songs" if Path(name).suffix.lower() in SOUND else "imports")
                d.mkdir(parents=True, exist_ok=True)
                if shutil.disk_usage(d).free < n + (1 << 30):
                    self.close_connection = True
                    return self.reply(400, {"error": "Not enough disk space to copy that. Use Add clips instead."})
                target, i = d / name, 1
                while target.exists() and target.stat().st_size != n:
                    i += 1
                    target = d / f"{Path(name).stem} {i}{Path(name).suffix}"
                tmp = target.with_name(target.name + ".part")
                with open(tmp, "wb") as f:
                    left = n
                    while left:
                        c = self.rfile.read(min(left, 1 << 20))
                        if not c:
                            raise ValueError("The copy was interrupted.")
                        f.write(c)
                        left -= len(c)
                os.replace(tmp, target)
                P.add([target], (q.get("kind") or [None])[0])
                return self.reply(200, {})
            args = json.loads(self.rfile.read(n) or b"{}")
            self.reply(200, act(u.path[1:], args))
        except (ValueError, KeyError, TypeError, MediaError, OSError) as e:
            self.reply(400, {"error": str(e) or type(e).__name__})


def no_window(e):
    """Say what is wrong instead of opening a browser."""
    print(f"The program window could not open: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f"The window could not open.\n\n{type(e).__name__}: {str(e)[:600]}\n\n"
                                         "The details are in logs\\errors.txt next to the program.", "Pankoo Edits", 0x10)


def selftest_window(url):
    from montage.window import check
    log = HOME / "logs" / "selftest.json"
    out = json.loads(log.read_text("utf8"))
    try:
        out["window"] = check(url)
    except Exception as e:
        out["window"], out["window_error"] = "", f"{type(e).__name__}: {e}"
    out["ok"] = bool(out["ok"] and out["window"])
    log.write_text(json.dumps(out, indent=1), "utf8")
    return 0 if out["ok"] else 1


window = None
if __name__ == "__main__":
    server = Server(("127.0.0.1", int(os.environ.get("MONTAGE_PORT", 0))), Handler)
    url = f"http://127.0.0.1:{server.server_port}/?k={KEY}"
    threading.Thread(target=hardware, daemon=True).start()
    if "--no-window" in sys.argv:
        print(url, flush=True)
        server.serve_forever()
        sys.exit()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if "--selftest" in sys.argv:
        code = selftest_window(url)
        os._exit(code)
    try:
        from montage.window import Window
        window = Window(url, lambda: P.job and P.job["running"], base=P.look().get("base"))
        window.run()
    except Exception as e:
        no_window(e)
    P.cancel.set()                                          # a running export stops with the window
    for _ in range(40):
        if not (P.job and P.job["running"]):
            break
        time.sleep(.25)
    os._exit(0)
