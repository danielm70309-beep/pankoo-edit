"""The program's own window. It uses the WebView2 part of Windows to draw the interface, no browser is opened."""
import ctypes
import os

NAME = "Pankoo Edit Demo" if os.environ.get("PANKOO_DEMO") == "1" else "Pankoo Edit"
BAR, TEXT = 0x411E25, 0xFFECF1                                  # title bar colours as 0xBBGGRR


def bar(base):
    """The title bar is a little lighter than the background, like the panels."""
    return sum(min(255, int(base[i:i + 2], 16) + 12) << s for i, s in ((1, 0), (3, 8), (5, 16))) if base else BAR


def dress(win, base=None):
    """Dark title bar in the colours of the interface (Windows 11)."""
    try:
        handle = ctypes.c_void_p(win.native.Handle.ToInt64())
        for key, value in ((20, 1), (35, bar(base)), (36, TEXT)):
            v = ctypes.c_int(value)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(handle, key, ctypes.byref(v), 4)
    except Exception:
        pass                                                # only looks


def front():
    """Bring an already open program window forward. True if there is one."""
    if os.name != "nt":
        return False
    user = ctypes.windll.user32
    user.FindWindowExW.restype = ctypes.c_void_p
    user.FindWindowExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p]
    handle, name = None, ctypes.create_unicode_buffer(200)
    while handle := user.FindWindowExW(None, handle, None, NAME):
        user.GetClassNameW(ctypes.c_void_p(handle), name, 200)
        if name.value.startswith("WindowsForms") and user.IsWindowVisible(ctypes.c_void_p(handle)):     # not a folder or browser window
            if user.IsIconic(ctypes.c_void_p(handle)):
                user.ShowWindow(ctypes.c_void_p(handle), 9)
            user.SetForegroundWindow(ctypes.c_void_p(handle))
            return True
    return False


class Window:
    def __init__(self, url, busy, hidden=False, base=None):
        import webview
        self.webview, self.busy, self.sure, self.page = webview, busy, False, None
        webview.settings["ALLOW_DOWNLOADS"] = True          # saving a style as a file
        self.win = webview.create_window(NAME, url, width=1440, height=900, min_size=(980, 640),
                                         background_color=base or "#1b1630", text_select=True, hidden=hidden)
        self.win.events.closing += self.closing
        self.win.events.shown += lambda: dress(self.win, base)

    def paint(self, base):
        dress(self.win, base)

    def closing(self):
        if self.sure or not self.busy():
            return True
        if os.name != "nt":
            return True
        yes_no, question, on_top = 0x4, 0x20, 0x50000
        return ctypes.windll.user32.MessageBoxW(None, "Your edit is not finished yet. Close anyway?", "Pankoo Edit", yes_no | question | on_top) == 6

    def run(self, then=None):
        """Blocks until the window is closed. Has to be called from the main thread."""
        self.webview.start(then, gui="edgechromium" if os.name == "nt" else None)

    def close(self):
        self.sure = True
        self.win.destroy()


def check(url, wait=40):
    """Open the real interface in a hidden window and read a word back from it."""
    w = Window(url, lambda: False, hidden=True)
    out = {}

    def look():
        try:
            if w.win.events.loaded.wait(wait):
                import time
                for _ in range(40):
                    out["text"] = w.win.evaluate_js("document.querySelector('#need h1')?.textContent || ''")
                    if out["text"]:
                        break
                    time.sleep(.25)
        finally:
            w.close()
    w.run(look)
    return out.get("text") or ""
