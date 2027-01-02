"""Reads death messages in the chat: a new line "<name> was blown up by <name>" (or slain, killed, popped), word by word, in
any colour and size. Somebody writing "that was clean" is not a death. What a message means is decided in fatal.py."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

FONT = {
    "a": ("....", "....", ".###.", "....#", ".####", "#...#", ".####", "....."), "b": ("#....", "#....", "#.##.", "##..#", "#...#", "#...#", "####.", "....."),
    "c": (".....", ".....", ".###.", "#...#", "#....", "#...#", ".###.", "....."), "d": ("....#", "....#", ".##.#", "#..##", "#...#", "#...#", ".####", "....."),
    "e": (".....", ".....", ".###.", "#...#", "#####", "#....", ".####", "....."), "h": ("#....", "#....", "#.##.", "##..#", "#...#", "#...#", "#...#", "....."),
    "i": ("#", ".", "#", "#", "#", "#", "#", "."), "k": ("#...", "#...", "#..#", "#.#.", "##..", "#.#.", "#..#", "...."),
    "l": ("#.", "#.", "#.", "#.", "#.", "#.", ".#", ".."), "n": (".....", ".....", "####.", "#...#", "#...#", "#...#", "#...#", "....."),
    "o": (".....", ".....", ".###.", "#...#", "#...#", "#...#", ".###.", "....."), "p": (".....", ".....", "#.##.", "##..#", "#...#", "####.", "#....", "#...."),
    "s": (".....", ".....", ".####", "#....", ".###.", "....#", "####.", "....."), "t": (".#.", ".#.", "###", ".#.", ".#.", ".#.", "..#", "..."),
    "u": (".....", ".....", "#...#", "#...#", "#...#", "#...#", ".####", "....."), "w": (".....", ".....", "#...#", "#...#", "#.#.#", "#.#.#", ".####", "....."),
    "y": (".....", ".....", "#...#", "#...#", "#...#", ".####", "....#", "####.")}
PHRASES = ("was blown up by", "was popped to death by", "was slain by", "was killed by")
SIZES = np.round(np.geomspace(1.1, 4.2, 42), 3)             # the smallest: a chat scaled down to two thirds


def ink(text):
    """The words as the game draws them: light letters with a dark shadow one step down and right."""
    cols = []
    for c in text:
        g = ["...."[:3]] * 8 if c == " " else FONT[c]
        w = max(len(r) for r in g)
        cols.append(np.array([[x == "#" for x in r.ljust(w, ".")] + [False] for r in g], float))
    a = np.hstack(cols)
    out = np.zeros((10, a.shape[1] + 1))
    out[1:9, 1:] -= 0.75 * a
    top = out[0:8, 0:-1]
    top[a > 0] = 1
    return out.astype(np.float32)


def shape(text, size):
    a = ink(text)
    h, w = int(round(a.shape[0] * size)), int(round(a.shape[1] * size))
    big = cv2.resize(a, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    return flat(cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA), size)


def flat(img, size):
    return img - cv2.GaussianBlur(img, (0, 0), 2.2 * size)


ROUGH, WORD, LIFE = 0.42, 0.45, 10.6                        # a first look; what every single word has to reach; seconds a line stays
WHOLE, FAINT = 0.6, 0.36                                    # tiny letters blur: if the phrase as a whole is this clear, its words may be fainter


NOISE = np.random.default_rng(7).normal(0, 1.2, (400, 700)).astype(np.float32)


class Line:
    """One death message on its way up the chat."""

    def __init__(self, t, y, victim, killer, sure, first):
        self.born, self.last, self.y, self.victim, self.killer = t, t, y, victim, killer
        self.y0, self.at = y, t                             # where and when it appeared; see fatal.appears for the exact moment
        self.trap = False                                   # killed by an anchor: the game names itself as the killer, not a player
        self.scores, self.first = [sure], first             # first: it was already there when the recording began


class Chat:
    """Fed ten times a second with the chat corner (grey, 1080p size). Text size is found once per recording.
    A line only counts if every word of it is really there, and it is followed while the chat scrolls. So the same
    message is never counted twice, and a second kill is seen even if it looks just like the first."""

    def __init__(self, rate=10):
        self.size, self.buffer, self.lines, self.shapes, self.rate, self.start = None, [], [], {}, rate, None
        self.held = []                                      # pictures from before the text size was known
        self.desk, self.jobs = ThreadPoolExecutor(1), []    # reads in the background, strictly in order

    def add(self, t, gray):
        self.start = t if self.start is None else self.start
        self.buffer.append((t, gray.copy()))
        if len(self.buffer) >= 120:
            self.jobs.append(self.desk.submit(self.read_all, self.buffer, False))
            self.buffer = []

    def template(self, text, size):
        if (text, size) not in self.shapes:
            self.shapes[text, size] = shape(text, size)
        return self.shapes[text, size]

    @staticmethod
    def clean(pic, z):
        f = np.clip(flat(pic.astype(np.float32), z), -70, 70)
        return f + NOISE[:f.shape[0], :f.shape[1]]          # a perfectly even area matches anything, a little grain matches nothing

    def scores(self, pic, size, half=False):
        z = size / 2 if half else size
        f = self.clean(cv2.resize(pic, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) if half else pic, z)
        for t in PHRASES:
            s = self.template(t, z)
            if s.shape[0] < f.shape[0] and s.shape[1] < f.shape[1]:
                yield cv2.matchTemplate(f, s, cv2.TM_CCOEFF_NORMED)

    def words(self, f, text, x, y, size):
        """The weakest word of a phrase that seems to begin at x, y."""
        worst, at, reach = 1.0, 0, max(1, int(round(size * .8)))
        for w in text.split(" "):
            s = self.template(w, size)
            a, b = int(round(x + at * size)), y
            piece = f[max(b - reach, 0):b + s.shape[0] + reach, max(a - reach, 0):a + s.shape[1] + reach]
            if piece.shape[0] < s.shape[0] or piece.shape[1] < s.shape[1]:
                return 0.0
            worst = min(worst, float(cv2.matchTemplate(piece, s, cv2.TM_CCOEFF_NORMED).max()))
            at += ink(w + " ").shape[1] - 1
        return worst

    def find_size(self, pics):
        """A death line stays for ten seconds, so a few pictures are enough."""
        for pic in pics:
            rough = sorted(((max(float(r.max()) for r in self.scores(pic, z, True)), z) for z in SIZES), reverse=True)[:3]
            if rough[0][0] < 0.36:
                continue
            fine = [(max(float(r.max()) for r in self.scores(pic, z * k)), z * k) for _, z in rough for k in (.985, 1, 1.015)]
            best, z = max(fine)
            if best > 0.5:
                self.size = z
                if self.read(pic):
                    return
                self.size = None

    def read(self, pic):
        """All complete death messages in a picture, lowest first: (y, victim, killer, how sure)."""
        z = self.size
        f, found = self.clean(pic, z), []
        high = 9 * z                                        # height of one chat line
        for text in PHRASES:
            s = self.template(text, z)
            if s.shape[0] >= f.shape[0] or s.shape[1] >= f.shape[1]:
                continue
            r = cv2.matchTemplate(f, s, cv2.TM_CCOEFF_NORMED)
            for _ in range(8):
                _, top, _, (x, y) = cv2.minMaxLoc(r)
                if top < ROUGH:
                    break
                r[max(0, int(y - .6 * high)):int(y + .6 * high)] = -1
                if x < 8 * z:                               # there has to be a name in front
                    continue
                sure = self.words(f, text, x, y, z)
                if sure >= WORD or top >= WHOLE and sure >= FAINT:
                    found.append((y, x, s.shape[1], sure))
        found.sort(key=lambda q: (-q[0], -q[3]))
        out = []
        for y, x, w, sure in found:
            if out and abs(out[-1][0] - y) < .6 * high:
                if sure > out[-1][3]:
                    out.pop()
                else:
                    continue
            row = lambda a, b, c, d: f[max(0, int(a)):max(0, int(b)), max(0, int(c)):max(0, int(d))].copy()
            end = x + w + 3 * z
            right = row(y - z, y + high, end, end + 100 * z)
            if right.size and (right > 25).mean() > .06:    # the killer's name follows, or wraps to the next line
                killer = right
            else:
                killer = row(y + high - z, y + 2 * high, 2 * z, 110 * z)
            out.append((y, row(y - z, y + high, 0, x - 2 * z), killer, sure))
        return out

    def follow(self, t, seen):
        high, taken = 9 * self.size, set()
        alive = [l for l in self.lines if t - l.born < LIFE or l.last > t - .6]
        more = len(seen) > sum(l.last > t - 1 for l in alive)
        fresh = []
        for y, victim, killer, sure in sorted(seen, key=lambda q: q[0]):        # highest, so oldest, first: a new line pushes the others up
            fits = [l for l in alive if id(l) not in taken and y <= l.y + .5 * high and like(victim, l.victim) > .45]
            if not fits and not more:                       # the same place, a moment later: a hand or a blast behind the name
                fits = [l for l in alive if id(l) not in taken and abs(l.y - y) < .3 * high and l.last > t - 1]
            if fits:                                        # lines only ever move up
                l = min(fits, key=lambda l: l.y - y)
                taken.add(id(l))
                l.y, l.last = y, t
                l.scores.append(sure)
                continue
            l = Line(t, y, victim, killer, sure, t - self.start < .25)
            s = self.template("ntentional", self.size)[1:-2]      # [Intentional Game Design]
            l.trap = killer.shape[0] >= s.shape[0] and killer.shape[1] >= s.shape[1] and float(cv2.matchTemplate(killer.astype(np.float32), s, cv2.TM_CCOEFF_NORMED).max()) > .4
            fresh.append(l)
        for l in fresh:                                     # above a line we know: it is older and was only hidden until now
            l.first = l.first or any(k.last == t and k.y > l.y + .5 * high for k in alive)
        self.lines += fresh

    def work(self):
        """Read what is left and wait for all of it."""
        self.jobs.append(self.desk.submit(self.read_all, self.buffer, True))
        self.buffer = []
        for j in self.jobs:
            j.result()
        self.jobs = []

    def read_all(self, b, last):
        if not b:
            return
        if self.size is None:
            step = b[::5] + b[-1:] if last else b[13::14]      # at the end a message may be there for a second only
            self.find_size([p for _, p in reversed(step) if p.std() > 6])
        if self.size is None:                               # a line may have begun just now: read this again later
            self.held = (self.held + b)[-130:]
        else:
            for t, pic in self.held + b:
                self.follow(t, self.read(pic))
            self.held = []

    def deaths(self):
        """New messages: (second it appeared, victim, killer). One that was read in a single picture only is noise."""
        return [l for l in self.lines if not l.first and len(l.scores) >= 3]


def like(a, b):
    """How much two pictures of a name look alike, -1 to 1."""
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    if h < 6 or w < 12 or abs(a.shape[1] - b.shape[1]) > .25 * max(a.shape[1], b.shape[1]) + 8:
        return -1.0
    big, small = a[:h, :w].astype(np.float32), b[2:h - 2, 2:w - 2].astype(np.float32)
    if small.std() < 1 or big.std() < 1:
        return -1.0
    return float(cv2.matchTemplate(big, small, cv2.TM_CCOEFF_NORMED).max())


def name(row):
    """Only the letters of a name, so that two places in the chat can be compared."""
    on = (row > 25).any(0)
    if not on.any():
        return row[:, :0]
    xs = np.flatnonzero(on)
    gaps = np.flatnonzero(np.diff(xs) > 14)
    end = xs[gaps[0]] if len(gaps) else xs[-1]
    return row[:, max(0, xs[0] - 1):end + 2]
