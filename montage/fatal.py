"""Who died, and at which frame. Decides from several independent signs, never from one.

Signs that somebody died:
* chat    a new line "<name> was blown up by <name>". It says that somebody died, not when: servers send it 0 to 0.5 s late.
          It may also be about strangers
* loot    gold, teal and violet items that appear in one small spot at the explosion and stay
* gone    the opponent, tinted red by the hits, is suddenly not there any more
* fell    a body without armour, red from the last hit, stays for half a second and longer. A hit alone is red for a moment only
* quiet   the fight is over: no more explosions for a while. A stranger's message comes in the middle of a fight that goes on
* name    the killer in the message is the one from the player's other kills
* screen  the red death screen, together with a hotbar that is emptied or gone: that was the player

An explosion, a hit, a totem pop or an open inventory is none of these. Loot alone is not enough either: an opponent who holds
a totem and a crystal looks the same. Several signs have to agree; otherwise the moment is only offered for checking.

The time of a kill is the explosion that the signs begin at, never the time of the message."""
import cv2
import numpy as np

from . import deaths
from .media import MediaError, frames

FPS = 60
LATE, SOON = 0.75, 0.13                                     # a message comes at most this long after the blast; and this is "at once"
SHOWN = 0.5                                                 # seconds of your own death that an edit may show
LOOT, SURE = 0.2, 0.25                                      # rise that counts as loot next to a message, and without one
GW, GH = 160, 72                                            # the world in cells of 4 pixels
KINDS = (((10, 105, 100), (28, 255, 255)), ((70, 75, 25), (100, 255, 215)), ((122, 45, 105), (160, 255, 255)))
VIEW = np.ones((GH, GW), np.float32)                        # without hands, chat, hotbar, map and effect icons
VIEW[37:, :44] = VIEW[37:, 116:] = VIEW[:16, :19] = VIEW[:8, 140:] = VIEW[:4] = 0


def measure(f):
    """One picture of the scan (640x360): how richly the three loot colours are packed in one spot, the size of a red body,
    the red cast of the whole picture, its green and blue brightness, and the size of a body in any shade from pink to red."""
    h = cv2.cvtColor(f[:4 * GH], cv2.COLOR_BGR2HSV)
    cells = lambda m, most: np.minimum(np.round(cv2.resize((m > 0).astype(np.float32) * 16, (GW, GH), interpolation=cv2.INTER_AREA)), most) * VIEW
    box = lambda m: cv2.boxFilter(m, -1, (9, 9), normalize=True, borderType=cv2.BORDER_CONSTANT)
    marks = [cv2.inRange(h, a, b) for a, b in KINDS]
    loot = 0.0
    if all(cv2.countNonZero(m) for m in marks):             # one of the three colours is missing: no loot
        a, b, c = (box(cells(m, 8)) for m in marks)
        loot = float(cv2.min(cv2.min(a, b), c).max())
    red = float(box(cells(cv2.inRange(h, (0, 95, 85), (7, 255, 255)) | cv2.inRange(h, (170, 95, 85), (180, 255, 255)), 16)).max())
    tint = float(box(cells(cv2.inRange(h, (0, 60, 70), (9, 255, 255)) | cv2.inRange(h, (157, 60, 70), (180, 255, 255)), 16)).max())
    b, g, r = (0.5 * (x + y) for x, y in zip(cv2.mean(f[20:120, 100:540])[:3], cv2.mean(f[180:270, 180:460])[:3]))
    return loot, red, r - (g + b) / 2, (g + b) / 2, tint


def step(x, i, end, menu, shares=(80, 50)):
    """Level just before frame i and from there to `end`, without the frames of an open menu."""
    a = [k for k in range(max(0, i - 15), i) if not menu[k]]
    b = [k for k in range(i + 1, min(len(x), end)) if not menu[k]]
    if len(a) < 4 or len(b) < 4:
        return None
    return float(np.percentile(x[a], shares[0])), float(np.percentile(x[b], shares[1]))


def signs(m, menu, t, following):
    """(loot rise, opponent gone) at an explosion. What happens after the next explosion belongs to that one."""
    i, stop = int(round(t * FPS)), int(round(following * FPS))
    s = step(m[:, 0], i, min(i + 25, stop + 1), menu)
    loot = s[1] - s[0] if s else 0.0
    body = [k for k in range(max(0, i - 15), i) if not menu[k]]
    late = [k for k in range(i + 9, min(len(m), i + 45, max(stop + 1, i + 15))) if not menu[k]]
    if len(body) < 4 or len(late) < 4:
        return loot, False
    a, b = np.percentile(m[body, 1], 70), np.percentile(m[late, 1], 80)
    return loot, bool(a >= 2 and b <= 0.15 * a)


def bodies(m, menu, col=1, least=4):
    """Seconds at which somebody fell: from one picture to the next there is a large red body, and it stays. Not proof by itself:
    only a death message makes it a kill, so a small, distant body (least) is enough."""
    r, out, i = m[:, col], [], 12
    while i < len(r) - 24:
        after = r[i:i + 36][~menu[i:i + 36]]                # a menu may be reported for a few pictures
        if len(after) >= 20 and not menu[i - 9:i + 3].any() and (level := float(np.median(after))) >= least and r[i] >= 0.5 * level \
                and np.median(r[i - 9:i - 1]) <= 0.4 * level and np.percentile(r[max(0, i - 60):i - 1], 60) <= 0.4 * level and (after[:30] >= 0.55 * level).mean() >= 0.85:
            out.append(i / FPS)
            i += 60
        i += 1
    return out


def appears(info, chat, line, hw, cancel=None):
    """The exact moment a chat line shows up. The scan only looks ten times a second."""
    fps = min(info.get("grid_fps", 60), 240)
    a = max(0, round((line.born - 0.2) * fps) / fps)
    try:
        pics = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in frames(info, a, 0.23, fps, (640, 364), hw, cancel,
                                                                    "scale=-2:1080:flags=bicubic,crop=640:364:0:ih-424")]
    except (KeyError, OSError, MediaError):
        return line.born
    there = lambda p: any(abs(q[0] - line.y0) < 9 * chat.size and deaths.like(q[1], line.victim) > .4 for q in chat.read(p))
    if not pics or not there(pics[-1]):
        return line.born
    lo, hi = -1, len(pics) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if there(pics[mid]) else (mid, hi)
    return a + hi / fps


def exact(info, t, box, hw, cancel=None):
    """The recorded frame in which the crystal is gone. The scan runs at 60 pictures a second, the recording may have 240."""
    fps = min(info.get("grid_fps", 60), 240)
    if fps < 100 or box is None:
        return t
    a = max(0, round((t - 0.035) * fps) / fps)
    x, y, d = box
    r = max(12, 0.7 * d)
    x0, x1, y0, y1 = int(max(0, x - r)), int(min(640, x + r)), int(max(0, y - r)), int(min(300, y + r))
    try:
        pics = [p[y0:y1, x0:x1].astype(np.float32) for p in frames(info, a, 0.06, fps, (640, 360), hw, cancel)]
    except (KeyError, OSError, MediaError):
        return t
    jump = [float(np.abs(q - p).mean()) for p, q in zip(pics, pics[1:])]
    if not jump or max(jump) < 2.5 * np.median(jump) + 2:
        return t
    return a + (int(np.argmax(jump)) + 1) / fps


def same_view(a, b):
    """Do two small grey pictures show the same view, whatever its brightness? 1 = yes."""
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-3))


def own_deaths(m, menu, away, filled, lines, events):
    """The player's own deaths: [(second, confidence, signs)], and moments that only might be one.
    m[:, 4]: how much a picture resembles the one before. The death screen lies over the same view like red glass;
    an opponent who fills the picture is red as well, but hides the view."""
    away = away & ~menu
    edge = np.flatnonzero(np.diff(np.concatenate([[0], away.astype(int), [0]])))
    for a, b in zip(edge[::2], edge[1::2]):                 # a flicker is not a missing HUD
        if b - a < 24 and b < len(away):
            away[a:b] = False
    n, out, maybe = len(m), [], []
    cast, cool = m[:, 2], m[:, 3]
    at = lambda flag, a, b: flag[max(0, a):max(0, b)].any()
    seen = []
    for i in range(3, n - 12):
        before = np.median(cast[max(0, i - 8):i])
        if cast[i] - before > 18 and cast[i] - cast[i - 1] > 12 and cool[i] < 0.85 * np.median(cool[max(0, i - 4):i]) and np.median(cast[i:i + 14]) > max(8, before + 15) and m[i, 4] > 0.5 and not at(menu, i - 6, i + 20) \
                and not any(i - k < 30 for k, _ in seen):   # the whole picture turns red in one frame and stays red. From green to grey, like an end card, is not red
            seen.append((i, "screen"))
    empty = [i for i in range(8, n - 20) if np.median(filled[i - 8:i]) >= 5 and np.median(filled[i:i + 20]) <= 2 and not at(menu, i - 2, i + 20)]
    clear = [i for k, i in enumerate(empty) if not k or i - empty[k - 1] > 30]
    message = lambda t: next((l for l in lines if -0.25 <= l.at - t <= LATE), None)
    for i, _ in seen:
        hud = at(away, i, i + 48) or any(-12 <= k - i <= 48 for k in clear)
        line = message(i / FPS)
        # It was there, and then it is gone for good. With a tiny HUD, a red world border or red ground it only seems to flicker.
        was = away[max(0, i - 45):i].mean() < 0.4
        lost = away[i + 3:i + 45].mean() >= 0.6 or np.median(filled[max(0, i - 45):i]) >= 5 and np.median(filled[i + 3:i + 33]) <= 2
        if hud and not line and not (was and lost):
            continue
        if hud and not line and np.median(filled[i + 3:i + 48]) >= 7:      # an item in every slot: ask, unless the fight simply goes on
            if not any(0.3 < e["t"] - i / FPS < 2.5 for e in events):
                maybe.append((i / FPS, "the picture turns red and the hotbar goes away"))
            continue
        if hud:
            out.append((i, 1.0 if line else 0.9, {"screen": True, "hud": True, "chat": bool(line)}, line))
        elif line:
            maybe.append((i / FPS, "the picture turns red and a death message appears"))
    for i in clear:                                         # no death screen: the server puts you straight back
        if any(abs(i - k) < 90 for k, *_ in out):
            continue
        cut = max((abs(cool[k] - cool[k - 1]) for k in range(max(1, i - 6), min(n, i + 7))), default=0) > 12
        line = message(i / FPS)
        if line and cut:
            out.append((i, 0.8, {"screen": False, "hud": True, "chat": True}, line))
        elif line or cut:
            maybe.append((i / FPS, "your hotbar is emptied at once"))
    for l in lines:                                         # a message, and the HUD goes away: nothing else to go by
        if any(q is l for *_, q in out):
            continue
        k = int(l.at * FPS)
        if at(away, k - 12, k + 48) and not at(away, k - 40, k - 14):
            maybe.append((l.at, "a death message appears and the hotbar goes away"))
    done = []
    for i, sure, why, line in sorted(out, key=lambda o: o[0]):
        if done and i / FPS - done[-1]["t"] < 3:            # still the same death: respawning
            continue
        near = [e for e in events if -0.6 <= e["t"] - i / FPS <= 0.03]
        done.append({"t": near[-1]["t"] if near and i / FPS - near[-1]["t"] < 0.25 else max(0.0, i / FPS - 0.01), "event": near[-1] if near and i / FPS - near[-1]["t"] < 0.25 else None,
                     "conf": sure, "signs": why, "line": line})
    return done, maybe


def judge(m, menu, events, lines, own, pops=(), busy=lambda t: False, unsure=()):
    """Tie every sign to one explosion. Returns kills [(event or None, second, confidence, signs)] and moments to check.
    unsure: moments that may have been the player's own death."""
    kills, check = [], []
    times = [e["t"] for e in events]
    after = lambda t: next((x for x in times if x > t + 0.02), 1e9)
    found = {id(e): signs(m, menu, e["t"], after(e["t"])) for e in events}
    fell = sorted(set(bodies(m, menu)) | set(bodies(m, menu, 5) if m.shape[1] > 5 else ()))
    used = [d["line"] for d in own if d["line"] is not None]
    over = min([d["t"] for d in own] or [1e9])
    me = [deaths.name(l.victim) for l in used if deaths.like(deaths.name(l.victim), deaths.name(l.killer)) > 0.6]
    rows = []
    for l in lines:
        if any(l is u for u in used):
            continue
        best = None
        for e in events:
            gap = l.at - e["t"]
            if not -0.05 <= gap <= LATE:
                continue
            loot, gone = found[id(e)]
            seen = 2 * min(max(loot, 0) / 0.3, 1) * (loot >= LOOT) + 1.0 * gone
            v = seen + 1.2 * float(np.exp(-(max(0.0, gap - 0.03) / 0.06) ** 2)) + 0.05 * (1 - gap)
            if best is None or v > best[0]:
                best = (v, e, gap, loot, gone, seen)
        rows.append((l, best))
    # Whose kills are these? The killer's name in a line that the picture confirms is the player's
    rows.sort(key=lambda r: -(r[1][5] + r[1][0] if r[1] else 0))
    taken = set()
    for l, best in rows:
        killer, trap = deaths.name(l.killer), getattr(l, "trap", False)
        same = None if trap else max([deaths.like(killer, x) for x in me] or [None], key=lambda x: -9 if x is None else x)
        stranger = same is not None and same < 0.3

        def fallen():                                       # the body is the sign, the message confirms it, however late
            down = [t for t in fell if -0.1 <= l.at - t <= 1.2 and t <= over and not any(abs(t - k[1]) < 1.0 for k in kills)]
            if not down or stranger:
                return False
            e = max((e for e in events if -0.05 <= down[-1] - e["t"] <= 0.2 and id(e) not in taken), key=lambda e: e["t"], default=None)
            taken.add(id(e))
            kills.append((e, e["t"] if e else down[-1], 0.95, {"chat": True, "items": 0.0, "body": True}))
            if not trap:
                me.append(killer)
            return True
        if best is None or id(best[1]) in taken or best[1]["t"] > over + 0.02:
            if best is None and l.at < over and fallen():
                continue
            if best is None and not stranger and l.at < over:       # the blast itself was not visible: right before the message
                t = max(0.0, l.at - 1 / FPS)
                loot, gone = signs(m, menu, t, after(t))
                if loot >= LOOT or gone:
                    kills.append((None, t, 0.9, {"chat": True, "items": round(min(max(loot, 0) / 0.6, 1), 2), "body": gone}))
                    if not trap:
                        me.append(killer)
                elif busy(l.at):
                    check.append((l.at, "a death message without a visible hit"))
            continue
        _, e, gap, loot, gone, seen = best
        soon = -0.05 <= gap <= SOON
        if stranger and not (soon and seen):                # somebody else's fight on the same server
            continue
        quiet = len(m) / FPS - e["t"] > 0.8 and not any(0.4 < x - e["t"] < 2.0 for x in times) \
            and not any(abs(u - e["t"]) < 1 for u in unsure)    # your own death ends the fight as well
        agree = (loot >= LOOT) + (loot >= 2 * LOOT) + gone + quiet + (same is not None and same > 0.5) + (trap and "anchor" in e["type"] and gap < 0.4)
        if agree >= (1 if soon and not stranger else 2):
            taken.add(id(e))
            kills.append((e, e["t"], 1.0 if seen else 0.85, {"chat": True, "items": round(min(max(loot, 0) / 0.6, 1), 2), "body": gone}))
            if seen and not trap:
                me.append(killer)
        elif not fallen():
            check.append((e["t"], "a death message follows, but the kill itself cannot be seen"))
    spoken = any(k[3]["chat"] for k in kills)
    for e in events:                                        # chat hidden, off, or in another language
        loot, gone = found[id(e)]
        if id(e) in taken or e["t"] > over or any(abs(e["t"] - k[1]) < 1.0 for k in kills) or loot < SURE:
            continue
        if gone and not any(0.05 < p - e["t"] < 4 for p in pops):
            taken.add(id(e))
            kills.append((e, e["t"], 0.7, {"chat": False, "items": round(min(loot / 0.6, 1), 2), "body": True}))
        elif loot >= 2 * SURE and not spoken:               # where the chat can be read, a death without a message is none
            check.append((e["t"], "it looks like dropped items, but nothing else confirms a kill"))
    check = [c for c in check if all(abs(c[0] - k[1]) > 1.2 for k in kills) and c[0] < over - 0.8]
    if not kills and not check and not own and not unsure and len(times) >= 3:      # some servers write nothing: ask about the hit that ended the fight
        check = [(times[-1], "the fight ends here, but nothing confirms a kill")]
    return sorted(kills, key=lambda k: k[1]), sorted(check)
