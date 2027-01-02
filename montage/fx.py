"""The effect library: what every effect does over time, what it is for and what it costs.

A cue is one use of an effect: {"fx", "t": the moment it belongs to, "p": strength, "len": seconds, "ease", "dir": angle, "v": variation,
"x", "y", "path"}. An effect only writes values into the frame state; effects.py paints them. Nothing here knows about frames, so
an effect looks the same at 30 and at 120 fps.

FX: kind of effect -> (family, cost, seconds before it may return, needs a located hit)"""
import json
import math
import numpy as np
import sys
from pathlib import Path

_home = Path(__file__).resolve().parents[1] / "knowledge" / "effects.json"
BOOK = json.loads((_home if _home.exists() else Path(getattr(sys, "_MEIPASS", ".")) / "knowledge" / "effects.json").read_text("utf8"))      # what is known about every effect
KNOWN, JOINS, ARC = BOOK["effects"], BOOK["joins"], BOOK["arc"]
FX = {k: (e["family"], e["cost"], e["rest"], e["needs_position"]) for k, e in KNOWN.items()}
FAMILY = {k: v[0] for k, v in FX.items()}
BEFORE = {"omen", "creep", "tilt", "dim", "blackout", "drain", "outline_build", "lens", "bars", "leak", "close_in"}      # these build up to their moment

# Whole ideas. An idea is one main movement with at most two things that support it, in the order an editor would place them:
# (effect, strength, options). level: hero = the best moment, major = a kill that earned it, minor = a chain or a pop.
IDEAS = {
    # --- the best moment of the edit
    "blackout_burst": ("hero", [("blackout", 1.0, {"len": 0.30}), ("overburn", 0.9, {"len": 0.30}), ("snap_zoom", 0.8, {"v": 2}), ("drift", 0.6, {})]),
    "outline_release": ("hero", [("outline_build", 1.0, {"len": 0.85}), ("exposure", 0.9, {"len": 0.35}), ("pull_out", 0.9, {}), ("outline_trace", 0.5, {"len": 0.6})]),
    "tension_snap": ("hero", [("creep", 1.0, {"len": 1.0}), ("drain", 0.8, {"len": 0.7}), ("snap_zoom", 1.1, {"v": 1}), ("radial", 1.0, {})]),
    "impact_frames": ("hero", [("creep", 0.6, {"len": 0.5}), ("impact_frame", 1.0, {"v": 3}), ("kick", 1.2, {}), ("crush", 0.8, {"len": 0.5})]),
    "freeze_ink": ("hero", [("dim", 0.6, {"len": 0.5}), ("impact_frame", 1.0, {"v": 1}), ("snap_zoom", 0.9, {"v": 2}), ("mono_hold", 0.8, {"len": 0.4})]),
    "freeze_trace": ("hero", [("drain", 0.6, {"len": 0.6}), ("outline_trace", 1.1, {"len": 0.8}), ("pull_out", 1.0, {}), ("exposure", 0.4, {})]),
    "mono_flood": ("hero", [("drain", 1.4, {"len": 0.8}), ("exposure", 1.0, {"len": 0.4}), ("pull_out", 1.1, {}), ("rumble", 0.5, {})]),
    "roll_in": ("hero", [("bars", 1.0, {"len": 1.0}), ("tilt", 1.0, {"len": 1.1}), ("exposure", 0.8, {"len": 0.4}), ("drift", 1.2, {})]),
    "spot_hero": ("hero", [("bars", 0.9, {"len": 0.9}), ("creep", 0.8, {"len": 1.0}), ("spotlight", 1.0, {"len": 0.7}), ("drift", 1.0, {})]),
    "dark_breath": ("hero", [("dim", 1.2, {"len": 1.0}), ("exposure", 1.2, {"len": 0.5}), ("drift", 1.2, {})]),
    "glide_hero": ("hero", [("creep", 0.9, {"len": 0.9}), ("wave", 0.8, {}), ("pull_out", 1.3, {"len": 1.1}), ("echo", 0.7, {"len": 0.5})]),
    "signal_loss": ("hero", [("split", 0.6, {"v": 1, "len": 0.5}), ("impact_frame", 0.9, {"v": 1}), ("slices", 1.0, {"len": 0.16}), ("twist", 0.7, {})]),
    "lens_hero": ("hero", [("lens", 1.0, {"len": 0.7}), ("exposure", 0.8, {}), ("snap_zoom", 0.8, {"v": 2})]),
    "quiet_hero": ("hero", [("creep", 0.8, {"len": 1.1}), ("pull_out", 0.8, {}), ("exposure", 0.4, {})]),
    "white_out_hero": ("hero", [("blackout", 1.0, {"v": 1, "len": 0.55}), ("veil", 1.0, {"len": 0.5}), ("drift", 0.8, {})]),
    "focus_hero": ("hero", [("blackout", 1.0, {"v": 2, "len": 0.3}), ("defocus", 1.1, {"len": 0.38}), ("kick", 0.7, {})]),
    "blink_hero": ("hero", [("blackout", 1.0, {"v": 2, "len": 0.26}), ("kick", 1.25, {})]),
    "zayy_hero": ("hero", [("blackout", 0.57, {"v": 1, "len": 0.5}), ("flicker", 1.1, {"v": 1, "len": 0.42}), ("leak", 1.0, {"len": 0.75}), ("after", 1.0, {"len": 0.42})]),
    # --- kills that earned a treatment
    "white_out": ("major", [("blackout", 1.0, {"v": 1, "len": 0.45}), ("flicker", 0.9, {"v": 1, "len": 0.4}), ("veil", 0.45, {"len": 0.45})]),
    "focus_hit": ("major", [("blackout", 0.95, {"v": 2, "len": 0.23}), ("defocus", 1.0, {"len": 0.32})]),
    "zayy_close_hero": ("hero", [("close_in", 1.0, {"len": 0.44}), ("flicker", 1.1, {"v": 1, "len": 0.42}), ("leak", 0.9, {"len": 0.7})]),
    "zayy_close": ("major", [("close_in", 1.0, {"len": 0.42}), ("flicker", 1.0, {"v": 1, "len": 0.36})]),
    "zayy_smash": ("major", [("blackout", 0.75, {"v": 1, "len": 0.5}), ("smash", 1.2, {"len": 0.5}), ("after", 0.8, {"len": 0.42})]),
    "zayy_flip": ("major", [("blackout", 0.57, {"v": 1, "len": 0.5}), ("flicker", 0.8, {"v": 1, "len": 0.3}), ("flip", 1.0, {"len": 0.62})]),
    "zayy_warp": ("major", [("blackout", 0.57, {"v": 1, "len": 0.5}), ("flicker", 0.7, {"v": 1, "len": 0.24}), ("bulge", 1.35, {"len": 0.8})]),
    "zayy_melt": ("major", [("flicker", 0.9, {"v": 1, "len": 0.3}), ("heat", 3.0, {"len": 0.6}), ("defocus", 0.5, {"len": 0.13})]),
    "zayy_focus": ("major", [("blackout", 0.84, {"v": 1, "len": 0.5}), ("defocus", 1.0, {"len": 0.34}), ("after", 0.9, {"len": 0.46})]),
    "zayy_rays": ("major", [("flicker", 0.8, {"v": 1, "len": 0.34}), ("rays", 1.7, {"len": 0.7})]),
    "zayy_tone": ("major", [("blackout", 0.57, {"v": 1, "len": 0.5}), ("tone", 1.0, {"len": 0.62}), ("kick", 0.8, {})]),
    "zayy_window": ("major", [("blackout", 1.0, {"v": 2, "len": 0.1}), ("window", 1.0, {"len": 0.5}), ("kick", 0.8, {})]),
    "zayy_drain": ("major", [("drain", 1.3, {"v": 1, "len": 0.45}), ("blackout", 1.0, {"v": 2, "len": 0.12}), ("flicker", 1.05, {"v": 1, "len": 0.36}), ("after", 0.8, {"len": 0.42})]),
    "zayy_bars": ("major", [("bars", 1.1, {"v": 1, "len": 0.4}), ("flicker", 1.05, {"v": 1, "len": 0.36}), ("after", 0.8, {"len": 0.42})]),
    "zayy_ink": ("major", [("ink", 1.0, {"len": 0.66}), ("after", 0.8, {"len": 0.42})]),
    "zayy_prism": ("major", [("blackout", 1.0, {"v": 1, "len": 0.5}), ("prism", 1.0, {"len": 0.62})]),
    "zayy_surge": ("major", [("flicker", 0.8, {"v": 1, "len": 0.3}), ("surge", 1.0, {"len": 0.34})]),
    "zayy_glitch": ("major", [("omen", 1.0, {"v": 0, "len": 0.28}), ("exposure", 0.9, {"len": 0.35}), ("kick", 1.0, {}), ("split", 1.0, {})]),
    "zayy_swirl": ("major", [("omen", 1.0, {"v": 1, "len": 0.38}), ("exposure", 0.9, {"len": 0.35}), ("pull_out", 0.9, {}), ("kick", 0.6, {})]),
    "tick_tone": ("minor", [("tone", 0.85, {"len": 0.44})]),
    "tick_surge": ("minor", [("surge", 0.8, {"len": 0.26})]),
    "tick_window": ("minor", [("window", 1.0, {"len": 0.42})]),
    "zayy_hit": ("major", [("blackout", 0.8, {"v": 1, "len": 0.5}), ("flicker", 1.0, {"len": 0.36}), ("after", 0.9, {"len": 0.44})]),
    "blink_hit": ("major", [("blackout", 1.0, {"v": 2, "len": 0.2}), ("kick", 1.1, {})]),
    "punch_in": ("major", [("snap_zoom", 1.0, {"v": 0}), ("radial", 0.8, {})]),
    "punch_stay": ("major", [("snap_zoom", 0.9, {"v": 2}), ("crush", 0.6, {})]),
    "overshoot": ("major", [("snap_zoom", 1.0, {"v": 1}), ("split", 0.6, {})]),
    "reveal": ("major", [("pull_out", 1.0, {}), ("exposure", 0.7, {})]),
    "reveal_echo": ("major", [("pull_out", 0.9, {}), ("echo", 0.8, {})]),
    "knock": ("major", [("kick", 1.5, {}), ("split", 1.3, {})]),
    "knock_dark": ("major", [("dim", 0.7, {"len": 0.35}), ("kick", 1.0, {})]),
    "roll": ("major", [("twist", 1.6, {}), ("crush", 0.7, {})]),
    "quake": ("major", [("rumble", 1.3, {}), ("exposure", 0.5, {})]),
    "shock": ("major", [("wave", 1.0, {}), ("kick", 0.5, {})]),
    "shock_soft": ("major", [("wave", 0.8, {}), ("drift", 1.0, {})]),
    "spot": ("major", [("spotlight", 1.0, {}), ("drift", 0.9, {})]),
    "trace": ("major", [("outline_trace", 1.0, {}), ("drift", 0.8, {})]),
    "ink": ("major", [("impact_frame", 0.9, {"v": 0}), ("kick", 0.8, {})]),
    "negative": ("major", [("impact_frame", 1.3, {"v": 2}), ("radial", 0.8, {})]),
    "glow": ("major", [("crystal_glow", 1.0, {"len": 0.7}), ("exposure", 0.6, {}), ("drift", 0.8, {})]),
    "wind_up": ("major", [("creep", 0.9, {"len": 0.7}), ("snap_zoom", 0.7, {"v": 0})]),
    "lean": ("major", [("tilt", 0.9, {"len": 0.8}), ("exposure", 0.5, {})]),
    "silence": ("major", [("drain", 1.0, {"len": 0.5}), ("exposure", 0.7, {})]),
    "grey_hit": ("major", [("mono_hold", 1.0, {}), ("drift", 0.8, {})]),
    "torn": ("major", [("slices", 0.8, {}), ("split", 0.8, {})]),
    "burn": ("major", [("overburn", 0.7, {"len": 0.22}), ("drift", 0.9, {})]),
    "flashcut": ("major", [("flash", 0.9, {}), ("snap_zoom", 0.7, {"v": 0})]),
    "slow_look": ("major", [("drift", 2.2, {})]),            # nothing on the hit itself: the camera only goes closer afterwards
    "light_only": ("major", [("dim", 0.9, {"len": 0.6}), ("exposure", 0.8, {})]),
    "smash_hit": ("major", [("smash", 1.0, {})]),
    "bulge_hit": ("major", [("bulge", 1.0, {}), ("split", 0.5, {})]),
    "swing_hit": ("major", [("swing", 1.9, {})]),
    "rays_hit": ("major", [("rays", 2.2, {}), ("drift", 0.7, {})]),
    "pixel_hit": ("major", [("mosaic", 0.9, {}), ("kick", 0.5, {})]),
    "heat_hit": ("major", [("heat", 2.6, {})]),
    "mirror_hit": ("major", [("mirror", 0.9, {}), ("kick", 0.8, {})]),
    "sheen_hit": ("major", [("sheen", 1.7, {}), ("drift", 0.8, {})]),
    "aura_hit": ("major", [("aura", 2.4, {}), ("pull_out", 0.6, {})]),
    "stutter_hit": ("major", [("stutter", 1.0, {}), ("crush", 0.6, {})]),
    "vortex_hit": ("major", [("vortex", 1.0, {})]),
    "tile_hit": ("major", [("tile", 1.0, {})]),
    "shatter_hit": ("major", [("shatter", 1.0, {}), ("kick", 0.5, {})]),
    "bolt_hit": ("major", [("bolt", 1.0, {}), ("kick", 0.7, {})]),
    "glint_hit": ("major", [("glint", 1.0, {}), ("drift", 0.7, {})]),
    "vhs_hit": ("major", [("vhs", 1.6, {})]),
    "rgbtime_hit": ("major", [("rgbtime", 1.0, {}), ("kick", 0.6, {})]),
    "solar_hit": ("major", [("solar", 1.0, {}), ("kick", 0.7, {})]),
    "flip_hit": ("major", [("flip", 1.0, {}), ("kick", 0.6, {})]),
    # --- chains, pops, single good hits
    "tick_flicker": ("minor", [("flicker", 0.62, {"v": 1, "len": 0.2})]),
    "tick_smash": ("minor", [("smash", 0.75, {"len": 0.5})]),
    "tick_bulge": ("minor", [("bulge", 0.5, {"len": 0.3})]),
    "steps": ("minor", [("step_in", 1.0, {})]),
    "tick_glow": ("minor", [("crystal_glow", 0.7, {"len": 0.3})]),
    "tick_kick": ("minor", [("kick", 0.45, {})]),
    "tick_zoom": ("minor", [("snap_zoom", 0.4, {"v": 0})]),
    "tick_twist": ("minor", [("twist", 0.4, {})]),
    "tick_split": ("minor", [("split", 0.6, {})]),
    "tick_light": ("minor", [("exposure", 0.4, {"len": 0.2})]),
    "tick_crush": ("minor", [("crush", 0.6, {})]),
    "tick_tear": ("minor", [("slices", 0.35, {"len": 0.07})]),
    "tick_echo": ("minor", [("echo", 0.6, {"len": 0.3})]),
}
ZOOMS = {"snap_zoom", "pull_out", "creep", "step_in", "drift"}      # the picture visibly comes closer or opens up
# What the switches in the Adjust tab turn off: name -> effects
KINDS = {"zoom": tuple(sorted(ZOOMS)), "shake": ("kick", "twist", "rumble", "tilt", "smash"), "flash": ("flash", "exposure", "overburn", "veil", "defocus", "flicker", "leak"), "glow": ("crystal_glow", "prism"),
         "dark": ("dim", "blackout", "close_in"), "grey": ("drain", "mono_hold"), "negative": ("impact_frame",), "outline": ("outline_build", "outline_trace", "lens"),
         "wave": ("wave",), "glitch": ("split", "slices", "omen"), "punch": ("crush",), "rush": ("radial", "surge", "after"), "echo": ("echo",), "spot": ("spotlight",), "bars": ("bars",), "warp": ("ink", "bulge", "swing", "heat", "vortex", "tile", "shatter", "window"), "rays": ("rays", "sheen", "aura", "glint", "bolt"), "flip": ("flip", "solar", "tone"), "pixels": ("mosaic", "mirror", "stutter", "vhs", "rgbtime"), "card": ("card",), "pulse": ("breathe",)}
# What you can put on a kill yourself, with the names the program shows
PICKS = {"zayy_close": "Light closes on the enemy", "zayy_tone": "Coloured hit", "zayy_melt": "Liquid glass", "zayy_focus": "Blackout, then into focus", "zayy_window": "Floating picture", "zayy_surge": "Long zoom blur", "zayy_ink": "Purple ink", "zayy_prism": "Rainbow light", "zayy_drain": "Black and white, colour on the kill", "zayy_bars": "Cinema bars, then the hit", "zayy_hit": "Blackout and flicker shake", "zayy_smash": "Blackout and smash", "zayy_flip": "Colour flip with flicker", "zayy_warp": "Lens warp with flicker", "zayy_hero": "Coloured light, then flicker shake", "zayy_glitch": "Green glitch, then the hit", "zayy_swirl": "Swirl, then the hit",
         "blink_hit": "Blackout and one shake", "white_out": "Blackout, back in white", "focus_hit": "Blackout, out of focus", "smash_hit": "Smash", "punch_in": "Zoom punch", "reveal": "Zoom out", "knock": "Shake with colour split",
         "roll": "Roll", "quake": "Earthquake", "bulge_hit": "Lens warp", "swing_hit": "3D swing", "flip_hit": "Colour flip", "stutter_hit": "Stutter", "vortex_hit": "Vortex", "tile_hit": "Mirror tiles", "shatter_hit": "Shattered glass", "bolt_hit": "Lightning", "glint_hit": "Star glints", "vhs_hit": "VHS tape", "rgbtime_hit": "Colours lag behind", "solar_hit": "Solarize", "pixel_hit": "Pixels", "mirror_hit": "Mirror", "torn": "Glitch",
         "ink": "Comic frame", "negative": "Negative frame", "rays_hit": "Light rays", "aura_hit": "Deep glow", "sheen_hit": "Light sweep", "burn": "Burst of light", "glow": "Crystal glow", "heat_hit": "Heat waves", "shock": "Shock wave",
         "trace": "Glowing outline", "spot": "Spotlight", "grey_hit": "Grey hold", "silence": "Colour drain", "reveal_echo": "Echo trail", "lean": "Leaning horizon", "slow_look": "Slow drift"}
FREEZES = ("freeze_ink", "freeze_trace")                    # the director stops the time for these
def strobe(q, once=False):
    """(light, darkness) q seconds after a hit, measured on 106 hits of five edits: white, dark at 0.1 s, a second and weaker light at 0.17 s, over at 0.35 s.
    Two flashes and never more, for eyes that cannot take it."""
    if once:                                                # right after another hit: one light and no more, see director.gentle
        return math.exp(-q / 0.09) * (q < 0.3), 0.0
    at = lambda xs, ys: float(np.interp(q, xs, ys))
    return at((0, 0.05, 0.085, 0.12, 0.165, 0.2, 0.27, 0.34), (1, 1, 0.2, 0, 0.62, 0.42, 0.1, 0)), at((0.05, 0.085, 0.115, 0.15), (0, 1, 0.8, 0))


LENGTH = {k: e["seconds"] for k, e in KNOWN.items()}
EASES = {"zoom": ("expo", "cubic", "back"), "release": ("cubic", "sine")}


def look(parts):
    """What a viewer sees of a treatment, whatever its effects are called."""
    out = {}
    for f, p, _ in parts:
        for k, v in KNOWN[f]["look"].items():
            out[k] = out.get(k, 0) + v * min(p, 1.2)
    return out


def alike(a, b):
    """0 nothing in common, 1 the same to a viewer."""
    n = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return sum(v * b.get(k, 0) for k, v in a.items()) / n if n else 0.0


def push(idea):
    """How much closer an idea brings the picture."""
    return min(1.0, sum(KNOWN[f]["push"] * min(p, 1.0) for f, p, _ in IDEAS[idea][1]))


def left(idea, off):
    """Is there still something on the hit itself once the effects in off are gone?"""
    parts = [f for f, _, _ in IDEAS[idea][1]]
    return any(f not in off and f not in BEFORE and (f != "drift" or len(parts) == 1) for f in parts)


def clamp(u):
    return min(max(u, 0.0), 1.0)


def ease(kind, u):
    """0 to 1. All of them start or end without a jerk."""
    u = clamp(u)
    if kind == "in":
        return u * u * u
    if kind == "cubic":
        return 1 - (1 - u) ** 3
    if kind == "expo":
        return 1.0 if u >= 1 else 1 - 2 ** (-9 * u)
    if kind == "back":
        return 1 + 2.4 * (u - 1) ** 3 + 1.4 * (u - 1) ** 2
    if kind == "sine":
        return 0.5 - 0.5 * math.cos(math.pi * u)
    return u * u * (3 - 2 * u)


def spring(t, hz, damp):
    if t < 0:
        return 0.0
    w = 6.2832 * hz
    return math.exp(-damp * w * t) * math.sin(w * math.sqrt(1 - damp * damp) * t)


def noise(t, seed):
    i = math.floor(t)
    r = lambda k: (math.sin(k * 127.1 + seed * 311.7) * 43758.5453) % 1 * 2 - 1
    return r(i) + (r(i + 1) - r(i)) * ease("smooth", t - i)


def reach(c):
    """(seconds before, seconds after) its moment in which a cue can change the picture."""
    n, k = c["len"], c["fx"]
    if k in ("omen", "creep", "tilt", "dim", "drain", "outline_build", "lens", "blackout", "leak", "close_in"):
        return n, {"tilt": 0.6, "creep": 0.2, "lens": 0.12, "drain": 0.45}.get(k, 0.05)
    if k == "bars":
        return n, n + 0.7
    if k == "card":
        return n, 0.02
    if k == "snap_zoom":
        return 0.07, 1.4 if c.get("v") == 2 else n + 0.25
    if k == "pull_out":
        return 0.05, n + 0.1
    if k == "step_in":
        return sum(c.get("gaps", [])) + 0.06, n + 0.1
    if k == "breathe":
        return 0.06, n
    return 0.0, n + 0.12


def where(c, d):
    """Screen position of the hit, carried along by the measured camera movement."""
    p = c.get("path") or [[c.get("x", 0.5), c.get("y", 0.42)]]
    i = clamp(d / (len(p) - 1) * 30) * (len(p) - 1) if len(p) > 1 else 0
    a, b = p[int(i)], p[min(int(i) + 1, len(p) - 1)]
    f = i - int(i)
    return a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f


def closer(s, c, k):
    """Zoom by k towards the hit, never so far to the side that the crosshair leaves the picture."""
    s["scale"] += k
    x, y = min(max(c.get("x", 0.5), 0.3), 0.7), min(max(c.get("y", 0.42), 0.3), 0.6)
    s["x"] += (0.5 - x) * k
    s["y"] += (0.5 - y) * k


def most(s, key, v):
    s[key] = max(s[key], v)


def apply(s, t, c):
    """Add one cue to the frame state at time t."""
    k, p, n, d, v = c["fx"], c["p"], max(c["len"], 0.02), t - c["t"], c.get("v", 0)
    a, b = reach(c)
    if not -a <= d <= b:
        return
    gone = lambda q: math.exp(-d / q) if d >= 0 else 0.0
    if k == "snap_zoom":
        rise = ease("smooth", 1 + d / 0.05) if d < 0 else 1.0
        if v == 1:                                          # goes past its goal, comes back, settles
            out = rise if d < 0 else math.exp(-d / (0.32 * n)) * (1 + 0.35 * math.sin(d * 21))
        elif v == 2:                                        # goes in and stays with the outcome
            out = rise if d < 0 else 0.55 + 0.45 * math.exp(-d / 0.12)
            out *= 1 - ease("sine", (d - 0.95) / 0.45)
        else:
            out = rise if d < 0 else 1 - ease(c.get("ease", "expo"), d / n)
        closer(s, c, 0.25 * p * out)
    elif k == "pull_out":                                   # already close on the hit, then the whole scene opens up
        closer(s, c, 0.27 * p * (ease("in", 1 + d / 0.05) if d < 0 else 1 - ease(c.get("ease", "cubic"), d / n)))
    elif k == "creep":
        closer(s, c, 0.11 * p * (ease("in", 1 + d / n) if d < 0 else 1 - ease("cubic", d / 0.2)))
    elif k == "step_in":                                    # one step per hit of the chain, released after the last one
        at, k_ = 0.0, 0.0
        for g in reversed(c.get("gaps", [])):
            at -= g
            k_ += ease("back", (d - at + 0.02) / 0.09) if d >= at - 0.02 else 0
        k_ += ease("back", (d + 0.02) / 0.09) if d >= -0.02 else 0
        closer(s, c, 0.07 * p * k_ * (1 - ease("sine", (d - 0.08) / n)))
    elif k == "drift":                                      # slowly closer to what is left of them
        u = ease(c.get("ease", "sine"), d / n)
        closer(s, c, 0.085 * p * u)
    elif k == "kick":                                       # one knock with a rebound, along the direction of the fight
        q = 1.35 * spring(d, 6.0 + 1.5 * (v % 3), 0.24)
        s["x"] += 0.032 * p * q * math.cos(c.get("dir", 0))
        s["y"] += 0.026 * p * q * math.sin(c.get("dir", 0))
        s["scale"] += 0.03 * p * gone(0.16)
    elif k == "twist":
        s["rot"] += 5.0 * p * spring(d, 4.2 + 0.8 * (v % 2), 0.26) * c.get("sign", 1)
        s["scale"] += 0.085 * p * gone(0.2)
    elif k == "rumble":                                     # heavy and slow, the ground moves
        e = (1 - ease("sine", d / n)) if d >= 0 else 0
        s["x"] += 0.013 * p * e * noise(d * 13, 3 + v)
        s["y"] += 0.017 * p * e * noise(d * 13, 11 + v)
        s["rot"] += 0.9 * p * e * noise(d * 9, 17 + v)
        s["scale"] += 0.055 * p * e
    elif k == "tilt":                                       # the horizon leans over, the hit puts it straight
        u = ease("sine", 1 + d / n) if d < 0 else math.exp(-d / 0.09) * math.cos(d * 17)
        s["rot"] += 4.2 * p * u * c.get("sign", 1)
        s["scale"] += 0.1 * p * abs(u)
    elif k == "radial":
        most(s, "radial", 0.075 * p * gone(0.32 * n))
    elif k == "breathe":                                    # the camera follows a drum between the hits
        u = ease("smooth", 1 + d / 0.06) if d < 0 else 1 - ease("cubic", d / n)
        s["scale"] += 0.03 * p * u
        s["rot"] += 0.5 * p * u * c.get("sign", 0)
    elif k == "flash":
        s["flash"] += 0.34 * p * gone(0.4 * n)
    elif k == "exposure":
        s["expo"] += 1.25 * p * (1 - ease("cubic", d / n))
    elif k == "overburn":
        most(s, "burst", min(p, 1) * math.exp(-(d / (1.2 * n)) ** 1.4))
    elif k == "crystal_glow":
        s["bloom"] += 0.95 * p * (1 - ease("sine", d / n))
    elif k == "dim":                                        # darker, but the fight stays visible, and it is over before the hit
        u = ease("sine", (1 + d / n) * 1.25) * (1 - ease("smooth", 1 + (d - 0.0) / 0.05))
        s["expo"] -= 1.15 * p * u
    elif k == "blackout" and v:                             # 1: fades evenly, 2: falls faster and faster. Black until the hit, never on it
        u = clamp(1 + d / n)
        most(s, "dark", min(1.25 * p, 1) * min(1.0, 1.06 * (u if v == 1 else u ** 1.7)) * (d < -0.004))
    elif k == "veil":                                       # white, but sharp: the outcome shows through at once
        s["veil"] = max(s["veil"], min(0.74 * p, 0.8) * (1 - clamp(d / n))) if d >= -0.004 else s["veil"]
    elif k == "defocus":
        if d >= -0.004:
            most(s, "soft", min(p, 1.2) * (1 - ease("smooth", (d / n - 0.4) / 0.6)))
            light, dark = strobe(max(d, 0), c.get("once"))
            most(s, "blown", min(p, 1.1) * light)
            s["expo"] -= 0.9 * min(p, 1.1) * dark
    elif k == "flicker":                                    # close, blurred and far too bright on the hit, knocked sideways
        if d >= -0.004:                                     # 0: one dark picture and one more flicker, never more, for eyes that cannot take it, 1: the light falls out evenly
            q = max(d, 0.0)
            light, dark = strobe(q, c.get("once"))
            most(s, "soft", min(0.72 * p, 0.8) * (1 - ease("smooth", (q - 0.05) / 0.22)))      # the eye sees light and colour first, the picture itself after a quarter of a second
            most(s, "blown", min(p, 1.1) * light)
            s["expo"] -= 1.0 * min(p, 1.1) * dark
            s["ca"] += 0.005 * p * gone(0.09)
            much, axis = min(p, 1.1) * math.exp(-q / 0.055) * (q < 0.25), c.get("axis", 0)      # a few smeared pictures: sideways, up and down or out of the middle, never the same twice in a row
            s["blur"] = (max(s["blur"][0], 0.1 * much * (axis == 0)), max(s["blur"][1], 0.19 * much * (axis == 1)))
            s["radial"] = max(s["radial"], 0.2 * much * (axis == 2))
            shove = (1.2 * spring(q, 5.0, 0.5) + 0.5 * gone(0.05)) * c.get("push", 1.0)      # one push, no rattling
            s["x"] += 0.012 * p * shove * math.cos(c.get("dir", 0))
            s["y"] += 0.011 * p * shove * math.sin(c.get("dir", 0))
            s["scale"] += 0.17 * p * gone(0.1)
    elif k == "smash":                                      # the picture is thrown up and down (or sideways) so hard that it smears
        if d >= 0:
            side = "x" if v % 2 else "y"
            s["smash"] = (max(s["smash"][0], min(p, 1.3) * math.exp(-d / (0.27 * n))), side == "y")
            s[side] += (0.05 if side == "x" else 0.07) * p * spring(d, 7.5, 0.2) * c.get("push", 1.0)
            s["scale"] += 0.1 * p * gone(0.09)
            light, dark = strobe(d, c.get("once"))
            most(s, "blown", 0.9 * min(p, 1) * light)
            s["expo"] -= 0.8 * min(p, 1) * dark
    elif k == "omen":                                       # broken pictures that announce the hit
        if -n <= d < 0:
            s["omen"] = (v, 1 + d / n, min(p, 1))
    elif k == "flip":                                       # the colours change places: cold for half the time, then warm, then the game again
        if 0 <= d < n:
            s["swap"] = ("cool" if (d < 0.5 * n) != bool(v) else "warm", min(p, 1) * (1 - ease("smooth", (d / n - 0.88) / 0.12)))
    elif k == "bulge":                                      # the lens bends towards the hit and springs back
        if d >= 0:
            s["bulge"] += 0.44 * p * math.exp(-d / (0.3 * n)) * math.cos(d * 15)
    elif k == "swing":                                      # the whole picture tips in space and swings level again
        s["swing"] = (s["swing"][0] + 22 * p * spring(d, 1.9, 0.3) * c.get("sign", 1), s["swing"][1] + 11 * p * spring(d, 2.5, 0.35))
    elif k in ("vortex", "tile", "shatter"):                # bent, multiplied or broken on the hit, whole again right after
        if d >= 0:
            s[k] += p * (spring(d, 2.2, 0.3) if k == "vortex" else math.exp(-d / (0.24 * n)) * (d < 1.6 * n))
            s["at"] = where(c, d)
    elif k in ("vhs", "rgbtime", "solar"):
        if 0 <= d < n:
            most(s, k, min(p, 1) * (1 - ease("sine", d / n)) if k != "solar" else min(p, 1) * (1 - ease("smooth", (d / n - 0.5) / 0.5)))
    elif k == "bolt":                                       # lightning strikes the place of the hit
        if 0 <= d < n:
            s["bolt"], s["at"] = (min(p, 1.2) * (1 - d / n), int(d * 24) + 7 * v), where(c, d)
    elif k in ("rays", "aura", "glint"):
        if d >= 0:
            most(s, k, min(p, 1.2) * (1 - ease("sine", d / n)))
            s["at"] = where(c, d)
    elif k == "sheen":                                      # one band of light runs across
        if 0 <= d < n:
            s["sheen"] = (d / n, min(p, 1.2))
    elif k == "mosaic":                                     # large pixels that get finer until the game is back
        if 0 <= d < n:
            most(s, "pixel", min(p, 1) * (1 - ease("cubic", d / n)))
    elif k == "ink":                                        # the picture melts into purple ink and sets again
        if 0 <= d < n:
            s["tone"] = (2, min(p, 1) * (1 - ease("smooth", (d / n - 0.3) / 0.7)), 0.9 * math.exp(-d / 0.09))
            s["heat"] = (min(p, 1.2) * (11 * math.exp(-d / 0.1) + 2.4 * (1 - ease("sine", d / n))), 0.5 * d)
            most(s, "soft", 0.95 * min(p, 1) * (1 - ease("smooth", (d - 0.03) / 0.2)))      # large soft shapes first, then the picture sets
            most(s, "blown", 0.3 * min(p, 1) * strobe(d, c.get("once"))[0])
    elif k == "prism":                                      # the light of the hit breaks into colours that stay for a moment
        if 0 <= d < n:
            light, dark = strobe(d, c.get("once"))
            s["prism"] = (min(p, 1) * (1 - ease("smooth", (d / n - 0.2) / 0.8)), d / n, v % 2)
            most(s, "blown", 0.9 * min(p, 1) * light)
            s["expo"] -= 0.6 * min(p, 1) * dark
            most(s, "soft", 0.9 * min(p, 1) * (1 - ease("smooth", (d - 0.04) / 0.26)))
            closer(s, c, 0.12 * p * gone(0.1))
    elif k == "heat":
        if 0 <= d < n:
            s["heat"] = (min(p, 3.0) * (1 - ease("sine", d / n)), d)
    elif k == "mirror":                                     # one half shows the other, for a blink
        if 0 <= d < n:
            s["mirror"] = 1 + v % 2
    elif k == "stutter":                                    # every picture stays for a moment; the speed of the fight does not change
        if 0 <= d < n:
            s["step"] = int(d * 11) + 1
    elif k == "card":                                       # the clip floats as a small picture on black and is full size again just before the hit
        if d < 0:
            on, grow = d + n, ease("smooth", 1 + d / 0.17)
            come = ease("cubic", on / 0.3)
            size = 0.62 + 0.035 * on / max(n, 0.5)
            s["card"] = (size + (1 - size) * grow, 0.0, (1 - come) * 0.95, (1 - grow) * 1.6 * math.sin(on * 1.1 + 0.4) * c.get("sign", 1), 1)
    elif k == "window":                                     # small and tipped over its own blurred picture, grows back and ends in a rush
        if 0 <= d < n:
            grow = max(1 - ease("smooth", (d - 0.03) / 0.07), ease("smooth", (d / n - 0.3) / 0.7))      # the hit itself fills the screen
            s["card"] = (0.47 + 0.53 * grow, 0.0, 0.0, -5.0 * (1 - grow) * c.get("sign", 1), 1)
        elif d >= n:
            q = math.exp(-(d - n) / 0.045)
            closer(s, c, 0.16 * p * q)
            most(s, "radial", 0.07 * p * q)
    elif k == "tone":                                       # blown out on the hit, then everything sinks into one colour and stays there
        if 0 <= d < n:
            light = math.exp(-d / (0.15 if c.get("idea") in PICKS else 0.1))      # one light that burns out slowly: his has no dark gap (FYZV 41.8, 42.4)
            s["tone"] = (v % 2, min(p, 1) * (1 - ease("smooth", (d / n - 0.86) / 0.14)), 1.9 * light - 0.3 * ease("sine", d / n))
            most(s, "soft", (0.2 if c.get("idea") in PICKS else 0.42) * p * gone(0.05))
            closer(s, c, 0.16 * p * gone(0.13))
    elif k == "surge":                                      # a fast zoom whose blur can be seen, not only felt
        if 0 <= d < n:
            u = d / n
            closer(s, c, 0.34 * p * (1 - ease("cubic", u)))
            most(s, "radial", 0.085 * min(p, 1.2) * (1 - ease("smooth", (u - 0.25) / 0.75)))
    elif k == "after":                                      # the picture was sharp again for a blink: one more rush towards the hit, blur only, nothing is knocked around
        u = (d - 0.16) / (n - 0.16)
        if 0 < u < 1:
            wave = math.sin(math.pi * u ** 0.6) ** 2
            most(s, "radial", 0.18 * min(p, 1.0) * wave)
            closer(s, c, 0.11 * p * wave)
    elif k == "leak":                                       # coloured light drifts over the picture and is gone just before the hit
        if d < 0:
            u = 1 + d / n
            s["leak"] = (0.6 * min(p, 1.2) * ease("sine", u / 0.45) * (1 - ease("smooth", (u - 0.72) / 0.26)), u)
    elif k == "blackout":                                   # gone for a moment. The explosion itself is never in the dark
        most(s, "dark", min(p, 1) * ease("smooth", (1 + d / n) * 1.9) * (1 - ease("smooth", 1 + (d + 0.012) / 0.035)))
    elif k == "split":
        q = gone(0.45 * n) if not v else (0.6 + 0.4 * noise(d * 30, 5)) * (1 - ease("sine", d / n)) if d >= 0 else 0
        s["ca"] += 0.0085 * p * q
    elif k == "drain":                                      # colour leaves before the hit and returns with it
        if d < 0 and v == 1:                                # all of it, at once, until the hit
            u = ease("sine", clamp(3.2 * (1 + d / n)))      # and hard: white ground, black blocks
            most(s, "grey", min(1.1 * p, 1.0) * u)
            most(s, "hard", u)
        elif d < 0:
            most(s, "grey", min(0.95, 0.72 * p) * ease("sine", (1 + d / n) * 1.2) * (1 if d < -0.02 else 0.3))
        else:
            most(s, "pop", min(p, 1.2) * gone(0.18))
    elif k == "mono_hold":
        u = 1.0 if d < 0.6 * n else 1 - ease("sine", (d - 0.6 * n) / (0.4 * n + 0.05))
        most(s, "grey", min(p, 1) * u)
        s["contrast"] += 0.12 * p * u
    elif k == "crush":
        s["contrast"] += 0.34 * p * (1 - ease("cubic", d / n))
    elif k == "impact_frame":                               # one or two graphic pictures, then the game again
        one = 0.034
        if 0 <= d < one and p > 0.15:
            s["frame"] = ("negative" if v in (1, 2) else "ink", min(p, 1))
        elif v == 3 and one <= d < 2 * one and p > 0.15:
            s["frame"] = ("negative", min(p, 1))
    elif k == "outline_build":                              # the world turns into lines of light; back to normal exactly on the hit
        most(s, "outline", min(p, 1) * ease("smooth", (1 + d / n) * 2.6) * (1 if d < 0 else 0))
    elif k == "outline_trace":
        most(s, "rim", min(p, 1.2) * (1 - ease("cubic", d / n)))
        s["at"] = where(c, d)
    elif k == "wave":
        if 0 <= d < n:
            s["wave"], s["at"] = (d / n, p), where(c, d)
    elif k == "close_in":                                   # the light closes on the enemy; it is over with the explosion
        if -n <= d < -0.004:
            way = c.get("who")                              # the enemy, if they could be followed
            at = tuple(float(np.interp(d, [q[0] for q in way], [q[j] for q in way])) for j in (1, 2)) if way else where(c, 0)
            form = min(c.get("forms") or [None], key=lambda o: abs(o[0] - d) if o else 0)
            if form:                                        # between two outlines it goes on along the way of the enemy
                then = [float(np.interp(form[0], [q[0] for q in way], [q[j] for q in way])) for j in (1, 2)]
                form = [[x + at[0] - then[0], y + at[1] - then[1]] for x, y in form[1]]
            s["shut"] = (min(1 + d / n, 1) * min(p, 1), c.get("size", 0.25), at, form)
    elif k == "spotlight":                                  # everything around the hit steps back
        u = ease("smooth", d / 0.07) * (1 - ease("sine", (d - 0.55 * n) / (0.45 * n + 0.1)))
        s["spot"], s["at"] = p * u, where(c, d)
    elif k == "lens":
        u = ease("smooth", 2 * (1 + d / n)) if d < 0 else 1 - ease("cubic", d / 0.12)
        most(s, "grey", u); most(s, "lens", u)
    elif k == "slices":
        if 0 <= d < n:
            most(s, "slices", min(p, 1))
    elif k == "echo":
        most(s, "echo", 0.6 * min(p, 1.2) * (1 - ease("sine", d / n)))
    elif k == "bars":
        u = ease("sine", (1 + d / n) * 1.4) if d < 0 else 0.0 if v == 1 else 1 - ease("sine", (d - n) / 0.7)      # 1: open again on the hit
        most(s, "bars", 0.105 * min(p, 1.1) * u)
