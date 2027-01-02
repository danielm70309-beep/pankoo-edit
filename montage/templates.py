"""Template library: JSON files that choose algorithms, not only strengths.

A template is a flat set of values. Words pick an algorithm (how speed moves, how the
camera moves, what a cut looks like, what the picture is made of). Numbers tune it.
Files in templates/ ship with the app; your own live in my_templates/."""
import copy
import json
import math
import os
import re
from pathlib import Path

from . import approach, fx, taste
from .media import MediaError, ROOT

ZOOMS = ("none", "strike", "punch", "push", "pull", "steps", "float")
SHAKES = ("none", "blast", "jolt", "jitter", "sway")
LOOKS = ("none", "vhs", "manga", "duotone", "dream", "glitch", "noir", "neon")
SOUNDS = ("none", "boom", "air", "tape", "zap")
CUTS = ("cut", "whip", "slide", "zoom", "spin", "flash", "dip", "glitch", "smear", "dissolve", "window", "strip", "wipe", "flare", "blink", "luma", "push", "pixels", "circle", "clock", "blocks", "blinds", "flip3d", "portal", "frame", "iris", "swipe", "warp", "rgb", "stack", "ring")
BUILDS = ("none", "dark", "grey", "outline", "mono")         # what the picture does just before a kill
OPENS = ("strong", "quiet")
CLOSES = ("kill", "chain")
WORDS = {"open": OPENS, "close": CLOSES, "zoom_shape": ZOOMS, "shake_shape": SHAKES, "look": LOOKS, "sound": SOUNDS, "build": BUILDS,
         "approach": ("auto",) + approach.NAMES}            # how this style thinks, see approach.py
# name: (default, low, high)
NUMBERS = {
    # choosing and pacing plays (seconds of real gameplay). fight: longest run-up to a kill. velocity: how much time
    # may slow down after a fight or before it; a fight itself always runs at real speed and nothing is ever faster
    "p_kill": (1, 0, 3), "p_chain": (1, 0, 3), "p_single": (1, 0, 3), "pickiness": (0.35, 0, 0.9),
    "gap": (0.9, 0.5, 1.6), "setup": (1.3, 0.5, 4), "tail": (0.9, 0.45, 2.5), "shortest": (1.0, 0.7, 4), "longest": (6, 2, 12),
    "fight": (2.6, 1, 8), "reach": (4.3, 1.5, 5), "velocity": (0.6, 0, 1.4),
    "w_idle": (0.5, 0, 2), "flow": (0.3, 0, 2), "arc": (0, 0, 2),
    # listening
    "w_beat": (1, 0, 3), "w_kick": (1, 0, 3), "w_snare": (1, 0, 3), "w_hat": (0.5, 0, 3),
    # camera and picture
    "zoom": (0.05, 0, 0.30), "shake": (0.007, 0, 0.03), "every": (0, 0, 1), "flash": (0.12, 0, 0.25),
    "drain": (0, 0, 1), "invert": (0, 0, 1), "smear": (0, 0, 1.5), "wave": (0, 0, 1), "glow": (0, 0, 1), "ca": (0.003, 0, 0.015), "bloom": (0.25, 0, 0.7), "echo": (0, 0, 0.7), "slices": (0, 0, 1),
    # the build-up before a kill, the burst of light on it, camera motion blur, clips that melt into each other
    "build_len": (0.42, 0.15, 1.2), "burst": (0, 0, 1), "burst_len": (0.2, 0.05, 0.6), "blur": (0, 0, 1), "melt": (0.4, 0.12, 0.9),
    "lead": (0, 0, 1.5), "linger": (0, 0, 1), "fade_out": (0.3, 0.3, 2), "fade_in": (0, 0, 1.5),
    "trans": (1, 0, 1.3), "cuts": (0.75, 0, 1), "span": (0.12, 0.05, 0.35),
    "contrast": (0.05, -0.1, 0.3), "sat": (1.05, 0, 2), "temp": (0, -0.12, 0.12), "tint": (0, 0, 1),
    "sharpen": (0.12, 0, 0.5), "vignette": (0.06, 0, 0.5), "grain": (0, 0, 0.06), "bars": (0, 0, 0.13), "look_amount": (1, 0, 1),
    # sound
    "sfx": (0.5, 0, 1.2), "music": (0.85, 0, 1), "duck": (0.22, 0, 0.7), "riser": (0, 0, 1), "breath": (0.4, 0, 1)}
COLOURS = {"shadow": "#101018", "light": "#ffffff", "spark": "#ffffff"}
STRIKE = {"zoom": .26, "shake": .024, "flash": .2, "ca": .008, "bloom": .5, "glow": .9, "wave": .9, "smear": .8, "trans": 1.1,
          "contrast": .2, "vignette": .16, "drain": .8, "breath": .8}       # what a kill needs to be felt
INFO = ("id", "name", "version", "category", "about", "music", "gameplay", "research")
OLD = {"Aggressive velocity": "impact", "Smooth velocity": "smooth_flow", "After Effects inspired": "overedit",
       "Cinematic": "cinematic", "Hard-hitting montage": "impact", "Clean competitive": "crystal_clarity",
       "Minecraft CPvP": "double_tap", "Valorant": "valorant_flick"}
SLIDERS = {"effects": 1, "shake": 1, "transitions": 1, "slowmo": 1, "grading": 0.8, "music": 1, "sfx": 0, "game": 0, "pickiness": 0.35,
           "readability": 0.5, "blur": 0, "saturation": 1,
           # on top of the style: strengths of single things, your own colours, extra seconds
           "zoom": 1, "light": 1, "pulse": 1, "joins": 1, "duck": 1, "brightness": 0, "contrast": 0, "warmth": 0, "sharpen": 0, "vignette": 0, "grain": 0,
           "bars": 0, "tint": 0, "before": 0, "after": 0, "fade": 0, "combo": 1,
           # switches: 1 may be used, 0 never
           **{f"fx_{k}": 1 for k in fx.KINDS}, "fx_look": 1, "fx_freeze": 1, **{f"tr_{k}": 1 for k in CUTS if k != "cut"}, "tr_front": 1}
RANGE = {"blur": (0, 1), "brightness": (-1, 1), "contrast": (-1, 1), "warmth": (-1, 1), "sharpen": (0, 1), "vignette": (0, 1), "grain": (0, 1), "bars": (0, 1), "tint": (0, 1),
         "combo": (0, 1), "before": (0, 1.5), "after": (0, 1), "fade": (0, 1.5), **{k: (0, 1) for k in SLIDERS if k[:3] in ("fx_", "tr_")}}       # all others: 0 to 2
LENGTHS = ("pickiness", "combo", "before", "after", "fade")          # these change how long the shots are: the edit has to be arranged again
EFFECTS = ("zoom", "flash", "invert", "ca", "bloom", "vignette", "grain", "echo", "slices", "look_amount", "wave", "glow", "drain", "burst")
HOME = Path(os.environ.get("MONTAGE_HOME", ROOT))
SHIPPED = Path(__file__).resolve().parent.parent / "templates"
MINE = HOME / "my_templates"


def clean(raw):
    """Check a template from any source. Unknown keys are refused, and so is anything about speed."""
    if not isinstance(raw, dict) or not str(raw.get("name", "")).strip():
        raise ValueError("This is not a Pankoo Edits template.")
    out = {"id": re.sub(r"[^a-z0-9_]", "_", str(raw.get("id") or raw["name"]).lower())[:60],
           "name": str(raw["name"])[:60], "version": int(raw.get("version", 1)),
           "category": str(raw.get("category", "Mine"))[:40]}
    for k in ("about", "music", "gameplay"):
        out[k] = str(raw.get(k, ""))[:600]
    out["research"] = [str(x)[:40] for x in raw.get("research", [])][:12]
    v, given = {}, {k: x for k, x in raw.get("values", {}).items() if k != "game"}   # older files had a clip volume
    extra = set(given) - set(NUMBERS) - set(WORDS) - set(COLOURS) - {"transitions"}
    if extra & {"speed", "slow", "fast", "pre", "hold", "step_fps"}:
        raise ValueError("This template changes gameplay speed, which Pankoo Edits does not do.")
    if extra:
        raise ValueError(f"Unknown template settings: {', '.join(sorted(extra))}")
    way = given.get("approach", "auto")
    if way == "auto":                                       # older and learned files: told from their values
        rough = {k: given.get(k, d) for k, (d, _, _) in NUMBERS.items()} | {k: given.get(k, w[0]) for k, w in WORDS.items()}
        way = approach.guess(out["id"], rough)
    given["approach"] = way
    usual = approach.ALL[way]["pace"] if way in approach.ALL else {}
    for k, (default, lo, hi) in NUMBERS.items():
        x = float(given.get(k, usual.get(k, default)))
        if not math.isfinite(x):
            raise ValueError(f"{k} is not a number.")
        v[k] = min(max(x, lo), hi)
    for k, allowed in WORDS.items():
        v[k] = given.get(k, {"zoom_shape": "punch", "shake_shape": "blast", "sound": "boom", "look": "none"}.get(k, allowed[0]))
        if v[k] not in allowed:
            raise ValueError(f"{k} must be one of: {', '.join(allowed)}")
    for k, default in COLOURS.items():
        v[k] = str(given.get(k, default))
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", v[k]):
            raise ValueError(f"{k} must be a colour like #a040ff")
    v["transitions"] = [c for c in given.get("transitions", ["whip", "zoom"]) if c in CUTS] or ["cut"]
    out["values"] = v
    return out


def load():
    """All templates by id. A broken file is reported, never fatal."""
    found, broken = {}, []
    for folder, mine in ((SHIPPED, False), (MINE, True)):
        for f in sorted(folder.glob("*.json")):
            try:
                t = clean(json.loads(f.read_text("utf8")))
                if t["id"] in found and not mine:
                    continue
                t["mine"] = mine
                found[t["id"]] = t
            except (ValueError, TypeError, OSError, KeyError) as e:
                broken.append(f"{f.name}: {e}")
    return found, broken


def save(t, replace=False):
    t = clean(t)
    taken = load()[0]
    base, n = t["id"], 2
    while not replace and t["id"] in taken and not taken[t["id"]]["mine"]:
        t["id"], n = f"{base}_{n}", n + 1
    MINE.mkdir(parents=True, exist_ok=True)
    (MINE / f"{t['id']}.json").write_text(json.dumps(t, indent=1), "utf8")
    return t["id"]


def rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def blend(a, b, w):
    """Mix two value sets. Numbers and colours meet in the middle; words stay with a."""
    out = copy.deepcopy(a)
    for k in NUMBERS:
        out[k] = a[k] + (b[k] - a[k]) * w
    for k in COLOURS:
        out[k] = "#" + "".join(f"{round(x + (y - x) * w):02x}" for x, y in zip(rgb(a[k]), rgb(b[k])))
    return out


def tune(v, sliders, override):
    s, k = copy.deepcopy(v), {**SLIDERS, **(sliders or {})}
    calm = 1 - (k["readability"] - 0.5) * (1.4 if k["readability"] > 0.5 else 0.8)      # 50 % is the style as it is
    for key in EFFECTS:
        s[key] *= k["effects"] * calm
    s["every"] *= calm
    s["shake"] *= k["shake"] * calm
    s["trans"] *= k["transitions"]
    # The recording keeps its own colours unless you ask for the template's look
    paint = min(max(float(k["grading"]), 0.0), 1.0)
    for key in ("contrast", "temp", "tint", "sharpen", "vignette", "grain", "ca", "invert", "bloom", "glow"):
        s[key] *= paint * (float(k["tint"]) if key in ("temp", "tint") else 1)      # a tint gives grey walls a colour: only if you ask for it
    s["sat"] = float(k["saturation"])                       # your choice as well: 1 is the recording, whatever the style says
    s["paint"] = paint
    # Readable means fewer effects, not weak ones: a weak effect of any kind looks like the same small shake
    s["force"], s["force_shake"] = min(k["effects"] * max(calm, 0.8), 1.6), min(k["shake"] * calm, 1.6)      # strength of every cue
    s["fewer"] = min(max(2 * k["readability"] - 1, 0), 1)   # 0: as the style wants it, 1: only the hits that matter
    s["velocity"] *= float(k["slowmo"])
    s["blur"] = float(k["blur"])                            # motion blur is your choice, never the template's
    if paint < 0.1:
        s["look"] = "none"
    if k["effects"] < 0.05:
        s["build"] = "none"
    for key in ("sfx", "music", "duck"):
        s[key] *= k[key]
    s["zoom"] *= k["zoom"] * k["fx_zoom"]
    s["shake"] *= k["fx_shake"]
    s["flash"] *= k["light"] * k["fx_flash"]
    s["force_zoom"], s["force_light"], s["force_pulse"], s["often"] = (float(k[x]) for x in ("zoom", "light", "pulse", "joins"))
    s["off"] = sorted(f for kind, names in fx.KINDS.items() if k["fx_" + kind] < 0.5 for f in names)
    s["no_joins"] = [c for c in (*CUTS, "front") if k.get("tr_" + c, 1) < 0.5]
    s["freeze"] = k["fx_freeze"] >= 0.5
    if k["fx_look"] < 0.5:
        s["look"] = "none"
    s["own"] = [float(k[x]) for x in ("brightness", "contrast", "warmth")]      # your colours come after the style's, so they work without it as well
    for key, most in (("sharpen", 0.5), ("vignette", 0.5), ("grain", 0.05), ("bars", 0.12)):
        s[key] += most * k[key]
    for key, more in (("lead", "before"), ("linger", "after"), ("fade_out", "fade")):
        s[key] += k[more]
    s["combo"] = s["reach"] if k["combo"] >= 0.5 else 0.0          # the combo in front of a kill, see planner.plays
    s["ask"] = [float(k["before"]), float(k["after"])]      # seconds you want to see, not only allow, see planner.plays
    s["pickiness"] = min(max(float(k["pickiness"]), 0), 0.95)
    s["game"] = min(max(float(k["game"]), 0), 1.5)
    for key, value in (override or {}).items():
        if key in s:
            s[key] = value
    for key, (_, lo, hi) in NUMBERS.items():
        s[key] = min(max(float(s[key]), lo), hi)
    return s


def resolve(name, sliders=None, second=None, share=0.0, sections=None, override=None, made=None, blur=None):
    """Everything the engine needs, as plain data: a list of parts along the edit."""
    lib, _ = load()

    def values(n):
        n = OLD.get(n, n)
        if n not in lib:
            raise ValueError(f"The template “{n}” is missing. Pick another one.")
        v = lib[n]["values"]
        if lib[n]["category"] == "Learned":                 # pacing can be measured in a finished video, the strength of its effects cannot
            v = {**v, **{k: max(v[k], .8 * x) for k, x in STRIKE.items()}, "zoom_shape": "strike", "shake_shape": "blast",
                 "span": min(v["span"], .16), "transitions": [c for c in v["transitions"] if c != "dip"] or ["whip", "zoom"]}
        return tune(v, sliders, override)
    parts = [{"to": 1.0, "main": values(name), "second": values(second) if second else None, "share": share or 0.0,
              "id": OLD.get(name, name)}]
    if sections:
        parts = [{"to": min(1.0, float(x["to"])), "main": values(x["template"]), "second": None, "share": 0.0,
                  "id": OLD.get(x["template"], x["template"])} for x in sorted(sections, key=lambda x: x["to"])]
        parts[-1]["to"] = 1.0
    if made and OLD.get(name, name) == "auto":              # worked out for this song and these clips by auto.py
        parts = [{"to": float(x["to"]), "main": tune(x["values"], sliders, override), "second": parts[0]["second"],
                  "share": share or 0.0, "id": "auto"} for x in made]
    for p in parts:
        for v in filter(None, (p["main"], p["second"])):
            v["spare"] = p["id"] == "auto"                  # Auto leaves most of the fight clean, see director.philosophy
            taste.apply(v)
            v["blur_spec"] = blur                           # None: the natural one, see blur.py
    return {"parts": parts}


def at(look, position, index=0):
    """The values for one shot. With two styles, numbers are mixed and whole algorithms
    are shared out between the shots in the chosen proportion."""
    p = next((x for x in look["parts"] if position < x["to"] - 1e-6), look["parts"][-1])
    if not p["second"] or p["share"] <= 0:
        return p["main"]
    mixed = blend(p["main"], p["second"], p["share"])
    if (index * 0.618034 + 0.31) % 1 < p["share"]:
        for k in list(WORDS) + ["transitions"]:
            mixed[k] = p["second"][k]
    return mixed
