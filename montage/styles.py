"""Editing presets. All effect values are at 100% on the sliders."""
import copy

# beats: shot length; slow/fast: speed at impact / limit elsewhere; pre: source seconds per output second
BASE = dict(beats=4, slow=0.55, fast=2.4, pre=1.25, zoom=0.08, shake=0.012, flash=0.22, ca=0.006,
            bloom=0.35, blur=0.5, trans=1.0, sfx=0.6, game=0.8, music=0.85, duck=0.25,
            contrast=0.10, sat=1.10, temp=0.0, sharpen=0.25, vignette=0.12, grain=0.0, bars=0.0)
PRESETS = {
    "Aggressive velocity": dict(slow=0.45, fast=2.6, pre=1.5, zoom=0.10, shake=0.016, flash=0.26),
    "Smooth velocity": dict(beats=8, slow=0.6, fast=1.9, pre=1.1, zoom=0.05, shake=0.005, flash=0.10,
                            ca=0.003, blur=0.7, sfx=0.35, sharpen=0.15),
    "After Effects inspired": dict(slow=0.45, fast=2.5, pre=1.4, zoom=0.11, shake=0.014, ca=0.010,
                                   bloom=0.55, blur=0.7, flash=0.25, vignette=0.2),
    "Cinematic": dict(beats=8, slow=0.6, fast=1.6, pre=1.0, zoom=0.05, shake=0.005, flash=0.08, ca=0.002,
                      bloom=0.4, contrast=0.16, sat=0.95, temp=-0.04, vignette=0.28, grain=0.02, bars=0.09),
    "Hard-hitting montage": dict(beats=4, slow=0.5, pre=1.35, zoom=0.12, shake=0.020, flash=0.28, sfx=0.9,
                                 duck=0.35),
    "Clean competitive": dict(slow=0.7, fast=1.6, pre=1.05, zoom=0.03, shake=0.003, flash=0.0, ca=0.0,
                              bloom=0.0, blur=0.2, trans=0.5, sfx=0.2, contrast=0.06, sat=1.05, vignette=0.0),
    "Minecraft CPvP": dict(beats=4, slow=0.55, pre=1.2, zoom=0.08, shake=0.018, bloom=0.5, sat=1.12,
                           contrast=0.06),
    "Valorant": dict(beats=4, slow=0.5, pre=1.35, zoom=0.09, shake=0.007, ca=0.007, bloom=0.2, sat=1.05,
                     contrast=0.10),
}
SLIDERS = {"velocity": 1, "effects": 1, "shake": 1, "motion_blur": 1, "transitions": 1, "grade": 1,
           "sfx": 1, "readability": 0.5, "reference": 1}


def resolve(name, sliders=None, reference=None):
    s = {**BASE, **PRESETS.get(name, {})}
    k = {**SLIDERS, **(sliders or {})}
    if reference and k["reference"]:
        r = k["reference"]
        for key, value in reference["style"].items():
            s[key] += (value - s[key]) * r
    # Readability above the middle calms anything that hides the picture
    calm = 1 - max(0, k["readability"] - 0.5) * 1.4
    s["slow"] = max(0.35, 1 - (1 - s["slow"]) * k["velocity"])
    s["fast"] = min(3.0, 1 + (s["fast"] - 1) * k["velocity"])
    s["pre"] = 1 + (s["pre"] - 1) * k["velocity"]
    for key in ("zoom", "flash", "ca", "bloom", "vignette", "grain"):
        s[key] *= k["effects"] * calm
    s["shake"] *= k["shake"] * calm
    s["blur"] *= k["motion_blur"] * calm
    s["trans"] *= k["transitions"]
    s["contrast"] *= k["grade"]
    s["temp"] *= k["grade"]
    s["sat"] = 1 + (s["sat"] - 1) * k["grade"]
    s["sfx"] *= k["sfx"]
    s["zoom"] = min(s["zoom"], 0.25)
    s["shake"] = min(s["shake"], 0.04)
    return copy.deepcopy(s)
