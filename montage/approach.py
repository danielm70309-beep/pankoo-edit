"""Editing philosophies. A template says how strong things are and how they are coloured; its approach says how the editor
thinks: how often anything happens at all, what a big moment looks like, when time slows down, how clips are joined, what
the edit listens to and what is never done.

density   share of the kills that get a full treatment. The rest is left clean or gets a small accent.
rest      seconds of recovery after a full treatment
small     share of double taps, chains and pops that get a small accent
pulse     camera breathing with the song between the hits, 0 for none
like      taste for each effect. What is missing here is never used.
heroes    ways to stage the best moment, in order of preference
time      slow motion: out = after a kill, in = when a clip arrives, freeze = share of big moments that stop for a moment
joins     taste for each transition, cut included
grade     how the colours follow the song: calm parts, hard parts (saturation, contrast)
pace      defaults for templates that do not say otherwise
only      kind of moment that is ever treated, if the edit has one
asks      sliders the style would like to have. They are moved when you pick it, where you can see and change them"""

from . import taste

ALL = {
    "cinematic": {
        "about": "patient, wide, few effects; time slows down after the kill and the picture breathes",
        "density": 0.55, "rest": 2.6, "small": 0.12, "pulse": 0.0, "layers": 2, "sync": "phrase",
        "like": {"glint": 0.5, "rays": 0.6, "aura": 0.7, "sheen": 0.4, "drift": 1.5, "pull_out": 1.2, "creep": 1.3, "tilt": 0.9, "dim": 1.2, "spotlight": 1.2, "exposure": 0.8, "crystal_glow": 0.6, "drain": 1.0,
                 "mono_hold": 0.5, "rumble": 0.5, "wave": 0.35, "blackout": 0.5, "bars": 1.6, "radial": 0.25, "lens": 0.7},
        "heroes": ["roll_in", "spot_hero", "mono_flood", "dark_breath"],
        "time": {"out": 0.95, "in": 0.35, "freeze": 0.12, "depth": 0.38, "hold": 1.1}, "joins": {"cut": 1.0, "dissolve": 1.3, "dip": 0.9, "flare": 0.6, "blink": 0.3},
        "grade": ((0.86, -0.02), (1.02, 0.04)), "pace": {"fight": 4.4, "lead": 0.55, "linger": 0.55, "fade_out": 1.3, "velocity": 1.0}},
    "aggressive": {
        "about": "hard cuts, short shots, knocks from the direction of the fight, a graphic frame on the biggest hits",
        "density": 0.72, "rest": 1.3, "small": 0.55, "pulse": 0.35, "layers": 3, "sync": "drums",
        "like": {"shatter": 0.8, "bolt": 0.8, "vortex": 0.7, "tile": 0.6, "smash": 1.1, "bulge": 0.8, "stutter": 0.5, "flip": 0.4, "snap_zoom": 1.2, "kick": 1.5, "twist": 1.0, "rumble": 1.0, "radial": 1.0, "impact_frame": 1.2, "split": 0.9, "crush": 1.1, "flash": 0.5,
                 "step_in": 1.1, "dim": 0.7, "blackout": 0.7, "slices": 0.2, "echo": 0.3, "wave": 0.5, "drain": 0.5, "creep": 0.7, "exposure": 0.6, "mono_hold": 0.4, "outline_trace": 0.35},
        "heroes": ["impact_frames", "tension_snap", "blackout_burst", "freeze_ink", "signal_loss"],
        "time": {"out": 0.25, "in": 0.1, "freeze": 0.3, "depth": 0.5, "hold": 0.25}, "joins": {"cut": 2.2, "whip": 1.0, "zoom": 0.8, "flash": 0.35, "spin": 0.4},
        "grade": ((0.95, 0.0), (1.06, 0.06)), "pace": {"fight": 2.6, "velocity": 0.6}},
    "velocity": {
        "about": "one flowing movement: clips glide in and out of slow motion, the camera never jerks",
        "density": 0.7, "rest": 1.7, "small": 0.2, "pulse": 0.0, "layers": 2, "sync": "beats",
        "like": {"vortex": 0.6, "tile": 0.5, "rgbtime": 0.6, "swing": 0.9, "bulge": 0.7, "aura": 0.6, "sheen": 0.6, "pull_out": 1.4, "creep": 1.0, "drift": 1.1, "radial": 0.9, "wave": 0.8, "echo": 1.0, "exposure": 0.9, "crystal_glow": 0.8, "snap_zoom": 0.6,
                 "tilt": 0.8, "mono_hold": 0.5, "outline_trace": 0.6, "drain": 0.6, "spotlight": 0.5, "dim": 0.6},
        "heroes": ["glide_hero", "tension_snap", "freeze_trace", "mono_flood"],
        "time": {"out": 1.0, "in": 0.85, "freeze": 0.35, "depth": 0.3, "hold": 0.8}, "joins": {"cut": 0.6, "zoom": 1.2, "whip": 1.0, "wipe": 1.0, "dissolve": 0.6, "spin": 0.5},
        "grade": ((0.95, 0.0), (1.04, 0.03)), "pace": {"fight": 3.0, "linger": 0.35, "fade_out": 0.9, "velocity": 1.0}},
    "combo": {
        "about": "about the hands: every step of a chain moves the camera a little, the last hit lets go",
        "density": 0.5, "rest": 1.5, "small": 0.85, "pulse": 0.15, "layers": 2, "sync": "drums",
        "like": {"rgbtime": 0.5, "shatter": 0.5, "bulge": 0.8, "smash": 0.7, "swing": 0.5, "step_in": 2.0, "kick": 1.0, "snap_zoom": 0.9, "twist": 1.1, "crystal_glow": 0.9, "split": 0.6, "radial": 0.7, "crush": 0.7, "pull_out": 0.9, "wave": 0.6, "exposure": 0.5, "echo": 0.4, "drain": 0.4, "creep": 0.4},
        "heroes": ["tension_snap", "glide_hero", "impact_frames", "freeze_trace", "quiet_hero"],
        "time": {"out": 0.35, "in": 0.2, "freeze": 0.15, "depth": 0.45, "hold": 0.3}, "joins": {"cut": 2.0, "zoom": 0.9, "whip": 0.8, "slide": 0.6},
        "grade": ((0.97, 0.0), (1.04, 0.03)), "pace": {"fight": 5.0, "p_chain": 1.9, "velocity": 0.6}},
    "clean": {
        "about": "the gameplay speaks: straight cuts on the beat, nearly nothing on top, one staged kill",
        "density": 0.3, "rest": 3.5, "small": 0.08, "pulse": 0.0, "layers": 1, "sync": "beats",
        "like": {"snap_zoom": 1.0, "pull_out": 1.0, "exposure": 0.7, "drift": 1.0, "kick": 0.5, "crystal_glow": 0.5, "creep": 0.8, "crush": 0.4, "radial": 0.4},
        "heroes": ["quiet_hero", "tension_snap", "dark_breath"],
        "time": {"out": 0.3, "in": 0.0, "freeze": 0.0, "depth": 0.5, "hold": 0.3}, "joins": {"cut": 4.0, "dissolve": 0.4},
        "grade": ((1.0, 0.0), (1.0, 0.0)), "pace": {"fight": 3.4, "velocity": 0.6}},
    "raw": {
        "about": "no effects at all, only cuts and timing",
        "density": 0.0, "rest": 9.0, "small": 0.0, "pulse": 0.0, "layers": 0, "sync": "beats", "like": {}, "heroes": [],
        "time": {"out": 0.0, "in": 0.0, "freeze": 0.0, "depth": 1.0, "hold": 0.0}, "joins": {"cut": 1.0},
        "grade": ((1.0, 0.0), (1.0, 0.0)), "pace": {"velocity": 0.0}},
    "dream": {
        "about": "soft light, floating camera, colours that swell with the song; nothing hits hard",
        "density": 0.6, "rest": 2.2, "small": 0.3, "pulse": 0.12, "layers": 2, "sync": "phrase",
        "like": {"glint": 1.0, "rgbtime": 0.5, "rays": 1.0, "aura": 1.3, "sheen": 0.8, "heat": 0.7, "exposure": 1.3, "crystal_glow": 1.5, "echo": 1.2, "drift": 1.3, "pull_out": 1.0, "outline_trace": 0.9, "wave": 0.7, "drain": 0.7, "tilt": 0.6, "creep": 0.9, "mono_hold": 0.4, "overburn": 0.6},
        "heroes": ["glide_hero", "outline_release", "freeze_trace", "dark_breath", "roll_in"],
        "time": {"out": 0.9, "in": 0.5, "freeze": 0.15, "depth": 0.35, "hold": 0.8}, "joins": {"cut": 0.6, "dissolve": 1.5, "flare": 1.1, "wipe": 0.8},
        "grade": ((0.92, -0.03), (1.08, 0.0)), "pace": {"fight": 3.4, "linger": 0.5, "fade_out": 1.2, "velocity": 1.0}},
    "glitch": {
        "about": "the picture itself breaks: torn lines, split colours, negatives, in short bursts with calm between them",
        "density": 0.6, "rest": 1.8, "small": 0.35, "pulse": 0.1, "layers": 2, "sync": "drums",
        "like": {"vhs": 1.2, "rgbtime": 1.2, "solar": 0.8, "tile": 0.7, "mosaic": 1.2, "stutter": 1.1, "flip": 1.0, "mirror": 0.6, "heat": 0.5, "slices": 1.5, "split": 1.4, "impact_frame": 1.0, "echo": 0.9, "kick": 0.6, "twist": 0.5, "crush": 0.7, "blackout": 0.6, "snap_zoom": 0.6, "drain": 0.5, "mono_hold": 0.5, "radial": 0.4, "dim": 0.4},
        "heroes": ["signal_loss", "impact_frames", "blackout_burst", "freeze_ink"],
        "time": {"out": 0.35, "in": 0.1, "freeze": 0.4, "depth": 0.45, "hold": 0.3}, "joins": {"cut": 1.4, "glitch": 1.2, "smear": 0.8, "blink": 0.6},
        "grade": ((0.9, 0.0), (1.05, 0.05)), "pace": {"fight": 2.8, "velocity": 0.6}},
    "ink": {
        "about": "comic pages: still black and white frames on the hits, panels that open, colour only where it matters",
        "density": 0.65, "rest": 1.6, "small": 0.25, "pulse": 0.0, "layers": 2, "sync": "drums",
        "like": {"solar": 0.8, "shatter": 0.5, "mirror": 0.5, "flip": 0.4, "stutter": 0.5, "impact_frame": 1.6, "crush": 1.2, "kick": 1.0, "snap_zoom": 0.9, "mono_hold": 1.0, "spotlight": 0.8, "twist": 0.6, "radial": 0.6, "outline_trace": 0.6, "dim": 0.6, "step_in": 0.7},
        "heroes": ["freeze_ink", "impact_frames", "mono_flood"],
        "time": {"out": 0.3, "in": 0.0, "freeze": 0.7, "depth": 0.5, "hold": 0.3}, "joins": {"cut": 1.8, "strip": 1.0, "window": 0.7, "blink": 0.5},
        "grade": ((1.0, 0.02), (1.0, 0.06)), "pace": {"fight": 2.8, "velocity": 0.6}},
    "stage": {
        "about": "the kill is staged with light: the world goes dim or colourless before it and returns with it",
        "density": 0.55, "rest": 2.4, "small": 0.15, "pulse": 0.0, "layers": 2, "sync": "phrase",
        "like": {"bolt": 0.9, "glint": 0.6, "shatter": 0.6, "rays": 1.0, "aura": 0.7, "smash": 0.4, "dim": 1.4, "drain": 1.3, "blackout": 1.0, "overburn": 1.0, "exposure": 1.1, "drift": 1.0, "spotlight": 0.9, "pull_out": 0.9, "creep": 0.8, "mono_hold": 0.8, "rumble": 0.5, "snap_zoom": 0.6, "kick": 0.45,
                 "crystal_glow": 0.7, "outline_trace": 0.5, "wave": 0.4, "lens": 0.8},
        "heroes": ["blackout_burst", "mono_flood", "dark_breath", "spot_hero"],
        "time": {"out": 0.75, "in": 0.25, "freeze": 0.1, "depth": 0.4, "hold": 0.6}, "joins": {"cut": 1.0, "dissolve": 1.1, "dip": 0.4, "window": 0.5, "flare": 0.5, "whip": 0.3},
        "grade": ((0.9, 0.0), (1.05, 0.04)), "pace": {"fight": 3.0, "velocity": 0.8}},
    "outline": {
        "about": "light drawn on the edges of the world: one full outline moment, afterwards only traces of it",
        "density": 0.6, "rest": 2.2, "small": 0.25, "pulse": 0.0, "layers": 2, "sync": "phrase",
        "like": {"glint": 0.7, "bolt": 0.6, "sheen": 0.9, "rays": 0.8, "aura": 0.8, "outline_trace": 1.3, "crystal_glow": 1.1, "wave": 0.9, "exposure": 1.0, "pull_out": 1.0, "drift": 1.0, "echo": 0.7, "creep": 0.8, "dim": 0.7, "drain": 0.6, "tilt": 0.6, "radial": 0.5, "snap_zoom": 0.6, "kick": 0.4},
        "heroes": ["outline_release", "freeze_trace", "glide_hero", "spot_hero"],
        "time": {"out": 0.75, "in": 0.35, "freeze": 0.2, "depth": 0.35, "hold": 0.6}, "joins": {"cut": 0.9, "dissolve": 1.0, "whip": 0.6, "zoom": 0.6, "wipe": 0.6},
        "grade": ((0.88, 0.0), (1.08, 0.02)), "pace": {"fight": 3.2, "velocity": 0.9}},
    "precision": {
        "about": "for aim: the crosshair stays readable, small sharp accents in the direction of the flick, the last kill stops",
        "density": 0.5, "rest": 1.6, "small": 0.1, "pulse": 0.12, "layers": 2, "sync": "beats",
        "like": {"snap_zoom": 1.2, "kick": 0.9, "split": 0.7, "radial": 0.8, "crush": 0.8, "impact_frame": 0.6, "drain": 0.7, "creep": 0.8, "pull_out": 0.8, "mono_hold": 0.7, "exposure": 0.5, "drift": 0.6, "dim": 0.4},
        "heroes": ["freeze_ink", "tension_snap", "mono_flood"],
        "time": {"out": 0.5, "in": 0.3, "freeze": 0.3, "depth": 0.42, "hold": 0.4}, "joins": {"cut": 2.2, "whip": 1.1, "zoom": 0.6, "slide": 0.3},
        "grade": ((0.97, 0.0), (1.03, 0.03)), "pace": {"fight": 4.5, "velocity": 0.8}},
    "whiteout": {
        "about": "clean gameplay and long looks; every kill falls into black and comes back in white. That one thing repeats on purpose",
        "density": 1.0, "rest": 2.2, "small": 0.0, "pulse": 0.0, "layers": 1, "sync": "beats",
        "like": {"blackout": 1.4, "veil": 1.5, "drift": 0.8, "creep": 0.5}, "heroes": ["white_out_hero"], "motif": "white_out", "light": 2.6,
        "time": {"out": 0.35, "in": 0.0, "freeze": 0.0, "depth": 0.5, "hold": 0.6}, "joins": {"cut": 1.1, "dip": 1.4, "dissolve": 1.2, "whip": 1.0},
        "grade": ((1.0, 0.0), (1.0, 0.0)), "pace": {"fight": 4.6, "linger": 0.9, "fade_out": 1.1, "velocity": 0.5}},
    "focus": {
        "about": "fast and hard: every kill goes dark, blows out and loses focus for a moment. That one thing repeats on purpose",
        "density": 1.0, "rest": 2.0, "small": 0.3, "pulse": 0.2, "layers": 2, "sync": "drums",
        "like": {"blackout": 1.4, "defocus": 1.5, "kick": 1.0, "crush": 0.9, "split": 0.6}, "heroes": ["focus_hero"], "motif": "focus_hit",
        "time": {"out": 0.15, "in": 0.0, "freeze": 0.0, "depth": 0.55, "hold": 0.2}, "joins": {"cut": 1.2, "whip": 1.5, "dip": 0.8, "zoom": 0.5, "flash": 0.5},
        "grade": ((1.0, 0.0), (1.0, 0.03)), "pace": {"fight": 2.8, "velocity": 0.4}},
    "pure": {
        "about": "the combo is left completely alone: hard cuts, a blink of darkness before the kill and one shake on it. That one thing repeats on purpose",
        "density": 1.0, "rest": 1.4, "small": 0.0, "pulse": 0.0, "layers": 1, "sync": "drums",
        "like": {"blackout": 1.4, "kick": 1.4}, "heroes": ["blink_hero"], "motif": "blink_hit", "only": "kill",
        "time": {"out": 0.0, "in": 0.0, "freeze": 0.0, "depth": 0.6, "hold": 0.0}, "joins": {"cut": 1.0}, "asks": {"blur": 0.8},
        "grade": ((1.0, 0.0), (1.0, 0.0)), "pace": {"fight": 5.0, "velocity": 0.0}},
    "zayy": {
        "about": "a blink of darkness and a hard, bright, blurred kill, each one staged a little differently; between them the fight stays clean, only now and then a strong drum gets a short move",
        "density": 1.0, "rest": 0.7, "small": 0.5, "pulse": 0.0, "layers": 2, "sync": "drums",
        "like": {"heat": 1.4, "defocus": 1.4, "tone": 1.5, "window": 1.4, "surge": 1.3, "blackout": 1.4, "flicker": 1.6, "smash": 1.4, "flip": 1.0, "bulge": 0.9, "rays": 0.9, "leak": 1.0, "kick": 0.9, "card": 1.0, "close_in": 1.5, "ink": 1.2, "prism": 1.2}, "calm": (1.2, 2.6), "heroes": ["zayy_close_hero", "zayy_hero"],
        "motif": "zayy_hit", "motifs": ["zayy_close", "zayy_melt", "zayy_tone", "zayy_focus", "zayy_surge", "zayy_drain", "zayy_bars", "zayy_prism", "zayy_ink", "zayy_smash", "zayy_flip", "zayy_rays", "zayy_warp"], "ticks": ["tick_tone", "tick_surge"], "more": ["zayy_glitch", "zayy_swirl", "zayy_window", "white_out", "smash_hit", "knock", "roll", "bulge_hit", "swing_hit", "stutter_hit", "vortex_hit", "tile_hit", "shatter_hit", "bolt_hit", "glint_hit", "vhs_hit", "rgbtime_hit", "solar_hit", "pixel_hit", "mirror_hit", "torn", "ink", "aura_hit", "sheen_hit", "glow", "shock", "trace", "spot", "reveal_echo", "focus_hit"],
             "swipe": True, "portal": True, "slides": True, "front": True, "light": 4.2, "between": [("tone", 0.8, 0.46), ("surge", 0.8, 0.26)],
        "time": {"out": 1.0, "best": True, "in": 0.0, "freeze": 0.0, "depth": 0.5, "hold": 0.3}, "joins": {"cut": 0.6, "stack": 1.1, "ring": 0.5, "slide": 0.6, "smear": 0.5, "glitch": 0.5, "circle": 0.4, "flip3d": 0.4, "pixels": 0.4, "frame": 1.7, "iris": 1.2, "luma": 0.7, "push": 0.6, "warp": 1.9, "whip": 0.9, "zoom": 0.9, "spin": 0.4, "rgb": 0.5, "dip": 0.5}, "asks": {"blur": 0.8},
        "grade": ((1.0, 0.0), (1.0, 0.0)), "pace": {"fight": 3.6, "velocity": 0.8}},
}
NAMES = tuple(ALL)
# A signature is allowed to come back on every kill
MOTIFS = {w for a in ALL.values() if a.get("motif") for w in [a["motif"], *a.get("motifs", []), *a.get("more", []), *a["heroes"]]}

# The styles that ship with the program. Everything else (learned, duplicated, imported) is sorted by its values.
SHIPPED = {"cinematic": "cinematic", "impact": "aggressive", "kill_impact": "aggressive", "overedit": "aggressive", "jugg": "combo", "phonk_aura": "aggressive",
           "trap_snare": "aggressive", "smooth_flow": "velocity", "combo_rush": "combo", "double_tap": "combo", "countdown": "combo", "crystal_clarity": "clean",
           "raw_sync": "raw", "kill_reel": "clean", "dreamwave": "dream", "glitch": "glitch", "datamosh": "glitch", "vhs": "glitch", "manga": "ink", "crystal_noir": "ink",
           "valorant_flick": "precision", "ref_outline": "outline", "ref_neon": "outline", "ref_blackout": "stage", "ref_stone_fire": "stage", "ref_ember": "stage",
           "ref_lens": "stage", "ref_window": "stage", "ref_pink": "dream", "ref_long_melt": "velocity", "ref_quick_cuts": "precision", "ref_one_take": "cinematic",
           "year_two": "whiteout", "ht2_focus": "focus", "clean_combo": "pure", "zayyloll": "zayy"}
# what the build-up of a template means for its best moment
SIGNATURE = {"dark": "blackout_burst", "grey": "mono_flood", "outline": "outline_release", "mono": "lens_hero"}


def guess(ident, v):
    """The approach of a template that does not name one."""
    if ident in SHIPPED:
        return SHIPPED[ident]
    look, build = v.get("look", "none"), v.get("build", "none")
    zoom, shake = v.get("zoom", 0.05), v.get("shake", 0.007)
    if v.get("zoom_shape") == "none" and shake < 0.002:
        return "raw"
    if look in ("manga", "noir"):
        return "ink"
    if look in ("glitch", "vhs"):
        return "glitch"
    if look == "dream":
        return "dream"
    if build == "outline" or look == "neon":
        return "outline"
    if build != "none":
        return "stage"
    if v.get("zoom_shape") == "push":
        return "cinematic"
    if v.get("zoom_shape") in ("float", "pull"):
        return "velocity"
    if v.get("zoom_shape") == "steps":
        return "combo"
    hard = 0.5 * min(zoom / 0.26, 1) + 0.5 * min(shake / 0.024, 1)
    return "aggressive" if hard > 0.3 else "clean" if hard < 0.12 else "combo" if v.get("p_chain", 1) > 1.5 else "precision"


def pick(game, drive, kinds, calm, recent=()):
    """Approaches that suit a song, best first. drive: 0 calm to 1 hard. kinds: sections of the used part. calm: share of quiet song.
    recent: approaches of the last edits, newest first. They step back, so the next edit is another kind of edit."""
    score = {"aggressive": 0.25 + 1.0 * drive, "combo": 0.45 + 0.55 * drive, "velocity": 0.95 - 0.5 * abs(drive - 0.5), "stage": 0.72 - 0.3 * abs(drive - 0.5) + 0.2 * ("drop" in kinds),
             "outline": 0.66 - 0.4 * abs(drive - 0.45), "cinematic": 1.0 - 0.95 * drive + 0.3 * calm, "dream": 0.85 - 0.8 * drive + 0.2 * calm,
             "ink": 0.15 + 0.6 * drive, "clean": 0.45}
    if game == "valorant":
        score = {"precision": 1.2, "aggressive": 0.3 + 0.8 * drive, "velocity": 0.85 - 0.4 * abs(drive - 0.5), "cinematic": 0.9 - 0.8 * drive, "clean": 0.5, "stage": 0.55, "ink": 0.2 + 0.5 * drive}
    for back, k in enumerate(recent):
        if k in score:
            score[k] -= 0.7 * 0.8 ** back
    for k, v in taste.NOW.get("way", {}).items():           # ways of editing you liked, or did not
        if k in score:
            score[k] += v
    return sorted(score, key=lambda k: -score[k])
