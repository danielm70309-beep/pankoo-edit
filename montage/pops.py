"""Hears totem pops. Minecraft plays one fixed recording for every pop, the player's own and other players', so a
matched filter finds it under explosions, voices and music. The pattern was learned from 29 pops seen in the hotbar."""
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

SR, LEAD, SURE = 24000, 0.2, 0.12                           # the pattern starts LEAD seconds before the pop
FILE = Path(__file__).with_name("totem.npy")


def flat(x):
    """Level every frequency over time, so a loud blast does not cover a quieter sound."""
    f, _, z = signal.stft(x, SR, nperseg=512, noverlap=384)
    z = z / (ndimage.uniform_filter(np.abs(z), 9) + 1e-4)
    z[:int(500 / f[1])] = 0
    return signal.istft(z, SR, nperseg=512, noverlap=384)[1][:len(x)].astype(np.float32)


def match(x, pattern):
    """(second, likeness 0..1) of every place in the flattened sound that contains the pattern."""
    n, half = len(pattern), len(pattern) // 2
    x = np.r_[np.zeros(half, np.float32), x, np.zeros(half, np.float32)]
    if len(x) < n:
        return []
    power = signal.fftconvolve(x ** 2, np.ones(n, np.float32), "valid")
    c = np.abs(signal.fftconvolve(x, pattern[::-1], "valid")) / np.sqrt(np.maximum(power, 0.05 * np.median(power) + 1e-6)) / np.linalg.norm(pattern)
    at, _ = signal.find_peaks(c, height=SURE, distance=int(0.12 * SR))
    return [((k - half) / SR + LEAD, min(1.0, float(c[k]))) for k in at]


def heard(audio, seen=()):
    """Pops of other players: [(second, likeness)]. `seen` are the player's own pops, read from the hotbar."""
    if len(audio) < SR or not np.any(audio):
        return []
    found = match(flat(audio), np.load(FILE).astype(np.float32))
    one = []
    for t, c in found:                                      # two peaks this close are one moment
        if one and t - one[-1][0] < 0.25:
            one[-1] = max(one[-1], (t, c), key=lambda p: p[1])
        else:
            one.append((t, c))
    for s in seen:
        near = [p for p in one if -0.15 <= s - p[0] <= 0.7]
        if near:
            one.remove(max(near, key=lambda p: p[0] if p[0] <= s + .05 else -1))
    return [(t, c) for t, c in one if t > 0]
