"""Synthetic recordings and a synthetic song with exactly known hit times."""
import subprocess
import wave

import cv2
import numpy as np

from montage.media import SR, tool

HITS = {"clip_a": [2.0, 2.4, 6.5], "clip_b": [3.0, 7.0, 7.35], "clip_c": [2.5, 5.5], "clip_d": [3.2, 8.0]}
BPM, DROP_BEAT = 128, 16


def boom(seed):
    t = np.arange(int(SR * 0.6)) / SR
    noise = np.random.default_rng(seed).normal(0, 1, len(t))
    return (0.8 * np.sin(2 * np.pi * 70 * t) + 0.25 * noise) * np.exp(-t / 0.09)


def save_wav(path, y):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR)
        f.writeframes((np.clip(y, -1, 1) * 32000).astype("<i2").tobytes())


def clip(folder, name, hits, seconds=10, fps=60, size=(640, 360)):
    rng = np.random.default_rng(len(name) + int(hits[0] * 10))
    w, h = size
    world = cv2.resize(rng.integers(40, 150, (30, 90, 3), np.uint8), (w * 3, h * 2), interpolation=cv2.INTER_NEAREST)
    y = rng.normal(0, 0.004, int(SR * seconds))
    for k, t in enumerate(hits):
        b = boom(k)
        i = int(t * SR)
        y[i:i + len(b)] += b[:len(y) - i]
    save_wav(folder / f"{name}.wav", y * 0.9)
    out = folder / f"{name}.mp4"
    p = subprocess.Popen([tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-i", str(folder / f"{name}.wav"), "-c:v", "libx264", "-preset",
                          "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)],
                         stdin=subprocess.PIPE)
    for n in range(int(seconds * fps)):
        t = n / fps
        x = int(w + w * 0.6 * np.sin(t * 0.8 + len(hits)))
        f = world[int(h * .4):int(h * .4) + h, x:x + w].copy()
        for k in hits:
            i = int(round(k * fps))
            if n >= i and n < i + 12:
                r = int(h * (0.38 - 0.02 * (n - i)))
                cv2.circle(f, (w // 2, h // 2), r, (255, 235, 255), -1)
        cv2.drawMarker(f, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    return out


def song(folder, bpm=BPM, seconds=40, offset=0.25, name="song"):
    y = np.zeros(int(seconds * SR))
    beat, k, drop = 60 / bpm, 0, offset + DROP_BEAT * 60 / bpm * 2
    t = np.arange(int(SR * .25)) / SR
    kick = np.sin(2 * np.pi * np.cumsum(50 + 120 * np.exp(-t / .03)) / SR) * np.exp(-t / .1)
    rng = np.random.default_rng(1)
    snare = rng.normal(0, 1, len(t)) * np.exp(-t / .05)
    beats = []
    while offset + k * beat < seconds - .5:
        at = offset + k * beat
        i, loud = int(at * SR), 0.8 if at >= drop - .01 else 0.18
        y[i:i + len(kick)] += kick * loud
        if k % 2:
            y[i:i + len(snare)] += snare * loud * .35
        beats.append(at); k += 1
    tt = np.arange(len(y)) / SR
    y += np.where(tt >= drop, .15, .03) * np.sin(2 * np.pi * 55 * tt)
    save_wav(folder / f"{name}.wav", y * .8)
    return folder / f"{name}.wav", beats, drop
