"""Beat, onset, drop and energy analysis with NumPy/SciPy only."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from .media import load_audio

SR, HOP, WIN = 22050, 256, 1024
FPS = SR / HOP


def _norm(x):
    p = np.percentile(x, 98) if len(x) else 0
    return np.clip(x / p, 0, 1.5) if p > 1e-9 else np.zeros_like(x)


def onset_bands(y):
    """Spectral flux per band. Frame i is centred on sample i*HOP."""
    y = np.pad(y, (WIN // 2, WIN))
    n = (len(y) - WIN) // HOP
    window = np.hanning(WIN)
    freqs = np.fft.rfftfreq(WIN, 1 / SR)
    bands = {"low": (30, 150), "mid": (150, 2500), "high": (5000, 11000), "all": (30, 11000)}
    masks = {k: (freqs >= a) & (freqs < b) for k, (a, b) in bands.items()}
    flux = {k: np.zeros(n) for k in bands}
    energy = {k: np.zeros(n) for k in bands}
    prev = None
    for s in range(0, n, 2048):                       # chunks keep long songs out of RAM
        idx = np.arange(s, min(s + 2048, n))
        frames = y[idx[:, None] * HOP + np.arange(WIN)] * window
        mag = np.abs(np.fft.rfft(frames, axis=1))
        log = np.log1p(20 * mag / WIN * 4)
        before = np.vstack([log[:1] if prev is None else prev, log[:-1]])
        diff = np.maximum(log - before, 0)
        prev = log[-1:]
        for k, m in masks.items():
            flux[k][idx] = diff[:, m].mean(1)
            energy[k][idx] = np.sqrt((mag[:, m] ** 2).sum(1))
    return flux, energy


def local_tempo(env):
    """Beat period in frames for every frame, from windowed autocorrelation."""
    size, step = int(12 * FPS), int(3 * FPS)
    lags = np.arange(int(FPS * 60 / 200), int(FPS * 60 / 60) + 1)
    prior = np.exp(-0.5 * (np.log2(60 * FPS / lags / 125) / 0.7) ** 2)
    rows, centres = [], []
    for s in range(0, max(1, len(env) - size // 2), step):
        seg = env[s:s + size]
        seg = seg - seg.mean()
        n = 2 ** int(np.ceil(np.log2(2 * len(seg) + 4 * lags[-1])))
        ac = np.fft.irfft(np.abs(np.fft.rfft(seg, n)) ** 2)
        g = lambda k: ac[lags * k] / max(ac[0], 1e-9)
        rows.append((g(1) + 0.5 * g(2) + 0.25 * g(4)) * prior)
        centres.append(s + len(seg) / 2)
    # Viterbi: follow real tempo changes, ignore one-window jumps
    rows = np.array(rows)
    jump = 3.0 * np.abs(np.log2(lags[:, None] / lags[None, :]))
    score, back = rows[0].copy(), []
    for r in rows[1:]:
        total = score[None, :] - jump
        back.append(total.argmax(1))
        score = r + total.max(1)
    path = [int(score.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    return np.interp(np.arange(len(env)), centres, lags[path[::-1]])


def track_beats(env, period):
    """Dynamic-programming beat tracker that follows a time-varying period."""
    env = gaussian_filter1d(env, 1.5)
    env = env / (env.std() + 1e-9)
    score, back = env.copy(), np.full(len(env), -1)
    for i in range(len(env)):
        p = period[i]
        lo, hi = int(i - 2 * p), int(i - p / 2)
        if hi <= 0:
            continue
        prev = np.arange(max(lo, 0), hi)
        cand = score[prev] - 100 * np.log((i - prev) / p) ** 2
        j = cand.argmax()
        if cand[j] > 0:
            score[i] += cand[j]
            back[i] = prev[j]
    tail = max(0, len(env) - int(period[-1] * 1.5))
    i = tail + int(score[tail:].argmax())
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    return np.array(beats[::-1])


def analyse(path):
    y = load_audio(path, sr=SR, channels=1)[:, 0]
    if len(y) < SR * 3:
        raise ValueError("The music file is shorter than 3 seconds.")
    if np.abs(y).max() < 1e-4:
        raise ValueError("The music file is silent.")
    flux, energy = onset_bands(y)
    env = _norm(flux["all"]) + 0.8 * _norm(flux["low"])
    env = np.maximum(env - uniform_filter1d(env, int(FPS * 0.4)), 0)
    period = local_tempo(env)
    beats = track_beats(env, period)
    t = lambda i: i * HOP / SR

    level = _norm(uniform_filter1d(energy["all"], int(FPS * 1.0)))
    bass = _norm(uniform_filter1d(energy["low"], int(FPS * 0.8)))
    strength = _norm(maximum_filter1d(env, 7))

    onsets = []
    for band, label in (("low", "kick"), ("mid", "snare"), ("high", "hat")):
        b = _norm(np.maximum(flux[band] - uniform_filter1d(flux[band], int(FPS * 0.3)), 0))
        for p in find_peaks(b, height=0.3, distance=int(FPS * 0.09))[0]:
            onsets.append({"t": round(float(t(p)), 4), "band": label, "s": round(float(min(b[p], 1)), 3)})
    onsets.sort(key=lambda o: o["t"])

    # Drop: loudness and bass over the next 4 s far above the previous 4 s
    w = int(4 * FPS)
    mix = _norm(energy["all"]) + 1.5 * _norm(energy["low"])
    c = np.concatenate([[0], np.cumsum(mix)])
    rise = np.zeros(len(mix))
    if len(mix) > 2 * w:
        i = np.arange(w, len(mix) - w)
        rise[i] = (c[i + w] - 2 * c[i] + c[i - w]) / w
    drops = []
    for p in find_peaks(rise, height=max(0.35, 0.5 * rise.max()), distance=w)[0]:
        if len(beats):
            near = beats[np.abs(beats - p) < period[p] * 1.2]
            # the beat with the biggest step up between the beat before and the beat after
            q = int(period[p])
            step_up = [(c[min(k + q, len(mix))] - 2 * c[k] + c[max(k - q, 0)]) for k in near]
            p = near[int(np.argmax(step_up))] if len(near) else p
        drops.append({"t": round(float(t(p)), 4), "s": round(float(min(rise[p] if rise[p] > 0 else .5, 1.5)), 3)})

    beat_t = t(beats)
    gaps = np.diff(beat_t)
    gaps = gaps[np.abs(gaps / np.median(gaps) - 1) < 0.12] if len(gaps) else gaps
    # Downbeat phase: the beat of four that carries most bass and change
    phase = int(np.argmax([strength[beats[k::4]].mean() if len(beats[k::4]) else 0 for k in range(4)]))
    step = max(1, int(FPS / 20))
    wave_n = 2000
    chunk = max(1, len(y) // wave_n)
    return {"path": str(path), "duration": len(y) / SR,
            "bpm": round(float(60 / gaps.mean()), 2) if len(gaps) else 0,
            "bpm_min": round(float(60 * FPS / period.max()), 1), "bpm_max": round(float(60 * FPS / period.min()), 1),
            "beats": [{"t": round(float(b), 4), "s": round(float(min(strength[i], 1)), 3), "down": k % 4 == phase}
                      for k, (b, i) in enumerate(zip(beat_t, beats))],
            "onsets": onsets, "drops": drops,
            "energy": [round(float(v), 3) for v in (0.6 * level + 0.4 * bass)[::step]],
            "energy_dt": step / FPS,
            "wave": [round(float(np.abs(y[i:i + chunk]).max()), 3) for i in range(0, chunk * wave_n, chunk) if i < len(y)]}
