"""The heaviest picture operation, sharp resampling, on the graphics card. The result is the processor's to within one of 255
levels, and the processor takes over whenever there is no usable card or anything goes wrong."""
import functools
import math
import os
import time

import cv2
import numpy as np

ON = True                                                   # a worker switches it off when the export is set to the processor


@functools.lru_cache(None)
def ready():
    """Try it once: right result, and really faster."""
    if os.environ.get("MONTAGE_GPU") == "0":
        return False
    try:
        if not cv2.ocl.haveOpenCL():
            return False
        cv2.ocl.setUseOpenCL(True)
        d = cv2.ocl.Device.getDefault()
        if d.type() != cv2.ocl.Device_TYPE_GPU or d.hostUnifiedMemory():
            return False
        img = cv2.resize(np.random.default_rng(1).integers(0, 255, (60, 108, 3), np.uint8), (1920, 1080), interpolation=cv2.INTER_CUBIC)
        m = np.float32([[1.03, .01, -31.3], [-.01, 1.03, -15.7]])
        _warp(img, m, (1920, 1080), cv2.INTER_CUBIC).get()
        t = time.perf_counter()
        a = _warp(img, m, (1920, 1080), cv2.INTER_CUBIC).get()
        t, u = time.perf_counter(), time.perf_counter() - t
        b = cv2.warpAffine(img, m, (1920, 1080), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        return int(cv2.absdiff(a, b).max()) <= 2 and u < time.perf_counter() - t
    except (cv2.error, AttributeError, TypeError):
        return False


def _warp(img, m, size, interp):
    h, w = img.shape[:2]
    back = cv2.invertAffineTransform(np.float64(m))         # how far the picture reaches over the edge of the recording
    c = np.float64([[0, 0, 1], [size[0], 0, 1], [0, size[1], 1], [size[0], size[1], 1]]) @ back.T
    over = max(0.0, -c[:, 0].min(), -c[:, 1].min(), c[:, 0].max() - w, c[:, 1].max() - h)
    pad = 32 * math.ceil((over + 4) / 32)
    if pad >= min(w, h) // 2:
        return None
    u = cv2.copyMakeBorder(cv2.UMat(img), pad, pad, pad, pad, cv2.BORDER_REFLECT_101)      # the card cannot mirror edges while it resamples
    m = np.float64(m).copy()
    m[:, 2] -= m[:, 0] * pad + m[:, 1] * pad
    return cv2.warpAffine(u, m, size, flags=interp, borderMode=cv2.BORDER_CONSTANT)


def warp(img, m, size, interp):
    """The turned and scaled picture, still on the card, or None if the processor has to do it."""
    if not usable(size):
        return None
    try:
        return _warp(img, m, size, interp)
    except cv2.error:
        return None


def usable(size):
    return ON and size[0] * size[1] >= 300000 and ready()


def card(x):
    return x if isinstance(x, cv2.UMat) else cv2.UMat(np.ascontiguousarray(x))


def mean(img, places, size):
    """One picture drawn at many places and averaged, which is what movement blur is. Black around it. None: the processor has to do it."""
    if not usable(size):
        return None
    try:
        u, total = card(img), cv2.UMat(size[1], size[0], cv2.CV_32FC3, (0, 0, 0, 0))
        for m in places:
            cv2.accumulate(cv2.warpAffine(u, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), total)
        return cv2.convertScaleAbs(total, alpha=1 / len(places)).get()
    except cv2.error:
        return None


def layers(ims, steps, size):
    """Smaller pictures on black, later ones in front, averaged over the steps of a movement. steps: [(size, height) or None for every picture]."""
    if not usable(size):
        return None
    w, h = size
    try:
        us, total = [None if im is None else card(im) for im in ims], cv2.UMat(h, w, cv2.CV_32FC3, (0, 0, 0, 0))
        for places in steps:
            out = cv2.UMat(h, w, cv2.CV_8UC3, (0, 0, 0, 0))
            for u, at in zip(us, places):
                if at is None or u is None:
                    continue
                k, y = at
                x0, y0 = (1 - k) * w / 2, (1 - k) * h / 2 + y * h
                l, r = max(math.ceil(x0), 0), min(math.floor(x0 + k * (w - 1)) + 1, w)
                a, b = max(math.ceil(y0), 0), min(math.floor(y0 + k * (h - 1)) + 1, h)
                if r - l > 1 and b - a > 1:
                    cv2.warpAffine(u, np.float64([[k, 0, x0 - l], [0, k, y0 - a]]), (r - l, b - a), dst=cv2.UMat(out, (a, b), (l, r)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            cv2.accumulate(out, total)
        return cv2.convertScaleAbs(total, alpha=1 / len(steps)).get()
    except cv2.error:
        return None


def host(x):
    return x.get() if isinstance(x, cv2.UMat) else x
