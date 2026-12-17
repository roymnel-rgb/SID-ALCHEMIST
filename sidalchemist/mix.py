"""Render the chips, place them in stereo and master."""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .arrange import PANS, Arrangement
from .audio import SR
from .driver import compile_chip
from .sid import SID

TAIL = 1.5
CURVES = (0.5, 0.45, 0.55, 0.48, 0.52, 0.42, 0.58, 0.5)   # real chips differ slightly


@dataclass
class MixSettings:
    chip_gain_db: list[float] = field(default_factory=list)
    chip_pan: list[float] = field(default_factory=list)     # -1..1
    width: float = 1.0
    original_drums_db: float = 0.0
    original_backing_db: float = 0.0
    master_db: float = 0.0
    loudness: float = -14.0
    ceiling_db: float = -1.0
    reverb: float = 0.0


def render_chips(arr: Arrangement, progress=None, cancel=None) -> list[np.ndarray]:
    seconds = arr.duration + TAIL

    def one(chip: int) -> np.ndarray:
        if cancel:
            cancel()
        cyc, reg, val, total = compile_chip(arr, chip, seconds)
        sid = SID(arr.model, SR, curve=CURVES[chip % len(CURVES)])
        try:
            x = sid.render_exact(cyc, reg, val, total)
        finally:
            sid.close()
        return x - x.mean()

    out = []
    with ThreadPoolExecutor(max_workers=min(arr.chips, os.cpu_count() or 1)) as pool:
        for i, x in enumerate(pool.map(one, range(arr.chips))):
            out.append(x)
            if progress:
                progress((i + 1) / arr.chips)
    return out


def _db(x: float) -> float:
    return 10 ** (x / 20)


def limit(audio: np.ndarray, ceiling: float) -> np.ndarray:
    """Look-ahead peak limiter."""
    peak = np.max(np.abs(audio), axis=0)
    look = int(0.004 * SR)
    env = maximum_filter1d(peak, size=2 * look + 1)
    gain = np.minimum(1.0, ceiling / np.maximum(env, 1e-9))
    gain = uniform_filter1d(gain, size=look)
    return np.clip(audio * gain, -ceiling, ceiling).astype(np.float32)


def mix(arr: Arrangement, chips: list[np.ndarray], settings: MixSettings | None = None,
        original_drums: np.ndarray | None = None, backing: np.ndarray | None = None) -> np.ndarray:
    import pyloudnorm
    from pedalboard import Compressor, HighpassFilter, Pedalboard, Reverb

    s = settings or MixSettings()
    n = max(len(c) for c in chips)
    out = np.zeros((2, n), np.float32)
    pans = PANS[arr.chips]
    for i, c in enumerate(chips):
        pan = s.chip_pan[i] if i < len(s.chip_pan) else pans[i]
        pan = max(-1.0, min(1.0, pan * s.width))
        gain = _db(s.chip_gain_db[i] if i < len(s.chip_gain_db) else 0.0) / math.sqrt(arr.chips)
        a = (pan + 1) * math.pi / 4
        out[0, :len(c)] += c * gain * math.cos(a)
        out[1, :len(c)] += c * gain * math.sin(a)
    sid_rms = float(np.sqrt(np.mean(out ** 2)) + 1e-9)
    for stem, level_db, target in ((original_drums, s.original_drums_db, 0.6),
                                   (backing, s.original_backing_db, 1.6)):
        if stem is not None:
            m = min(n, stem.shape[1])
            rms = float(np.sqrt(np.mean(stem ** 2)) + 1e-9)
            out[:, :m] += stem[:, :m] * (sid_rms / rms * target * _db(level_db))

    fx = [HighpassFilter(cutoff_frequency_hz=28)]
    if s.reverb > 0:
        fx.append(Reverb(room_size=0.35, wet_level=s.reverb, dry_level=1.0 - s.reverb / 2, width=1.0))
    fx.append(Compressor(threshold_db=-16, ratio=2.0, attack_ms=12, release_ms=160))
    out = Pedalboard(fx)(out, SR)

    loud = pyloudnorm.Meter(SR).integrated_loudness(out.T) if n > SR // 2 else -23.0
    if np.isfinite(loud):
        out = out * _db(min(30.0, s.loudness - loud))
    out = limit(out * _db(s.master_db), _db(s.ceiling_db))
    fade = min(n, int(0.02 * SR))
    out[:, -fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out
