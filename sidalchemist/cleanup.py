"""Optional tidy-up of a transcription: flatten pitch bends and snap notes to a beat grid.

Works on a copy, so both switches can be toggled and re-rendered without re-transcribing.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .model import Hit, Note, Score

GRIDS = {"off": 0, "1/8": 2, "1/8 triplets": 3, "1/16": 4}      # steps per beat
SLIDE = 0.12        # a note shorter than this next to a near neighbour is part of a bend
WOBBLE = 0.18       # longest excursion treated as vibrato between two equal notes
JOIN = 0.05         # notes closer than this are one continuous sound


def smooth_bends(notes: list[Note]) -> list[Note]:
    """Fold slides, scoops and vibrato steps of a single melodic line into the note they decorate."""
    line = sorted((replace(n) for n in notes), key=lambda n: n.start)
    length = lambda n: n.end - n.start
    touching = lambda a, b: -JOIN < b.start - a.end < JOIN
    # Vibrato across a semitone boundary: A, B, A becomes one A.
    i = 0
    while i + 2 < len(line):
        a, b, c = line[i:i + 3]
        if (a.pitch == c.pitch and abs(b.pitch - a.pitch) <= 1 and length(b) < WOBBLE
                and touching(a, b) and touching(b, c)):
            a.end = c.end
            del line[i + 1:i + 3]
        else:
            i += 1
    # Scoops and slides: hand each fragment's time to the longer neighbour, shortest first.
    while True:
        for i in sorted(range(len(line)), key=lambda k: length(line[k])):
            n = line[i]
            if length(n) >= SLIDE:
                return line
            near = [m for j in (i - 1, i + 1) if 0 <= j < len(line)
                    for m in [line[j]]
                    if abs(m.pitch - n.pitch) <= 2 and length(m) > length(n)
                    and touching(*((m, n) if j < i else (n, m)))]
            if near:
                target = max(near, key=length)
                target.start, target.end = min(target.start, n.start), max(target.end, n.end)
                del line[i]
                break
        else:
            return line


def fit_grid(onsets: list[float], duration: float) -> list[float]:
    """Beat times fitted to note onsets, for sources whose stated tempo cannot be trusted."""
    t = np.asarray(onsets, float)
    if len(t) < 8:
        return []
    bpms = np.arange(70.0, 180.05, 0.05)
    z = np.exp(2j * np.pi * np.outer(bpms * 4 / 60.0, t)).mean(axis=1)    # sixteenth-note phase
    prior = np.exp(-0.5 * (np.log2(bpms / 115.0) / 0.6) ** 2)             # settles 2:3 ambiguities
    k = int(np.argmax(np.abs(z) * prior))
    step = 15.0 / bpms[k]
    first = (np.angle(z[k]) / (2 * np.pi) * step) % step
    return [float(x) for x in np.arange(first, duration + 4 * step, 4 * step)]


def grid_points(beats: list[float], per_beat: int, duration: float) -> np.ndarray:
    """Subdivide the detected beats, so the grid follows a band that speeds up or slows down."""
    b = np.asarray(beats, float)
    period = float(np.median(np.diff(b)))
    before = np.arange(b[0] - period, -period, -period)[::-1]
    after = np.arange(b[-1] + period, duration + 2 * period, period)
    b = np.concatenate([before, b, after])
    return np.concatenate([np.linspace(a, c, per_beat, endpoint=False) for a, c in zip(b, b[1:])] + [b[-1:]])


def _snap(grid: np.ndarray, t: float) -> int:
    i = int(np.clip(np.searchsorted(grid, t), 1, len(grid) - 1))
    return i - 1 if t - grid[i - 1] <= grid[i] - t else i


def quantize_notes(notes: list[Note], grid: np.ndarray) -> list[Note]:
    """Snap starts and ends; a note never vanishes and the longest wins a duplicate slot."""
    best: dict[tuple, Note] = {}
    for n in notes:
        i = _snap(grid, n.start)
        j = max(i + 1, _snap(grid, n.end))
        q = replace(n, start=float(grid[i]), end=float(grid[min(j, len(grid) - 1)]))
        key = (i, n.pitch)
        if key not in best or q.end > best[key].end:
            best[key] = q
    return sorted((n for n in best.values() if n.end > n.start), key=lambda n: (n.start, -n.pitch))


def _one_per_slot(notes: list[Note], originals: list[Note], grid: np.ndarray) -> list[Note]:
    """A melodic line keeps only the longest of the notes that land on the same step."""
    best: dict[int, Note] = {}
    for n in sorted(originals, key=lambda n: n.end - n.start):
        best[_snap(grid, n.start)] = n
    return quantize_notes(list(best.values()), grid)


def clean(score: Score, smooth: bool = False, quantize: str = "off", bpm: float | None = None) -> Score:
    if quantize not in GRIDS:
        raise ValueError(f"unknown quantize grid {quantize!r}")
    lines = {k: list(getattr(score, k)) for k in ("lead", "vocal", "bass")}
    harmony, drums, tempo, beats = score.harmony, score.drums, score.tempo, score.beats
    if smooth:
        lines = {k: smooth_bends(v) for k, v in lines.items()}
    per_beat = GRIDS[quantize]
    if per_beat:
        every = [n.start for v in lines.values() for n in v] + [h.time for h in drums]
        if bpm:
            fitted = fit_grid(every, score.duration)
            phase = fitted[0] if fitted else 0.0
            tempo, beats = float(bpm), [float(x) for x in np.arange(phase, score.duration + 60 / bpm, 60 / bpm)]
        if len(beats) >= 2:
            grid = grid_points(beats, per_beat, score.duration)
            lines = {k: _one_per_slot(v, v, grid) for k, v in lines.items()}
            harmony = quantize_notes(harmony, grid)
            hits = {(h.kind, _snap(grid, h.time)): h for h in drums}
            drums = sorted((Hit(float(grid[i]), k, h.velocity) for (k, i), h in hits.items()),
                           key=lambda h: h.time)
    return replace(score, harmony=harmony, drums=drums, tempo=tempo, beats=beats, **lines)
