"""Tempo, beats, key, chords, structure, drums and a genre suggestion."""
from __future__ import annotations

import numpy as np

from .model import Chord, Hit, Section

SR_A = 22050
HOP = 512
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def tempo_and_beats(y: np.ndarray, sr: int = SR_A) -> tuple[float, list[float]]:
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP, trim=False)
    beats = librosa.frames_to_time(frames, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    if len(beats) >= 8:
        # A least-squares fit over the beat grid is finer than the frame-quantised estimate.
        period = np.median(np.diff(beats))
        # Count beats gap by gap: dividing the total span by a rough period drifts on long songs.
        idx = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(beats) / period)))])
        period = np.polyfit(idx, beats, 1)[0]
        tempo = 60.0 / period
    while tempo and tempo < 75:
        tempo *= 2
    while tempo > 185:
        tempo /= 2
    return float(tempo or 120.0), [float(b) for b in beats]


def chroma(y: np.ndarray, sr: int = SR_A) -> np.ndarray:
    import librosa
    return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)


def key_of(profile: np.ndarray, chords: list[Chord] | None = None) -> tuple[str, float]:
    """Krumhansl-Schmuckler, with the chord progression breaking relative major/minor ties."""
    scores = []
    for tonic in range(12):
        for mode, ref in (("major", MAJOR), ("minor", MINOR)):
            r = np.corrcoef(profile, np.roll(ref, tonic))[0, 1]
            r = 0.0 if np.isnan(r) else float(r)
            if chords:
                total = sum(c.end - c.start for c in chords)
                q = mode[:3]
                share = sum(c.end - c.start for c in chords if c.root == tonic and c.quality == q) / total
                opens = chords[0].root == tonic and chords[0].quality == q
                closes = chords[-1].root == tonic and chords[-1].quality == q
                r += 0.1 * share + 0.08 * opens + 0.04 * closes
            scores.append((r, f"{NAMES[tonic]} {mode}"))
    scores.sort(reverse=True)
    margin = scores[0][0] - scores[1][0]
    best, conf = scores[0][1], float(np.clip(scores[0][0] * min(1.0, 0.5 + margin * 5), 0, 1))
    if chords:
        # Relative major and minor share every note. The chord that opens the song decides,
        # provided it is heard at least as long as the other tonic chord.
        other = relative_key(best)
        def share(key):
            tonic, mode = NAMES.index(key.split()[0]), key.split()[1][:3]
            return sum(c.end - c.start for c in chords if (c.root, c.quality) == (tonic, mode))
        first = chords[0]
        if (first.root, first.quality) == (NAMES.index(other.split()[0]), other.split()[1][:3]) \
                and share(other) >= 0.95 * share(best):
            best, conf = other, min(conf, 0.5)
    return best, conf


def relative_key(key: str) -> str:
    name, mode = key.split()
    shift = 9 if mode == "major" else 3
    return f"{NAMES[(NAMES.index(name) + shift) % 12]} {'minor' if mode == 'major' else 'major'}"


def _templates():
    out = []
    for root in range(12):
        for quality, iv in (("maj", (0, 4, 7)), ("min", (0, 3, 7)), ("dim", (0, 3, 6))):
            t = np.zeros(12)
            for k, i in enumerate(iv):
                t[(root + i) % 12] = (1.0, 0.8, 0.9)[k]
            out.append((root, quality, t / np.linalg.norm(t)))
    return out


def chords_from_chroma(c: np.ndarray, beats: list[float], duration: float, sr: int = SR_A) -> list[Chord]:
    """One chord per two beats, smoothed by merging equal neighbours."""
    import librosa
    grid = [0.0] + [b for b in beats[::2] if b > 0.25] + [duration]
    templates = _templates()
    out: list[Chord] = []
    for a, b in zip(grid, grid[1:]):
        i = int(librosa.time_to_frames(a, sr=sr, hop_length=HOP))
        j = max(i + 1, int(librosa.time_to_frames(b, sr=sr, hop_length=HOP)))
        seg = c[:, i:j]
        if seg.size == 0:
            continue
        v = np.median(seg, axis=1)
        norm = np.linalg.norm(v)
        if norm < 1e-3:
            continue
        v = v / norm
        sims = [float(v @ t) - (0.04 if q == "dim" else 0) for _, q, t in templates]
        k = int(np.argmax(sims))
        root, quality, _ = templates[k]
        conf = float(np.clip((sims[k] - 0.5) * 2, 0, 1))
        if out and out[-1].root == root and out[-1].quality == quality and abs(out[-1].end - a) < 1e-6:
            out[-1].end = b
            out[-1].confidence = (out[-1].confidence + conf) / 2
        else:
            out.append(Chord(a, b, root, quality, conf))
    return out


def sections(y: np.ndarray, beats: list[float], duration: float, sr: int = SR_A) -> list[Section]:
    """Boundaries from timbre/harmony clustering; labels are a loudness heuristic."""
    import librosa
    if duration < 30 or len(beats) < 16:
        return [Section(0.0, duration, "song")]
    frames = librosa.time_to_frames(beats, sr=sr, hop_length=HOP)
    c = chroma(y, sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=HOP, n_mfcc=13) / 100
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    n = min(c.shape[1], mfcc.shape[1], len(rms))
    loudness = 3 * rms[None, :n] / (np.percentile(rms, 95) + 1e-9)     # arrangement changes move level
    feats = np.vstack([c[:, :n], mfcc[:, :n], loudness])
    synced = librosa.util.sync(feats, frames, aggregate=np.median)
    k = int(np.clip(duration / 12, 3, 16))
    bounds = librosa.segment.agglomerative(synced, min(k, synced.shape[1]))
    # Snap to bar lines (assuming 4/4 from the first beat) and drop slivers under two bars.
    cuts: list[int] = []
    for b in sorted({4 * int(round(int(x) / 4)) for x in bounds}):
        if 8 <= b <= len(beats) - 8 and (not cuts or b - cuts[-1] >= 8):
            cuts.append(b)
    times = [0.0, *[beats[b] for b in cuts], duration]
    levels = []
    for a, b in zip(times, times[1:]):
        i, j = librosa.time_to_frames([a, b], sr=sr, hop_length=HOP)
        levels.append(float(np.mean(rms[i:max(i + 1, j)])))
    hi = np.percentile(levels, 65)
    uniform = max(levels) < 1.15 * min(levels)      # nothing to tell sections apart by
    out = []
    for n, (a, b) in enumerate(zip(times, times[1:])):
        # Only a short, quieter first or last stretch counts as an intro or outro.
        edge = not uniform and levels[n] < hi and b - a <= 0.35 * duration
        label = ("intro" if n == 0 and edge else "outro" if n == len(levels) - 1 and edge else
                 "chorus" if uniform or levels[n] >= hi else
                 "break" if levels[n] < 0.55 * hi else "verse")
        if out and out[-1].label == label:
            out[-1].end = float(b)
        else:
            out.append(Section(float(a), float(b), label))
    return out


def drum_hits(y: np.ndarray, sr: int = SR_A, separated: bool = True) -> list[Hit]:
    """Kick, snare and hat onsets from band-limited spectral flux."""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    if S.size == 0 or S.max() < 1e-3:
        return []
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    bands = {"kick": (20, 130), "snare": (900, 4500), "hat": (7000, sr / 2)}
    energy = {}
    for kind, (lo, hi) in bands.items():
        sel = (freqs >= lo) & (freqs < hi)
        band = np.log1p(S[sel])
        flux = np.maximum(0, np.diff(band, axis=1, prepend=band[:, :1])).mean(axis=0)
        energy[kind] = flux
    hits: list[Hit] = []
    floor = {"kick": 0.20, "snare": 0.16, "hat": 0.08}
    # Minimum strength relative to the band's strongest hits. It rejects spill from the
    # other drums (a kick's click reaches the snare band at about half strength).
    minimum = {"kick": 0.55, "snare": 0.65, "hat": 0.22}
    for kind, flux in energy.items():
        top = np.percentile(flux, 99.5)
        if top <= 1e-4 or flux.max() < 0.05:
            continue
        env = flux / top
        peaks = librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=12, post_avg=12,
                                       delta=floor[kind] if separated else floor[kind] + 0.1,
                                       wait=int(0.09 * sr / 256) if kind != "hat" else int(0.07 * sr / 256))
        for p in peaks:
            if env[p] < minimum[kind]:
                continue
            hits.append(Hit(float(p * 256 / sr), kind, float(np.clip(env[p], 0.3, 1.0))))
    # A snare also lights up the hat band; keep the more specific hit.
    snares = np.array([h.time for h in hits if h.kind == "snare"])
    hits = [h for h in hits if not (h.kind == "hat" and len(snares) and np.min(np.abs(snares - h.time)) < 0.025)]
    return sorted(hits, key=lambda h: h.time)


def suggest_genre(tempo: float, key: str, drums: list[Hit], beats: list[float]) -> tuple[str, float]:
    """A rule of thumb for choosing a starting preset. Deliberately reports low confidence."""
    kicks = np.array([h.time for h in drums if h.kind == "kick"])
    four = 0.0
    if len(kicks) and len(beats):
        four = float(np.mean([np.min(np.abs(kicks - b)) < 0.06 for b in beats]))
    if not drums:
        return "Cinematic", 0.3
    if four > 0.65:
        if tempo >= 134:
            return ("Trance" if tempo < 150 else "Eurodance"), 0.45
        if tempo >= 124:
            return "Eurodance", 0.4
        if tempo >= 108:
            return "Italo Disco", 0.4
    if 75 <= tempo <= 108:
        return "Synthwave", 0.3
    return "Synthpop", 0.3
