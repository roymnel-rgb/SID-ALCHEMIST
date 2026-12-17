"""An original test song (written for this project, GPL-3.0 like the rest) with known ground truth.

A minor, 124 BPM, Am-F-C-G. Rendered with simple additive synthesis, deliberately
unlike the SID so the tests measure transcription rather than round-tripping.
"""
import numpy as np

SR = 44100
BPM = 124.0
BEAT = 60.0 / BPM
PROG = [(57, "min"), (53, "maj"), (60, "maj"), (55, "maj")]
MELODY = [
    [(76, 1), (72, 1), (69, 1), (72, 1)],
    [(77, 1.5), (76, .5), (72, 2)],
    [(79, 1), (76, 1), (72, 1), (76, 1)],
    [(74, 2), (71, 1), (74, 1)],
]


def truth(bars=16):
    melody, bass, drums, chords = [], [], [], []
    for bar in range(bars):
        t0 = bar * 4 * BEAT
        root, q = PROG[bar % 4]
        chords.append((t0, t0 + 4 * BEAT, root % 12, q))
        for i in range(8):
            bass.append((t0 + i * BEAT / 2, t0 + i * BEAT / 2 + BEAT * 0.42, root - 24 if root >= 57 else root - 12))
        t = t0
        for pitch, beats in MELODY[bar % 4]:
            melody.append((t, t + beats * BEAT * 0.92, pitch))
            t += beats * BEAT
        for b in range(4):
            drums.append((t0 + b * BEAT, "kick"))
            drums.append((t0 + (b + .5) * BEAT, "hat"))
            if b % 2:
                drums.append((t0 + b * BEAT, "snare"))
    return {"melody": melody, "bass": bass, "drums": drums, "chords": chords, "duration": bars * 4 * BEAT}


def _tone(pitch, dur, partials, decay):
    t = np.arange(int(dur * SR)) / SR
    f = 440 * 2 ** ((pitch - 69) / 12)
    x = sum(a * np.sin(2 * np.pi * f * k * t) for k, a in enumerate(partials, 1))
    env = np.minimum(1, t / 0.008) * np.exp(-t * decay) * np.minimum(1, (dur - t) / 0.02)
    return (x * env).astype(np.float32)


def render(bars=16, seed=1):
    gt = truth(bars)
    rng = np.random.default_rng(seed)
    n = int((gt["duration"] + 0.5) * SR)
    stems = {k: np.zeros(n, np.float32) for k in ("drums", "bass", "melody", "pad")}

    def put(stem, t, x, gain):
        i = int(t * SR)
        m = min(len(x), n - i)
        stems[stem][i:i + m] += x[:m] * gain

    for s, e, p in gt["melody"]:
        put("melody", s, _tone(p, e - s, (1, .5, .25, .12), 1.2), 0.22)
    for s, e, p in gt["bass"]:
        put("bass", s, _tone(p, e - s, (1, .6, .3), 3.0), 0.26)
    for (s, e, pc, q) in gt["chords"]:
        for iv in (0, 3 if q == "min" else 4, 7):
            put("pad", s, _tone(60 + (pc + iv) % 12, e - s, (1, .15), 0.3), 0.05)
    for t, kind in gt["drums"]:
        x = np.arange(int(0.16 * SR)) / SR
        if kind == "kick":
            y = np.sin(2 * np.pi * (48 * x + 90 * (1 - np.exp(-x * 30)) / 30)) * np.exp(-x * 24)
            put("drums", t, y.astype(np.float32), 0.6)
        else:
            noise = rng.standard_normal(len(x)).astype(np.float32)
            noise = np.diff(noise, prepend=0.0)
            put("drums", t, noise * np.exp(-x * (30 if kind == "snare" else 120)).astype(np.float32),
                0.16 if kind == "snare" else 0.07)
    mixed = sum(stems.values())
    mixed *= 0.85 / np.max(np.abs(mixed))
    return np.stack([mixed, mixed]).astype(np.float32), {k: np.stack([v, v]) for k, v in stems.items()}, gt


if __name__ == "__main__":
    import sys
    import soundfile as sf
    audio, _, _ = render()
    sf.write(sys.argv[1], audio.T, SR)
