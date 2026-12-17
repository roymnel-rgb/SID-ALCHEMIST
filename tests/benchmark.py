"""Transcription accuracy over several variants of the synthetic song (basic split).

    python tests/benchmark.py
Variants change key, tempo and lead timbre so tuning does not fit one recording.
"""
import sys
from contextlib import contextmanager
from pathlib import Path

import mir_eval
import numpy as np
import soundfile as sf

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import synth  # noqa: E402

VARIANTS = {  # name: (bpm, transpose, lead partials, lead level)
    "base": (124, 0, (1, .5, .25, .12), .22),
    "slow-up3": (104, 3, (1, .5, .25, .12), .22),
    "fast-down4": (138, -4, (1, .5, .25, .12), .22),
    "bright-lead": (118, 2, (1, .7, .6, .45, .3, .2), .20),
    "quiet-lead": (128, -2, (1, .3, .1), .12),
}


@contextmanager
def variant(name):
    bpm, shift, partials, level = VARIANTS[name]
    saved = synth.BEAT, synth.PROG, synth.MELODY, synth._tone, synth.render.__defaults__
    tone = synth._tone
    synth.BEAT = 60 / bpm
    synth.PROG = [(r + shift, q) for r, q in saved[1]]
    synth.MELODY = [[(p + shift, b) for p, b in bar] for bar in saved[2]]

    def lead_tone(pitch, dur, part, decay):
        if part == (1, .5, .25, .12):                     # only the melody uses these
            return tone(pitch, dur, partials, decay) * (level / .22)
        return tone(pitch, dur, part, decay)

    synth._tone = lead_tone
    try:
        yield
    finally:
        synth.BEAT, synth.PROG, synth.MELODY, synth._tone, _ = saved


def note_scores(notes, truth):
    hz = mir_eval.util.midi_to_hz
    ref = np.array([[a, b] for a, b, _ in truth])
    est = np.array([[n.start, n.end] for n in notes])
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref, hz(np.array([x for *_, x in truth])), est, hz(np.array([n.pitch for n in notes])),
        onset_tolerance=0.05, offset_ratio=None)
    return p, r, f


def run(tmp="/tmp/bench"):
    from sidalchemist.pipeline import Options, analyse
    Path(tmp).mkdir(exist_ok=True)
    rows = {}
    for name in VARIANTS:
        with variant(name):
            audio, _, truth = synth.render(bars=8)
        path = Path(tmp) / f"{name}.wav"
        sf.write(path, audio.T, synth.SR)
        s = analyse(path, Options(separation="hpss")).score
        rows[name] = dict(zip(("lead_p", "lead_r", "lead_f"), note_scores(s.lead, truth["melody"])))
        rows[name]["bass_f"] = note_scores(s.bass, truth["bass"])[2]
    return rows


if __name__ == "__main__":
    rows = run()
    for name, r in rows.items():
        print(f"{name:12} " + "  ".join(f"{k} {v:.2f}" for k, v in r.items()))
    print("mean         " + "  ".join(f"{k} {np.mean([r[k] for r in rows.values()]):.2f}" for k in rows["base"]))
