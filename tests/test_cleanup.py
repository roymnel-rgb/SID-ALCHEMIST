"""Pitch-bend smoothing and quantizing."""
import numpy as np

from sidalchemist.arrange import arrange
from sidalchemist.cleanup import clean, fit_grid, smooth_bends
from sidalchemist.model import Note, Score


def test_scoops_slides_and_vibrato_become_single_notes():
    scoop = [Note(0.00, 0.05, 62), Note(0.05, 0.09, 63), Note(0.09, 0.60, 64)]
    wobble = [Note(1.0, 1.2, 67), Note(1.2, 1.3, 68), Note(1.3, 1.5, 67), Note(1.5, 1.6, 66), Note(1.6, 1.9, 67)]
    out = smooth_bends(scoop + wobble)
    assert [(n.pitch, round(n.start, 2), round(n.end, 2)) for n in out] == [(64, 0.0, 0.6), (67, 1.0, 1.9)]


def test_real_short_notes_survive_smoothing():
    run = [Note(i * 0.15, i * 0.15 + 0.14, p) for i, p in enumerate((60, 62, 64, 65, 67))]
    leap = [Note(2.0, 2.08, 60), Note(2.08, 2.6, 72)]      # a grace note far away is not a bend
    assert len(smooth_bends(run + leap)) == 7


def _score(lead, bpm=118.0):
    beat = 60 / bpm
    return Score(title="t", duration=20.0, tempo=bpm, genre="Synthpop",
                 beats=[i * beat for i in range(int(20 / beat))], lead=lead)


def test_quantize_snaps_to_the_grid_without_losing_the_line():
    step = 60 / 118 / 4
    rng = np.random.default_rng(1)
    lead = [Note(i * 2 * step + rng.uniform(-.03, .03), (i * 2 + 1.7) * step, 60 + i % 5) for i in range(30)]
    out = clean(_score(lead), quantize="1/16").lead
    assert len(out) == 30
    assert np.allclose([n.start for n in out], [i * 2 * step for i in range(30)], atol=1e-6)
    assert all(n.end - n.start >= step - 1e-6 for n in out)


def test_tempo_is_recovered_from_jittered_onsets():
    rng = np.random.default_rng(2)
    onsets = [0.21 + i * 30 / 118 + rng.uniform(-.012, .012) for i in range(60)]
    beats = fit_grid(onsets, 16.0)
    assert abs(60 / (beats[1] - beats[0]) - 118) < 0.3


def test_smoothing_also_silences_instrument_vibrato_and_glide_and_is_non_destructive():
    sc = _score([Note(0.0, 0.05, 62), Note(0.05, 1.0, 64)])
    plain = arrange(sc, "dual")
    smooth = arrange(sc, "dual", smooth=True, quantize="1/8")
    insts = [v.instrument for v in smooth.voices if v.instrument]
    assert all(i.vibrato_cents == 0 and i.portamento == 0 for i in insts)
    assert any(v.instrument.portamento for v in plain.voices if v.instrument)
    assert len(sc.lead) == 2 and sc.lead[1].start == 0.05
