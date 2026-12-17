"""Voice allocation and the register stream."""
import numpy as np
import pytest

from sidalchemist.arrange import MODES, arrange
from sidalchemist.driver import TICK_HZ, compile_chip, freq_reg
from sidalchemist.instruments import PRESETS
from sidalchemist.model import Chord, Hit, Note, Score
from sidalchemist.sid import PAL_CLOCK


def score(**kw):
    base = dict(title="t", duration=8.0, tempo=120.0, genre="Classic C64",
                chords=[Chord(0, 4, 9, "min"), Chord(4, 8, 5, "maj")],
                lead=[Note(1.0, 1.5, 69), Note(1.5, 2.0, 72), Note(3.0, 3.5, 76)],
                bass=[Note(0.0, 2.0, 33)], harmony=[Note(0, 1, 60), Note(0, 1, 64)],
                drums=[Hit(0.5, "kick"), Hit(1.0, "snare"), Hit(1.25, "hat")])
    base.update(kw)
    return Score(**base)


@pytest.mark.parametrize("mode,voices", [("c64", 3), ("dual", 6), ("quad", 12), ("extended", 24)])
@pytest.mark.parametrize("preset", list(PRESETS))
def test_voice_count_and_no_overlap(mode, voices, preset):
    arr = arrange(score(), mode, preset)
    assert len(arr.voices) == voices and arr.chips == MODES[mode]
    assert len({(v.chip, v.voice) for v in arr.voices}) == voices
    for v in arr.voices:
        ordered = sorted(v.events, key=lambda e: e.start)
        assert all(b.start >= a.end - 0.011 for a, b in zip(ordered, ordered[1:])) or v.lane.role == "counter"
        assert all(e.end > e.start for e in v.events)


def test_drums_share_voices_on_a_real_three_voice_chip():
    arr = arrange(score(), "c64")
    bass, arp = arr.voices[1], arr.voices[2]
    assert [e.kind for e in bass.events].count("kick") == 1
    assert {"snare", "hat"} <= {e.kind for e in arp.events}
    assert sum(e.kind == "note" for e in bass.events) >= 2       # the bass resumes after the kick


def test_vocal_becomes_lead_and_can_be_removed():
    s = score(vocal=[Note(2.2, 2.8, 70)])
    lead = arrange(s, "dual").voices[0]
    assert lead.instrument.name == "Vocal Lead" and any(e.pitch == 70 for e in lead.events)
    assert not any(e.pitch == 70 for e in arrange(s, "dual", use_vocals=False).voices[0].events)


def test_assignments_overrides_and_muting():
    arr = arrange(score(), "dual", assignments={"bass": "Triangle Bass", "0:0": "Saw Lead"},
                  overrides={"Saw Lead": {"attack": 7}}, muted=["0:2"])
    assert arr.voices[1].instrument.name == "Triangle Bass"
    assert arr.voices[0].instrument.attack == 7 and not arr.voices[2].events


def test_ring_modulation_needs_a_spare_voice():
    arr = arrange(score(), "c64", assignments={"lead": "Bell Ring"})
    assert not arr.voices[0].instrument.ring and arr.notes
    # With 24 voices a doubling layer can be given up to act as the modulator.
    arr = arrange(score(), "extended", assignments={"0:2": "Bell Ring"})
    assert arr.voices[2].instrument.ring and arr.voices[1].modulator_for == 2
    assert not arr.voices[1].events


def writes(arr, chip=0):
    cyc, reg, val, total = compile_chip(arr, chip, arr.duration)
    assert np.all(np.diff(cyc.astype(np.int64)) >= 0) and cyc[-1] < total
    assert reg.max() <= 24
    return list(zip(cyc / PAL_CLOCK, reg.tolist(), val.tolist()))


def test_register_timing_gate_and_frequency():
    w = writes(arrange(score(drums=[]), "c64"))
    gate_on = [t for t, r, v in w if r == 4 and v & 1]
    assert gate_on[:3] == pytest.approx([1.0, 1.5, 3.0], abs=1.5 / TICK_HZ)
    lo = next(v for t, r, v in w if r == 0 and t >= 0.999)
    hi = next(v for t, r, v in w if r == 1 and t >= 0.999)
    assert hi << 8 | lo == pytest.approx(freq_reg(69), rel=0.01)


def test_adsr_written_before_gate_and_hard_restart():
    w = writes(arrange(score(drums=[]), "c64"))
    first_gate = next(i for i, (t, r, v) in enumerate(w) if r == 4 and v & 1)
    assert {5, 6} <= {r for _, r, _ in w[:first_gate]}
    off = next(t for t, r, v in w if r == 4 and not v & 1 and t > 1.0)
    assert off == pytest.approx(1.5 - 2 / TICK_HZ, abs=1 / TICK_HZ)
    assert any(r == 5 and v == 0 and abs(t - off) < 0.002 for t, r, v in w)


def test_filter_routes_only_filtered_voices():
    w = writes(arrange(score(drums=[]), "c64", assignments={"bass": "Filter Bass"}))
    routes = {v & 0x0F for t, r, v in w if r == 23}
    assert routes == {0b010}
    assert any(r == 24 and v == 0x1F for _, r, v in w)


def test_arpeggio_cycles_chord_tones_at_50hz():
    w = writes(arrange(score(drums=[]), "c64"))
    freqs = [(t, v) for t, r, v in w if r == 15 and t < 0.2]       # voice 3 freq hi
    assert len({v for _, v in freqs}) == 3
    assert np.median(np.diff([t for t, _ in freqs])) == pytest.approx(0.02, abs=0.006)


def test_sections_shape_the_arrangement():
    from sidalchemist.model import Section
    sc = score()
    sc.lead = [Note(t * 0.5, t * 0.5 + 0.4, 72) for t in range(48)]
    sc.drums = [Hit(t * 0.5, "kick") for t in range(48)]
    sc.duration = 24.0
    sc.sections = [Section(0, 8, "intro"), Section(8, 16, "verse"), Section(16, 24, "chorus")]

    def count(arr, a, b):
        return sum(1 for v in arr.voices for e in v.events
                   if e.kind in ("note", "arp") and a <= e.start < b)

    shaped = arrange(sc, "extended")
    flat = arrange(sc, "extended", dynamics=False)
    assert count(shaped, 1, 7) < count(shaped, 9, 15) < count(shaped, 17, 23)
    assert count(shaped, 17, 23) == count(flat, 17, 23)          # the chorus is left at full strength

    beat = 60 / sc.tempo
    fill = lambda arr: [e for v in arr.voices for e in v.events
                        if e.kind == "snare" and 16 - beat - 0.01 <= e.start < 16]
    assert len(fill(shaped)) == 4 and not fill(flat)


def test_every_mode_keeps_a_melody_and_bass_in_quiet_sections():
    from sidalchemist.model import Section
    sc = score()
    sc.sections = [Section(0, sc.duration, "break")]
    for mode in ("c64", "dual", "quad", "extended"):
        roles = {v.lane.role for v in arrange(sc, mode).voices if v.events}
        assert {"lead", "bass"} <= roles, mode
