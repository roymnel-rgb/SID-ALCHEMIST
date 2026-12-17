"""Chip behaviour, read back from the emulated SID's own OSC3/ENV3 registers."""
import numpy as np
import pytest

from sidalchemist.driver import freq_reg
from sidalchemist.sid import PAL_CLOCK, SID


def set_freq(sid, voice, f):
    sid.write(voice * 7, f & 0xFF)
    sid.write(voice * 7 + 1, f >> 8)


def test_oscillator_frequency_matches_register():
    sid = SID(6581)
    f = freq_reg(69)                                  # A4
    assert f == round(440 * 16777216 / PAL_CLOCK)
    set_freq(sid, 2, f)
    sid.write(18, 0x20)                               # voice 3 sawtooth
    values = []
    for _ in range(4000):
        sid.clock(100)
        values.append(sid.read(0x1B))
    wraps = np.sum(np.diff(np.array(values, int)) < -128)
    assert wraps / (4000 * 100 / PAL_CLOCK) == pytest.approx(440, rel=0.01)


def test_envelope_attack_sustain_release():
    sid = SID(8580)
    sid.write(19, 0x00)                               # fastest attack and decay
    sid.write(20, 0xA9)                               # sustain 10, release 9
    sid.write(18, 0x21)
    sid.clock(40000)
    assert sid.read(0x1C) == 0xAA
    sid.write(18, 0x20)
    sid.clock(100000)
    assert 0 < sid.read(0x1C) < 0xAA
    sid.clock(2_000_000)
    assert sid.read(0x1C) == 0


def render_tone(model, control=0x21, pitch=69, filter_regs=()):
    sid = SID(model)
    set_freq(sid, 0, freq_reg(pitch))
    for reg, val in ((2, 0), (3, 8), (5, 0), (6, 0xF0), (24, 15), *filter_regs, (4, control)):
        sid.write(reg, val)
    return sid.clock(int(PAL_CLOCK)).astype(float)


@pytest.mark.parametrize("model", [6581, 8580])
def test_audio_pitch(model):
    x = render_tone(model)[4410:]
    spectrum = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x))))
    assert np.argmax(spectrum) * 44100 / len(x) == pytest.approx(440, abs=2)


def test_chip_models_sound_different():
    a, b = render_tone(6581, 0x71), render_tone(8580, 0x71)        # combined waveform
    n = min(len(a), len(b))
    assert np.abs(a[:n] - b[:n]).mean() > 0.05 * np.abs(b).mean()


def test_resonant_lowpass_filter_removes_highs():
    def band(x, lo, hi):
        x = x[4410:]
        power = np.abs(np.fft.rfft(x - x.mean())) ** 2
        f = np.fft.rfftfreq(len(x), 1 / 44100)
        return np.sqrt(power[(f > lo) & (f < hi)].sum())
    open_ = render_tone(8580, pitch=45)
    closed = render_tone(8580, pitch=45, filter_regs=((21, 0), (22, 4), (23, 0xF1), (24, 0x1F)))
    assert band(closed, 4000, 15000) < 0.15 * band(open_, 4000, 15000)
    assert band(closed, 20, 150) > 0.7 * band(open_, 20, 150)


@pytest.mark.parametrize("bit", [0x02, 0x04])         # hard sync, ring modulation
def test_sync_and_ring_change_the_waveform(bit):
    def voice3(ctrl):
        sid = SID(6581)
        set_freq(sid, 1, freq_reg(62))                # voice 2 modulates voice 3
        set_freq(sid, 2, freq_reg(69))
        sid.write(18, ctrl)
        out = []
        for _ in range(500):
            sid.clock(50)
            out.append(sid.read(0x1B))
        return np.array(out)
    assert not np.array_equal(voice3(0x10), voice3(0x10 | bit))


def test_long_render_stays_in_time():
    """A register write two minutes in must sound two minutes in."""
    at = 120.0
    on = int(at * PAL_CLOCK)
    writes = [(0, 24, 15), (0, 0, 0x45), (0, 1, 0x1D), (0, 6, 0xF0), (on, 4, 0x21)]
    cyc, reg, val = (np.array(c) for c in zip(*writes))
    sid = SID(8580)
    x = sid.render_exact(cyc, reg, val, int((at + 1) * PAL_CLOCK))
    assert len(x) / 44100 == pytest.approx(at + 1, abs=0.001)
    x = x - x[:44100].mean()
    onset = np.argmax(np.abs(x[44100:]) > 0.5 * np.abs(x[int(at * 44100):]).max()) + 44100   # skip the reset thump
    assert onset / 44100 == pytest.approx(at, abs=0.005)
