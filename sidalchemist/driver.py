"""The "player routine": compile an Arrangement into timed SID register writes."""
from __future__ import annotations

import math

import numpy as np

from .arrange import Arrangement, Event, Voice
from .instruments import NOISE, PULSE, TRI, WAVEFORMS, Instrument
from .sid import PAL_CLOCK

TICK_HZ = 200.0          # 4x multispeed PAL player
HARD_RESTART = 2         # ticks, avoids the ADSR delay bug between notes
FILTER_BITS = {"lowpass": 0x10, "bandpass": 0x20, "highpass": 0x40}


def freq_reg(pitch: float, clock: float = PAL_CLOCK) -> int:
    hz = 440.0 * 2 ** ((pitch - 69) / 12)
    return max(0, min(0xFFFF, round(hz * 16777216 / clock)))


def hz_reg(hz: float, clock: float = PAL_CLOCK) -> int:
    return max(0, min(0xFFFF, round(hz * 16777216 / clock)))


# Drum wavetables: (ticks, waveform, frequency Hz)
DRUMS = {
    "kick": [(2, NOISE, 3200), (2, PULSE, 160), (3, TRI, 110), (4, TRI, 75), (4, TRI, 52)],
    "snare": [(2, PULSE, 230), (5, NOISE, 3600), (3, PULSE, 180), (9, NOISE, 2900)],
    "hat": [(4, NOISE, 3900)],
}
DRUM_ADSR = {"kick": (0x08, 0x00), "snare": (0x08, 0x00), "hat": (0x04, 0x00)}


class _Writer:
    def __init__(self):
        self.frames: dict[int, dict[int, int]] = {}   # tick -> reg -> val
        self.gates: list[tuple[int, int, int]] = []

    def set(self, tick: int, reg: int, val: int):
        self.frames.setdefault(tick, {})[reg] = val & 0xFF

    def stream(self, cycles_per_tick: float):
        cyc, reg, val = [], [], []
        shadow: dict[int, int] = {}
        for tick in sorted(self.frames):
            base = int(round(tick * cycles_per_tick))
            k = 0
            # ADSR before control, so a gate-on uses the new envelope.
            for r in sorted(self.frames[tick], key=lambda r: (r % 7 == 4 and r < 21, r)):
                v = self.frames[tick][r]
                if shadow.get(r) == v:
                    continue
                shadow[r] = v
                cyc.append(base + 6 * k)
                reg.append(r)
                val.append(v)
                k += 1
        return (np.array(cyc, np.uint64), np.array(reg, np.uint8), np.array(val, np.uint8))


def _play_note(w: _Writer, base: int, inst: Instrument, e: Event, t0: int, t1: int,
               prev_pitch: float | None, detune_cents: float, mod_base: int | None):
    wave = WAVEFORMS[inst.waveform]
    sustain = max(1, min(15, round(inst.sustain * (0.45 + 0.55 * min(1.0, e.velocity)) *
                                   (0.4 + 0.6 * min(1.0, e.velocity)) ** 0.5)))
    w.set(t0, base + 5, inst.attack << 4 | inst.decay)
    w.set(t0, base + 6, sustain << 4 | inst.release)
    ctrl = wave | 0x01 | (0x02 if inst.sync else 0) | (0x04 if inst.ring else 0)
    arp = e.arp if e.kind == "arp" else ()
    arp_ticks = max(1, round(TICK_HZ / inst.arp_hz))
    for t in range(t0, t1):
        age = (t - t0) / TICK_HZ
        pitch = e.pitch
        if arp:
            pitch = arp[((t - t0) // arp_ticks) % len(arp)]
        elif inst.portamento and prev_pitch is not None and age < inst.portamento:
            pitch = prev_pitch + (e.pitch - prev_pitch) * (age / inst.portamento)
        cents = detune_cents
        if inst.vibrato_cents and age > inst.vibrato_delay and not arp:
            ramp = min(1.0, (age - inst.vibrato_delay) / 0.2)
            cents += inst.vibrato_cents * ramp * math.sin(2 * math.pi * inst.vibrato_hz * age)
        f = freq_reg(pitch + cents / 100)
        w.set(t, base, f)
        w.set(t, base + 1, f >> 8)
        if wave & PULSE:
            pw = inst.pulse_width
            if inst.pwm_depth:
                pw += inst.pwm_depth * math.sin(2 * math.pi * inst.pwm_hz * t / TICK_HZ)
            pw = int(max(64, min(4031, pw)))
            w.set(t, base + 2, pw)
            w.set(t, base + 3, pw >> 8)
        if mod_base is not None:
            m = freq_reg(pitch + inst.mod_semitones)
            w.set(t, mod_base, m)
            w.set(t, mod_base + 1, m >> 8)
        w.set(t, base + 4, ctrl)


def _play_drum(w: _Writer, base: int, e: Event, t0: int, t1: int):
    ad, sr = DRUM_ADSR[e.kind]
    if e.kind == "hat" and e.velocity < 0.5:
        ad = 0x02
    w.set(t0, base + 5, ad)
    w.set(t0, base + 6, sr)
    t = t0
    for ticks, wave, hz in DRUMS[e.kind]:
        for _ in range(ticks):
            if t >= t1:
                return
            f = hz_reg(hz)
            w.set(t, base, f)
            w.set(t, base + 1, f >> 8)
            w.set(t, base + 2, 0x00)
            w.set(t, base + 3, 0x08)
            w.set(t, base + 4, wave | 0x01)
            t += 1


def _play_voice(w: _Writer, voice: Voice, arr: Arrangement, total_ticks: int):
    base = voice.voice * 7
    inst = voice.instrument
    mod_base = None
    if inst and (inst.ring or inst.sync):
        mod_base = ((voice.voice - 1) % 3) * 7
    detune = voice.lane.detune * arr.preset.detune_cents
    prev_pitch = prev_end = None
    spans = [(round(e.start * TICK_HZ), round(e.end * TICK_HZ), e) for e in voice.events]
    for i, (t0, t1, e) in enumerate(spans):
        t0, t1 = max(0, t0), min(total_ticks, t1)
        if i + 1 < len(spans):
            t1 = min(t1, spans[i + 1][0])
        if t1 - t0 < 1:
            continue
        nxt = spans[i + 1] if i + 1 < len(spans) else None
        gap_end = nxt[0] if nxt else total_ticks
        # Leave room for a hard restart if the next event starts immediately.
        off = max(t0 + 1, min(t1, gap_end - HARD_RESTART))
        if e.kind in DRUMS:
            _play_drum(w, base, e, t0, off)
            wave = DRUMS[e.kind][-1][1]
        else:
            glide = prev_pitch if prev_end is not None and t0 - prev_end < TICK_HZ * 0.15 else None
            _play_note(w, base, inst, e, t0, off, glide, detune, mod_base)
            wave = WAVEFORMS[inst.waveform]
            prev_pitch, prev_end = e.pitch, t1
        w.set(off, base + 4, wave)           # gate off: release
        if nxt and nxt[0] - off <= HARD_RESTART + 1:
            w.set(off, base + 5, 0x00)
            w.set(off, base + 6, 0x00)


def _filter(w: _Writer, voices: list[Voice], arr: Arrangement, total_ticks: int):
    """One filter per chip: route the filtered voices and follow the most important one."""
    routed = [v for v in voices if v.instrument and v.instrument.filtered and v.events]
    routing = 0
    for v in routed:
        routing |= 1 << v.voice
    w.set(0, 24, 0x0F)
    if not routed:
        return
    order = {"bass": 0, "arp": 1, "pad": 2, "lead": 3, "counter": 4, "vocal": 5}
    main = min(routed, key=lambda v: order.get(v.lane.role, 9))
    inst = main.instrument
    onsets = [round(e.start * TICK_HZ) for e in main.events if e.kind in ("note", "arp")]
    res = inst.resonance << 4
    w.set(0, 24, 0x0F | FILTER_BITS[inst.filter_mode])
    k, last = 0, -10**9
    for t in range(0, total_ticks, 2):
        while k < len(onsets) and onsets[k] <= t:
            last = onsets[k]
            k += 1
        cut = inst.cutoff + inst.cutoff_env * math.exp(-max(0, t - last) / (0.09 * TICK_HZ))
        if arr.preset.filter_sweep:
            cut += arr.preset.filter_sweep * 0.5 * (1 - math.cos(2 * math.pi * t / TICK_HZ / 16.0))
        cut = int(max(0, min(2047, cut)))
        drum_now = 0
        for v in routed:      # drum hits on a shared voice bypass the filter
            if v.lane.drums and any(e.kind in DRUMS and e.start * TICK_HZ <= t < e.end * TICK_HZ
                                    for e in v.events_near(t)):
                drum_now |= 1 << v.voice
        w.set(t, 21, cut & 7)
        w.set(t, 22, cut >> 3)
        w.set(t, 23, res | (routing & ~drum_now))


def _index_events(v: Voice):
    buckets: dict[int, list] = {}
    for e in v.events:
        for s in range(int(e.start), int(e.end) + 1):
            buckets.setdefault(s, []).append(e)
    v.events_near = lambda t: buckets.get(int(t / TICK_HZ), [])


def compile_chip(arr: Arrangement, chip: int, total_seconds: float):
    """Return (cycles, regs, values, total_cycles) for one chip."""
    w = _Writer()
    total_ticks = int(math.ceil(total_seconds * TICK_HZ))
    voices = [v for v in arr.voices if v.chip == chip]
    for v in voices:
        _index_events(v)
        if v.modulator_for is None:
            _play_voice(w, v, arr, total_ticks)
    _filter(w, voices, arr, total_ticks)
    cyc, reg, val = w.stream(PAL_CLOCK / TICK_HZ)
    return cyc, reg, val, int(total_seconds * PAL_CLOCK)
