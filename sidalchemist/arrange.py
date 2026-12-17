"""Turn a musical Score into per-voice event lists for 1, 2, 4 or 8 SID chips."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .cleanup import clean
from .instruments import PRESETS, Instrument, Preset, library_with
from .model import Hit, Note, Score

MODES = {"c64": 1, "dual": 2, "quad": 4, "extended": 8}
MODE_LABELS = {"c64": "Authentic C64 (3 voices)", "dual": "Dual SID stereo (6)",
               "quad": "Quad SID (12)", "extended": "Extended SID (24)"}
PANS = {1: [0.0], 2: [-0.35, 0.35], 4: [-0.15, 0.15, -0.75, 0.75],
        8: [0.0, 0.0, -0.45, 0.45, -0.7, 0.7, -0.9, 0.9]}


@dataclass
class Lane:
    """What one SID voice is asked to play."""
    role: str                 # lead | vocal | bass | arp | pad | counter | drums
    octave: int = 0
    delay_beats: float = 0.0
    detune: float = 0.0       # in units of the preset's detune
    index: int = 0            # which chord tone / polyphony layer
    level: float = 1.0
    drums: tuple = ()         # drum kinds that may interrupt this voice


ALL = ("kick", "snare", "hat")


def lanes_for(mode: str, echo: float) -> list[list[Lane]]:
    """Lane layout per chip. Voice order matters: ring/sync use the voice before."""
    L = Lane
    if mode == "c64":
        return [[L("lead"), L("bass", drums=("kick",)), L("arp", drums=("snare", "hat"))]]
    if mode == "dual":
        return [[L("lead"), L("bass"), L("arp")],
                [L("drums", drums=ALL), L("pad"), L("counter", delay_beats=echo, level=0.6)]]
    if mode == "quad":
        return [[L("lead"), L("lead", delay_beats=echo, level=0.45), L("bass")],
                [L("drums", drums=("kick",)), L("drums", drums=("snare",)), L("drums", drums=("hat",))],
                [L("arp"), L("pad", index=0), L("pad", index=1, detune=1)],
                [L("counter"), L("pad", index=2, detune=-1), L("lead", detune=1, level=0.7)]]
    if mode == "extended":
        return [[L("lead"), L("lead", detune=1, level=0.8), L("counter")],
                [L("bass"), L("bass", octave=1, level=0.55), L("drums", drums=("kick",))],
                [L("drums", drums=("snare",)), L("drums", drums=("hat",)), L("arp")],
                [L("arp", octave=1, delay_beats=echo / 2, level=0.55), L("counter", index=1), L("counter", index=2)],
                [L("pad", index=0), L("pad", index=1), L("pad", index=2)],
                [L("pad", index=0, octave=1, detune=1, level=0.6), L("pad", index=1, detune=-1, level=0.7),
                 L("pad", index=2, detune=1, level=0.7)],
                [L("lead", delay_beats=echo, level=0.45), L("lead", delay_beats=2 * echo, level=0.25),
                 L("lead", octave=1, level=0.35)],
                [L("lead", detune=-1, level=0.7), L("pad", index=0, detune=-1, level=0.6),
                 L("counter", index=3)]]
    raise ValueError(f"unknown mode {mode!r}")


@dataclass
class Event:
    start: float
    end: float
    pitch: float = 0.0
    velocity: float = 0.8
    confidence: float = 1.0
    kind: str = "note"              # note | arp | kick | snare | hat
    arp: tuple = ()


@dataclass
class Voice:
    chip: int
    voice: int
    lane: Lane
    instrument: Instrument | None
    events: list[Event] = field(default_factory=list)
    modulator_for: int | None = None


@dataclass
class Arrangement:
    mode: str
    model: int
    preset: Preset
    voices: list[Voice]
    duration: float
    notes: list[str] = field(default_factory=list)

    @property
    def chips(self) -> int:
        return MODES[self.mode]


def _mono(notes: list[Note], layer: int = 0) -> list[Note]:
    """Extract one monophonic line from possibly overlapping notes (layer 0 = highest)."""
    remaining = sorted(notes, key=lambda n: (n.start, -n.pitch))
    line: list[Note] = []
    for depth in range(layer + 1):
        line, rest = [], []
        for n in remaining:
            if line and n.start < line[-1].start + 0.03:
                rest.append(n)                       # same onset: belongs to a lower layer
            elif line and n.start < line[-1].end - 0.03 and n.pitch < line[-1].pitch and depth < layer:
                rest.append(n)
            else:
                if line and n.start < line[-1].end:
                    line[-1] = replace(line[-1], end=n.start)
                line.append(n)
        remaining = rest
    return line


def _fit(pitch: float, low: int, high: int) -> float:
    while pitch < low:
        pitch += 12
    while pitch > high:
        pitch -= 12
    return pitch


def _stylise_bass(events: list[Event], style: str, beat: float) -> list[Event]:
    """Genre bass figures. Pitch classes are preserved; only octave and gating change."""
    if style == "transcribed" or beat <= 0:
        return events
    step = beat / 2
    out: list[Event] = []
    for e in events:
        if e.end - e.start < beat * 0.9:
            out.append(e)
            continue
        t, i = e.start, 0
        while t < e.end - 0.04:
            end = min(e.end, t + step * 0.85)
            if style == "octave":
                out.append(replace(e, start=t, end=end, pitch=e.pitch + 12 * (i % 2)))
            elif i % 2 == 1:            # offbeat
                out.append(replace(e, start=t, end=end))
            t += step
            i += 1
    return out


def _chord_events(score: Score, lane: Lane) -> list[Event]:
    beat = 60.0 / score.tempo
    out = []
    for c in score.chords:
        tones, last = [], 47
        for pc in c.pitch_classes():
            p = 48 + pc
            while p <= last:
                p += 12
            tones.append(p)
            last = p
        if lane.role == "arp":
            # Retrigger each bar so the envelope keeps the pulse of the song.
            t = c.start
            while t < c.end - 0.05:
                end = min(c.end, t + 4 * beat)
                out.append(Event(t, end, tones[0] + 12, 0.6, c.confidence, "arp",
                                 tuple(p + 12 for p in tones)))
                t = end
        else:
            out.append(Event(c.start, c.end, tones[lane.index % 3] + 12, 0.55, c.confidence))
    return out


def _lane_events(score: Score, preset: Preset, lane: Lane, use_vocals: bool) -> list[Event]:
    beat = 60.0 / score.tempo
    vocal = score.vocal if use_vocals else []
    role = lane.role
    if role == "lead":
        if vocal:
            # The sung melody leads; instrumental lines fill the gaps between phrases.
            fill = [n for n in _mono(score.lead)
                    if not any(n.start < v.end + beat and n.end > v.start - beat for v in vocal)]
            src = sorted(_mono(vocal) + fill, key=lambda n: n.start)
        else:
            src = _mono(score.lead)
        events = [Event(n.start, n.end, _fit(n.pitch, 55, 96), n.velocity, n.confidence) for n in src]
    elif role == "bass":
        events = [Event(n.start, n.end, _fit(n.pitch, 28, 55), n.velocity, n.confidence)
                  for n in _mono(score.bass)]
        events = _stylise_bass(events, preset.bass_style, beat)
    elif role == "counter":
        src = _mono(score.harmony, lane.index)
        if not src and vocal:
            src = _mono(score.lead)
        events = [Event(n.start, n.end, _fit(n.pitch, 52, 88), n.velocity * 0.75, n.confidence) for n in src]
    elif role in ("arp", "pad"):
        events = _chord_events(score, lane)
    elif role == "drums":
        events = []
    else:
        raise ValueError(role)

    delay = lane.delay_beats * beat
    for e in events:
        e.start += delay
        e.end += delay
        e.pitch += 12 * lane.octave
        e.arp = tuple(p + 12 * lane.octave for p in e.arp)
        e.velocity *= lane.level
    return events


# How full each kind of section is allowed to sound. Primary voices always play;
# these only thin the added layers (doubles, echoes, counter lines).
QUIET = ("intro", "break", "outro")


def _layer_level(label: str, lane: Lane, echo: float) -> float:
    double = bool(lane.detune or lane.octave or lane.delay_beats) and lane.role != "drums"
    if label in QUIET:
        return 0.0 if double or lane.role == "counter" else 1.0
    if label == "verse":
        if lane.octave or lane.delay_beats > 1.5 * echo:
            return 0.0
        return 0.7 if double else 1.0
    return 1.0                                   # chorus, or a song without sections


def _follow_sections(events: list[Event], score: Score, lane: Lane, echo: float) -> list[Event]:
    beat = 60.0 / score.tempo
    out = []
    for e in events:
        t = e.start - lane.delay_beats * beat     # judge an echo by when the note was played
        label = next((s.label for s in score.sections if s.start - 0.05 <= t < s.end - 0.05), "")
        level = _layer_level(label, lane, echo)
        if level:
            out.append(replace(e, velocity=e.velocity * level))
    return out


def _fills(score: Score) -> list[Hit]:
    """A rising sixteenth-note snare roll over the beat that leads into each chorus."""
    if not score.drums or score.tempo <= 0:
        return []
    step = 15.0 / score.tempo
    return [Hit(s.start - (4 - i) * step, "snare", 0.45 + 0.15 * i)
            for prev, s in zip(score.sections, score.sections[1:])
            if s.label == "chorus" and prev.label != "chorus" and s.start >= 4 * step
            for i in range(4)]


DRUM_LENGTH = {"kick": 0.075, "snare": 0.095, "hat": 0.022}
DRUM_PRIORITY = {"kick": 3, "snare": 2, "hat": 1}


def _merge_drums(events: list[Event], score: Score, kinds: tuple) -> list[Event]:
    """Time-share a voice between notes and drum hits, as C64 players do."""
    hits: list[Event] = []
    for h in sorted((h for h in score.drums if h.kind in kinds),
                    key=lambda h: (h.time, -DRUM_PRIORITY[h.kind])):
        e = Event(h.time, h.time + DRUM_LENGTH[h.kind], 0, h.velocity, 1.0, h.kind)
        if hits and e.start < hits[-1].end:
            if DRUM_PRIORITY[h.kind] > DRUM_PRIORITY[hits[-1].kind]:
                hits[-1] = e
            continue
        hits.append(e)
    out: list[Event] = []
    i = 0
    for n in sorted(events, key=lambda e: e.start):
        cur = n.start
        while i < len(hits) and hits[i].end <= cur:
            i += 1
        j = i
        while j < len(hits) and hits[j].start < n.end:
            if hits[j].start - cur > 0.02:
                out.append(replace(n, start=cur, end=hits[j].start))
            cur = max(cur, hits[j].end)
            j += 1
        if n.end - cur > 0.02:
            out.append(replace(n, start=cur))
    return sorted(out + hits, key=lambda e: e.start)


def arrange(score: Score, mode: str = "dual", preset: str | None = None, model: int | None = None,
            assignments: dict[str, str] | None = None, use_vocals: bool = True,
            drums: bool = True, overrides: dict | None = None, muted: tuple | list = (),
            dynamics: bool = True, smooth: bool = False, quantize: str = "off",
            bpm: float | None = None) -> Arrangement:
    """assignments maps a role (or "chip:voice") to an instrument name from the library."""
    p = PRESETS[preset or score.genre]
    score = clean(score, smooth, quantize, bpm)
    assignments = assignments or {}
    lib = library_with(overrides)
    voices: list[Voice] = []
    drum_score = replace(score, drums=score.drums + _fills(score)) if dynamics else score
    for chip, lanes in enumerate(lanes_for(mode, p.echo_beats)):
        for v, lane in enumerate(lanes):
            inst = None
            if lane.role != "drums":
                name = assignments.get(f"{chip}:{v}") or assignments.get(lane.role)
                inst = replace(lib[name]) if name else p.instrument(lane.role, lib)
                if lane.role == "lead" and use_vocals and score.vocal and not name:
                    inst = p.instrument("vocal", lib)
                if smooth:                            # the instruments add bends of their own
                    inst = replace(inst, vibrato_cents=0.0, portamento=0.0)
            events = _lane_events(score, p, lane, use_vocals)
            if dynamics:
                events = _follow_sections(events, score, lane, p.echo_beats)
            if drums and lane.drums:
                events = _merge_drums(events, drum_score, lane.drums)
            voices.append(Voice(chip, v, lane, inst, events))

    arr = Arrangement(mode, model or p.model, p, voices, score.duration)
    _assign_modulators(arr)
    for v in voices:
        if f"{v.chip}:{v.voice}" in muted:
            v.events = []
    return arr


def _assign_modulators(arr: Arrangement) -> None:
    """Ring modulation and hard sync need the preceding voice as a silent oscillator."""
    for v in arr.voices:
        inst = v.instrument
        if not inst or not (inst.ring or inst.sync) or not v.events:
            continue
        donor = next(d for d in arr.voices if d.chip == v.chip and d.voice == (v.voice - 1) % 3)
        # Only give up a voice that is a doubling layer or has nothing to play.
        spare = not donor.events or donor.lane.detune != 0 or donor.lane.delay_beats != 0
        if spare and donor.modulator_for is None:
            donor.modulator_for, donor.events = v.voice, []
        else:
            v.instrument = replace(inst, ring=False, sync=False)
            arr.notes.append(f"{inst.name} on chip {v.chip + 1} voice {v.voice + 1}: ring/sync off, "
                             "no spare modulator voice in this mode.")
