"""MIDI import (as a Score) and export (of the arrangement actually played)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi

from .analysis import key_of, suggest_genre
from .arrange import Arrangement
from .cleanup import fit_grid
from .model import Chord, Hit, Note, Score, Section

DRUM_MAP = {"kick": 36, "snare": 38, "hat": 42}


def export_midi(arr: Arrangement, tempo: float, path: str | Path) -> Path:
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    drums = pretty_midi.Instrument(0, is_drum=True, name="SID drums")
    for v in arr.voices:
        inst = pretty_midi.Instrument(81 if v.lane.role != "bass" else 38,
                                      name=f"SID{v.chip + 1} V{v.voice + 1} {v.lane.role}")
        for e in v.events:
            vel = int(np.clip(e.velocity * 120, 1, 127))
            if e.kind in DRUM_MAP:
                drums.notes.append(pretty_midi.Note(vel, DRUM_MAP[e.kind], e.start, e.end))
            elif e.kind == "arp":
                step, t, i = 1 / 25, e.start, 0
                while t < e.end - 1e-3:
                    inst.notes.append(pretty_midi.Note(vel, int(e.arp[i % len(e.arp)]), t, min(e.end, t + step)))
                    t += step
                    i += 1
            else:
                inst.notes.append(pretty_midi.Note(vel, int(np.clip(round(e.pitch), 0, 127)), e.start, e.end))
        if inst.notes:
            pm.instruments.append(inst)
    if drums.notes:
        pm.instruments.append(drums)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    return path


def _chords_from_notes(notes: list[Note], beats: list[float], duration: float) -> list[Chord]:
    grid = [0.0] + [b for b in beats[::2] if b > 0.05] + [duration]
    out: list[Chord] = []
    for a, b in zip(grid, grid[1:]):
        w = np.zeros(12)
        for n in notes:
            overlap = min(b, n.end) - max(a, n.start)
            if overlap > 0:
                w[n.pitch % 12] += overlap * (1.5 if n.pitch < 52 else 1.0)
        if w.sum() <= 0:
            continue
        best = max(((w[r] * 1.2 + w[(r + t) % 12] + w[(r + 7) % 12], r, q)
                    for r in range(12) for q, t in (("maj", 4), ("min", 3))))
        conf = float(min(1.0, best[0] / (w.sum() * 1.2)))
        if out and (out[-1].root, out[-1].quality) == best[1:] and abs(out[-1].end - a) < 1e-6:
            out[-1].end = b
        else:
            out.append(Chord(a, b, best[1], best[2], conf))
    return out


def import_midi(path: str | Path) -> Score:
    pm = pretty_midi.PrettyMIDI(str(path))
    duration = float(pm.get_end_time())
    if duration <= 0:
        raise ValueError("The MIDI file contains no notes.")
    melodic = [i for i in pm.instruments if not i.is_drum and i.notes]
    to_notes = lambda inst: [Note(n.start, n.end, n.pitch, n.velocity / 127, 1.0) for n in inst.notes]
    mean = lambda i: float(np.mean([n.pitch for n in i.notes]))
    bass_i = next((i for i in melodic if 32 <= i.program <= 39), None)
    if bass_i is None and len(melodic) > 1:
        low = min(melodic, key=mean)
        bass_i = low if mean(low) < 55 else None
    rest = [i for i in melodic if i is not bass_i]
    # The melody is usually a busy, mostly monophonic, high part.
    def melody_score(i):
        notes = sorted(i.notes, key=lambda n: n.start)
        mono = np.mean([b.start >= a.end - 0.05 for a, b in zip(notes, notes[1:])]) if len(notes) > 1 else 1
        named = any(k in (i.name or "").lower() for k in ("melody", "lead", "vocal", "voice"))
        return 100 * named + mono * 2 + mean(i) / 24 + min(len(notes), 200) / 200
    lead_i = max(rest, key=melody_score) if rest else None
    lead = to_notes(lead_i) if lead_i else []
    harmony = [n for i in rest if i is not lead_i for n in to_notes(i)]
    bass = to_notes(bass_i) if bass_i else []
    drums = []
    for inst in pm.instruments:
        if inst.is_drum:
            for n in inst.notes:
                kind = "kick" if n.pitch in (35, 36) else "snare" if n.pitch in (37, 38, 39, 40) else "hat"
                drums.append(Hit(n.start, kind, n.velocity / 127))
    beats = [float(b) for b in pm.get_beats()]
    _, tempi = pm.get_tempo_changes()
    tempo = float(tempi[0]) if len(tempi) else 120.0
    every = lead + harmony + bass
    # Transcription tools write a placeholder 120 BPM; then the notes say more than the header.
    if len(tempi) <= 1 and abs(tempo - 120.0) < 0.01:
        fitted = fit_grid([n.start for n in every], duration)
        if fitted:
            beats, tempo = fitted, 60.0 / (fitted[1] - fitted[0])
    profile = np.zeros(12)
    for n in every:
        profile[n.pitch % 12] += n.end - n.start
    chords = _chords_from_notes(every, beats, duration)
    key, conf = key_of(profile, chords) if every else ("C major", 0.0)
    genre, gconf = suggest_genre(tempo, key, drums, beats)
    return Score(Path(path).stem, duration, tempo, key, conf, genre, gconf, beats,
                 chords, [Section(0, duration, "song")],
                 sorted(lead, key=lambda n: n.start), [], sorted(bass, key=lambda n: n.start),
                 sorted(harmony, key=lambda n: n.start), sorted(drums, key=lambda h: h.time))
