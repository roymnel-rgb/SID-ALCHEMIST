# Architecture

    sources/ ──► audio.decode ──► separate ──► analysis + transcribe ──► Score (JSON)
    (adapters)                    Demucs or HPSS                           │
                                                                           ▼
     export ◄── mix/master ◄── libresidfp × 1/2/4/8 ◄── driver ◄── arrange (Arrangement)
     MP3/WAV/FLAC/MIDI                                 register writes

| Module | Responsibility |
|---|---|
| `model.py` | `Score`, notes, chords, hits, with per-note confidence. The contract between stages. |
| `sources/` | One `SourceAdapter` per provider. The engine never sees where audio came from. |
| `separate.py`, `hardware.py` | Stem separation; device and segment size from free VRAM; CPU fallback. |
| `engines.py` | Optional SheetSage2, MuScriptor and Mel-Band RoFormer, with fallback to the built-in methods. |
| `cleanup.py` | Optional pitch-bend smoothing and beat-grid quantizing, applied to a copy at arrange time. |
| `analysis.py` | Tempo, beats, key, chords, sections, drum onsets, preset suggestion. |
| `transcribe.py` | Basic Pitch (ONNX) for polyphony, pYIN for bass and vocals. |
| `arrange.py` | Voice allocation: a table of *lanes* per SID mode; drum/note voice sharing; ring/sync donors; thins added layers in quiet sections and adds chorus fills. |
| `instruments.py` | Instrument parameters and genre presets. |
| `driver.py` | The C64-style player: 200 Hz ticks, ADSR, PWM, vibrato, portamento, arpeggio, drum wavetables, hard restart, filter. |
| `native/sidshim.cpp`, `sid.py` | C ABI over libresidfp; exact-clock resampling. |
| `mix.py` | Chip panning, original stems for hybrid modes, compression, loudness, limiter. |
| `quality.py` | Chroma and onset comparison with the original, clipping, silence. |
| `pipeline.py` | Orchestration, progress, cancellation, project files. Used by CLI, GUI and queue. |
| `jobs.py` | Persistent queue: atomic JSON, retries with back-off, resume after interruption. |
| `gui/` | PySide6 window, timeline, VU/LED meters, A/B player. |

## Adding a source
Subclass `SourceAdapter`, implement `matches` and `fetch` (returning `Track` objects),
decorate with `@register`, and import the module in `sources/__init__.py`.
Raise `SourceError` for permanent failures; other exceptions are retried by the queue.

## Design choices
* The `Score` is independent of the SID, so instruments, presets and mode can change without
  re-analysing the song.
* Each chip is genuine: three voices, one shared filter, no per-voice volume. Dynamics come from
  the envelope's sustain level. Extra voices mean extra chips, not extra features.
* Ring modulation and sync use the preceding voice as modulator, so they are enabled only when a
  doubling or empty voice can be given up. The report says when they were turned off.
