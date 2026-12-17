# Development status: 0.3.0 (2026-12-16)

## Verified (automated tests, or an install on clean-ish Ubuntu 24.04)
* File → analysis → arrangement → emulated SID → MP3 320k / WAV 24-bit / FLAC / MIDI.
* Chip behaviour read back from the emulator: pitch, envelope, filter, ring, sync, 6581 vs 8580.
* All four SID modes, all seven presets, hybrid percussion, instrument edits, muting.
* GUI driven headlessly: import, edit, re-render, A/B switch, export, cancel. Starts on X11.
* Persistent queue: retry, cancel, resume. Spotify matching logic with a stubbed title lookup.
* `.deb` builds, installs, runs as an ordinary user, and removes cleanly.
* The CUDA dependency set installs on Python 3.12 and falls back to CPU without a GPU.

## Measured on the synthetic test song (basic split, no AI)
Tempo 123.8 (true 124) · key A minor (correct) · chords all correct · bass note F1 0.97 ·
melody F1 0.89 · kick precision 0.89 / recall 0.98, snare and hat 1.00.
A 4-minute song in 24-voice mode took about 2 minutes on 2 CPU cores, peak 2.7 GB RAM.

`tests/benchmark.py` repeats the note tests over five variants (key, tempo, lead tone):
mean melody F1 0.94 (was 0.86 in 0.1.0), bass F1 0.99. The ghost-note filter was tuned on these,
so treat them as optimistic.

**These figures are for a clean, simple, computer-generated song. Real recordings will do worse.**

## Not verified
* **Demucs with real weights.** The build machine could not reach huggingface.co. The code path
  runs with an untrained network, which says nothing about separation quality. Vocal
  transcription and "replace vocals only" therefore have not run on real separated vocals.
* **Live downloads** (YouTube, SoundCloud, Bandcamp, Internet Archive, Spotify lookup): routing
  and safety checks are tested; no network download was performed.
* **GPU processing**, and audible playback through a real sound device.
* **Musical quality by ear.** The automatic checks catch silence, clipping, wrong harmony and lost
  rhythm. They cannot tell whether an arrangement is good. Nothing here is claimed to match
  handcrafted SID arrangements.
* Real commercial or live recordings.

## Pitch-bend smoothing and quantizing (0.3.0)
Off by default; tested on constructed note lists, not on a real recording. Smoothing can also
flatten intentional bends and fast semitone ornaments. Quantizing assumes straight or triplet
subdivisions of the detected beat (no swing setting).

## Known limitations
* Melody extraction from the full mix is the weakest stage without AI stems.
* Genre is a rule of thumb from tempo and kick pattern; choose the preset yourself if it matters.
* Sections change how full the arrangement is (plus a snare fill into choruses), not which
  instruments play. No new counter-melodies.
* Section detection was checked only on synthetic songs, assumes 4/4 from the first beat and
  labels by loudness. Untick "Follow song sections" (CLI: `--flat`) if it guesses badly.
* Constant tempo is assumed for the delay and bass figures.
* Individual notes cannot be edited in the app (export MIDI, edit, re-import).
* One Spotify track link at a time; playlists and albums are not read.
* Stems are not saved in project files.
* BS-RoFormer, MT3 and Essentia are deliberately not used (see THIRD_PARTY.md).

## Next
1. Run real songs with Demucs; tune transcription and presets from listening.
2. Per-section instrument changes and breakdown effects.
3. Note editor with a confidence filter.
4. Optional higher-quality vocal separation if a suitably licensed model is found.
