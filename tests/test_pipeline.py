"""Transcription accuracy, rendered audio and exports on the original test song."""
import json
import subprocess

import mir_eval
import numpy as np
import pretty_midi
import pytest

from sidalchemist.pipeline import Cancelled, Options, Project, Reporter, analyse, export, render


def f_measure(notes, truth):
    ref = np.array([[a, b] for a, b, _ in truth])
    est = np.array([[n.start, n.end] for n in notes])
    hz = mir_eval.util.midi_to_hz
    return mir_eval.transcription.precision_recall_f1_overlap(
        ref, hz(np.array([p for *_, p in truth])), est, hz(np.array([n.pitch for n in notes])),
        onset_tolerance=0.05, offset_ratio=None)[2]


def test_tempo_key_chords(analysed, song):
    s, truth = analysed.score, song[1]
    assert s.tempo == pytest.approx(124, abs=1)
    assert s.key == "A minor"
    hits = 0
    for start, end, root, quality in truth["chords"]:
        mid = (start + end) / 2
        c = next(c for c in s.chords if c.start <= mid < c.end)
        hits += (c.root, c.quality) == (root, quality)
    assert hits / len(truth["chords"]) >= 0.85


def test_note_transcription(analysed, song):
    assert f_measure(analysed.score.bass, song[1]["bass"]) > 0.85
    assert f_measure(analysed.score.lead, song[1]["melody"]) > 0.65


def test_drum_timing(analysed, song):
    for kind in ("kick", "snare", "hat"):
        ref = np.array([t for t, k in song[1]["drums"] if k == kind])
        est = np.array([h.time for h in analysed.score.drums if h.kind == kind])
        assert mir_eval.onset.f_measure(ref, est, window=0.05)[0] > 0.85, kind


def test_uncertainty_is_reported(analysed):
    assert any("No AI stem separation" in w for w in analysed.score.warnings)
    assert all(0 <= n.confidence <= 1 for n in analysed.score.bass)


@pytest.fixture(scope="module")
def rendered(analysed):
    return render(analysed, Options(mode="dual"))


def test_render_quality(rendered, song):
    r = rendered.report
    assert rendered.remix.shape[0] == 2
    assert rendered.remix.shape[1] / 44100 == pytest.approx(song[1]["duration"] + 0.5 + 1.5, abs=0.2)
    assert r["clipped_samples"] == 0 and r["peak_dbfs"] <= -0.9 and r["rms_dbfs"] > -30
    assert r["harmony_match"] > 0.75 and r["rhythm_match"] > 0.35
    assert not np.allclose(rendered.remix[0], rendered.remix[1])


@pytest.mark.parametrize("mode", ["c64", "quad", "extended"])
def test_every_mode_renders(analysed, mode):
    p = render(Project(analysed.source, analysed.score, analysed.original, analysed.stems), Options(mode=mode))
    assert p.report["rms_dbfs"] > -30 and p.report["clipped_samples"] == 0


def test_hybrid_uses_original_percussion(analysed, rendered):
    p = render(Project(analysed.source, analysed.score, analysed.original, analysed.stems),
               Options(mode="dual", drums="original"))
    assert not any(e.kind in ("kick", "snare", "hat") for v in p.arrangement.voices for e in v.events)
    assert p.report["rhythm_match"] > 0.3


def test_vocal_replacement_requires_isolated_vocals(analysed):
    with pytest.raises(RuntimeError, match="AI stem separation"):
        render(Project(analysed.source, analysed.score, analysed.original, analysed.stems),
               Options(replace_vocals_only=True))


@pytest.mark.parametrize("ext,codec", [("mp3", "mp3"), ("wav", "pcm_s24le"), ("flac", "flac")])
def test_audio_export(rendered, tmp_path, ext, codec):
    out = export(rendered, tmp_path / f"out.{ext}")
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json",
                                      str(out)], capture_output=True, text=True).stdout)
    stream = info["streams"][0]
    assert stream["codec_name"] == codec and stream["channels"] == 2
    if ext == "mp3":
        assert int(stream["bit_rate"]) == 320000


def test_midi_export_and_reimport(rendered, tmp_path):
    out = export(rendered, tmp_path / "out.mid")
    pm = pretty_midi.PrettyMIDI(str(out))
    assert any(i.is_drum for i in pm.instruments) and len(pm.instruments) >= 5
    p = render(analyse(out, Options()), Options(mode="c64"))
    assert p.original is None and p.report["rms_dbfs"] > -30


def test_project_roundtrip(rendered, tmp_path):
    path = tmp_path / "x.sidproj"
    rendered.save(path, Options(mode="quad", assignments={"lead": "Saw Lead"}))
    p, o = Project.load(path)
    assert p.score.to_dict() == rendered.score.to_dict() and o.mode == "quad" and o.assignments["lead"] == "Saw Lead"


def test_cancel(analysed):
    with pytest.raises(Cancelled):
        render(analysed, Options(), Reporter(cancelled=lambda: True))


def test_bad_input(tmp_path):
    bad = tmp_path / "x.mp3"
    bad.write_bytes(b"not audio")
    with pytest.raises(Exception, match="Could not decode"):
        analyse(bad, Options())


def test_demucs_integration_with_untrained_network(song):
    """Exercises the separation code path without downloading weights. Says nothing about quality."""
    pytest.importorskip("demucs")
    import torch
    from sidalchemist.audio import decode
    from sidalchemist.separate import separate_demucs
    torch.manual_seed(0)
    audio = decode(song[0])[:, :44100 * 3]
    stems = separate_demucs(audio, "demucs_unittest")
    assert set(stems) == {"drums", "bass", "other", "vocals"}
    assert all(v.shape == audio.shape for v in stems.values())


def test_tempo_does_not_drift_on_long_songs():
    from sidalchemist.analysis import SR_A, tempo_and_beats
    y = np.zeros(SR_A * 200, np.float32)
    click = (np.random.default_rng(0).standard_normal(400) * np.exp(-np.arange(400) / 60)).astype(np.float32)
    for i in range(int(200 * 124 / 60) - 1):
        start = int(i * 60 / 124 * SR_A)
        y[start:start + 400] += click
    assert tempo_and_beats(y)[0] == pytest.approx(124, abs=0.2)


def test_overtone_ghosts_are_removed_but_real_octaves_stay():
    from sidalchemist.model import Note
    from sidalchemist.transcribe import drop_harmonics
    real = Note(1.0, 1.5, 72, 1.0, 1.0)
    ghost = Note(1.01, 1.4, 84, 0.72, 0.55)
    doubling = Note(1.0, 1.5, 60, 0.95, 0.9)
    lone = Note(3.0, 3.4, 84, 0.72, 0.55)
    assert drop_harmonics([real, ghost, lone]) == [real, lone]
    assert drop_harmonics([real, doubling]) == [real, doubling]


def test_sections_follow_loudness_changes_and_uniform_songs_stay_full():
    import numpy as np
    import synth
    from sidalchemist import analysis
    audio, stems, _ = synth.render(bars=24)
    bar = 4 * synth.BEAT
    beats = [i * synth.BEAT for i in range(96)]

    def labels(x):
        import librosa
        y = librosa.resample(x, orig_sr=synth.SR, target_sr=analysis.SR_A)
        return analysis.sections(y, beats, len(y) / analysis.SR_A)

    quiet, loud = int(8 * bar * synth.SR), int(16 * bar * synth.SR)
    shaped = audio[0].copy()
    shaped[:quiet] = stems["pad"][0][:quiet]
    shaped[quiet:loud] *= 0.6
    found = labels(shaped)
    assert [s.label for s in found] == ["intro", "verse", "chorus"]
    assert abs(found[1].start - 8 * bar) < 0.1 and abs(found[2].start - 16 * bar) < 0.1
    assert {s.label for s in labels(audio[0])} == {"chorus"}


def test_engine_outputs_are_read_correctly():
    from sidalchemist import engines
    from sidalchemist.model import Note
    sheet = engines.parse_lead_sheet({
        "melody_vocal": "1.0\t1.5\t69\n",
        "chord": "0.0\t2.0\tBb:min7/5\n2.0\t4.0\tN\n4.0\t6.0\tF#:hdim7\n6.0\t8.0\tC\n",
        "structure": "0\t4\tintro\n4\t8\tchorus\n8\t12\tbridge\n12\t16\tpre-chorus\n",
        "beat": "0.5\t1\t4\t4\n1.0\t2\t4\t4\n",
        "key": "0\t2\tC:major\n2\t16\tEb:minor\n",
    })
    assert sheet.vocal == [Note(1.0, 1.5, 69, 0.85, 1.0)] and sheet.instrumental == []
    assert [(c.root, c.quality) for c in sheet.chords] == [(10, "min"), (6, "dim"), (0, "maj")]
    assert [(s.label, s.start, s.end) for s in sheet.sections] == [
        ("intro", 0, 4), ("chorus", 4, 12), ("verse", 12, 16)]
    assert sheet.beats == [0.5, 1.0] and sheet.key == "Eb minor"

    parts = engines.parse_parts([("electric_bass", 40, 1.0, 1.5), ("bassoon", 50, 0.0, 1.0),
                                 ("voice", 67, 0.5, 0.9), ("drums", 36, 0.0, 0.1), ("drums", 42, 0.25, 0.3)])
    assert [n.pitch for n in parts.bass] == [40] and [n.pitch for n in parts.voice] == [67]
    assert [n.pitch for n in parts.other] == [50] and [h.kind for h in parts.drums] == ["kick", "hat"]
    assert engines.without_melody([Note(1.0, 2, 57), Note(1.0, 2, 60)], [Note(1.02, 2, 69)]) == [Note(1.0, 2, 60)]


def test_pipeline_uses_the_engines_when_present(tmp_path, monkeypatch):
    import soundfile as sf
    import synth
    from sidalchemist import engines
    from sidalchemist.model import Chord, Hit, Note, Section
    from sidalchemist.pipeline import Options, analyse
    audio, _, gt = synth.render(bars=4)
    path = tmp_path / "s.wav"
    sf.write(path, audio.T, synth.SR)
    beat = synth.BEAT
    monkeypatch.setattr(engines, "available", lambda: {"sheetsage": True, "muscriptor": True, "roformer": False})
    monkeypatch.setattr(engines, "lead_sheet", lambda a, **k: engines.LeadSheet(
        vocal=[Note(0, 1, 76)], chords=[Chord(0, 8, 9, "min")], sections=[Section(0, 8, "verse")],
        beats=[i * beat for i in range(16)], key="A minor"))
    monkeypatch.setattr(engines, "instrument_parts", lambda a, **k: engines.Parts(
        bass=[Note(0, 1, 33)], other=[Note(0, 1, 60)], drums=[Hit(0, "kick")]))
    s = analyse(path, Options(separation="hpss")).score
    assert abs(s.tempo - 124) < 0.1 and s.key == "A minor"
    assert [n.pitch for n in s.vocal] == [76] and [n.pitch for n in s.bass] == [33]
    assert [n.pitch for n in s.harmony] == [60] and [h.kind for h in s.drums] == ["kick"]

    def broken(a, **k):
        raise OSError("gated repo")
    monkeypatch.setattr(engines, "instrument_parts", broken)
    s = analyse(path, Options(separation="hpss")).score
    assert s.bass and any("MuScriptor could not run" in w for w in s.warnings)
    with pytest.raises(RuntimeError, match="MuScriptor failed"):
        analyse(path, Options(separation="hpss", engine="best"))


def test_diagnose_reports_each_missing_piece(monkeypatch):
    import importlib
    from sidalchemist import engines
    real = importlib.import_module

    def fake(name, *a):
        if name == "torchaudio":
            raise OSError("libcudart.so.13: cannot open shared object file")
        return real("json")
    monkeypatch.setattr(engines.importlib, "import_module", fake)
    found = dict(engines.diagnose())
    assert "libcudart" in found["torchaudio"] and found["PyTorch"] == ""
