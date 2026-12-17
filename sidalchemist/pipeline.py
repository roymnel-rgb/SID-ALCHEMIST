"""End to end: source file → Score → Arrangement → SID audio → export."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import cloud, engines
from .engines import without_melody
from . import analysis, transcribe
from .arrange import Arrangement, arrange
from .audio import AUDIO_EXT, SR, decode, encode
from .midi import export_midi, import_midi
from .mix import MixSettings, mix, render_chips
from .model import Score
from .quality import check
from .separate import demucs_available, separate_demucs, separate_hpss

MIDI_EXT = {".mid", ".midi"}
MAX_SECONDS = 15 * 60


class Cancelled(Exception):
    pass


@dataclass
class Options:
    mode: str = "dual"
    preset: str | None = None          # None = use the suggestion
    model: int | None = None           # None = preset default
    separation: str = "auto"           # auto | demucs | hpss
    engine: str = "auto"               # auto | best = require them | cloud = private HF Space | basic
    vocals: str = "lead"               # lead = transcribe into a SID voice | remove
    drums: str = "sid"                 # sid | original (hybrid) | none
    replace_vocals_only: bool = False  # keep the original backing, swap the singer for SID
    assignments: dict = field(default_factory=dict)
    mix: MixSettings = field(default_factory=MixSettings)
    overrides: dict = field(default_factory=dict)    # instrument name -> changed parameters
    muted: list = field(default_factory=list)        # "chip:voice"
    dynamics: bool = True              # thin quiet sections, fill into choruses
    smooth: bool = False               # flatten slides, scoops, vibrato and glide
    quantize: str = "off"              # off | 1/8 | 1/8 triplets | 1/16
    bpm: float | None = None           # override the detected tempo of the quantize grid

    @classmethod
    def from_dict(cls, d: dict) -> "Options":
        d = dict(d)
        d["mix"] = MixSettings(**d.get("mix", {}))
        return cls(**d)


class Reporter:
    """Progress and cancellation, shared by CLI, GUI and batch queue."""

    def __init__(self, on_progress=None, cancelled=None, on_log=None):
        self.on_progress, self.cancelled, self.on_log = on_progress, cancelled, on_log

    def check(self):
        if self.cancelled and self.cancelled():
            raise Cancelled()

    def __call__(self, fraction: float, stage: str):
        self.check()
        if self.on_progress:
            self.on_progress(float(np.clip(fraction, 0, 1)), stage)

    def log(self, msg: str):
        if self.on_log:
            self.on_log(msg)


@dataclass
class Project:
    source: str
    score: Score
    original: np.ndarray | None = None
    stems: dict = field(default_factory=dict)
    arrangement: Arrangement | None = None
    remix: np.ndarray | None = None
    chips: list = field(default_factory=list)
    report: dict = field(default_factory=dict)

    def save(self, path: str | Path, options: Options):
        Path(path).write_text(json.dumps(
            {"format": 1, "source": self.source, "score": self.score.to_dict(), "options": asdict(options)}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> tuple["Project", Options]:
        d = json.loads(Path(path).read_text())
        p = cls(d["source"], Score.from_dict(d["score"]))
        src = Path(p.source)
        if src.suffix.lower() in AUDIO_EXT and src.is_file():
            p.original = decode(src)
        return p, Options.from_dict(d["options"])


def _mono22(x: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.resample(x.mean(axis=0), orig_sr=SR, target_sr=analysis.SR_A)


def analyse(path: str | Path, options: Options, report: Reporter | None = None) -> Project:
    report = report or Reporter()
    path = Path(path).resolve()
    if path.suffix.lower() in MIDI_EXT:
        report(0.1, "Reading MIDI")
        return Project(str(path), import_midi(path))

    report(0.02, "Decoding audio")
    audio = decode(path)
    duration = audio.shape[1] / SR
    if duration > MAX_SECONDS:
        raise ValueError(f"Tracks longer than {MAX_SECONDS // 60} minutes are not supported.")
    if duration < 2:
        raise ValueError("The audio is shorter than two seconds.")

    warnings: list[str] = []
    cloud_vocals = None
    if options.engine == "cloud":
        sheet, parts, cloud_vocals = _run_cloud(audio, report, warnings)
    else:
        sheet, parts = _run_engines(audio, options, report, warnings)
    stems = _stems(audio, options, report, warnings, need_transcription=not (sheet and parts),
                   vocals=cloud_vocals)
    ai = "vocals" in stems

    report(0.55, "Analysing tempo, key and structure")
    full = _mono22(audio)
    if sheet and len(sheet.beats) >= 8:
        beats = sheet.beats
        tempo = 60.0 / float(np.polyfit(np.arange(len(beats)), beats, 1)[0])
    else:
        tempo, beats = analysis.tempo_and_beats(full)

    vocal, lead, bass, harmony, drums = [], [], [], [], []
    chords, secs, key, key_conf = [], [], "", 0.0
    if sheet:
        chords, secs, key = sheet.chords, sheet.sections, sheet.key
        vocal, lead = sheet.vocal, sheet.instrumental
        key_conf = 1.0 if key else 0.0
    if parts:
        bass, drums, harmony = parts.bass, parts.drums, without_melody(parts.other, vocal + lead)

    if not (sheet and parts):                     # fill the gaps with the built-in methods
        harmonic = _mono22(stems["bass"] + stems["other"]) if ai else _mono22(stems["harmonic"])
        c = analysis.chroma(harmonic)
        if not chords:
            chords = analysis.chords_from_chroma(c, beats, duration)
        if not key:
            key, key_conf = analysis.key_of(c.mean(axis=1), chords)
        if not parts:
            drums = analysis.drum_hits(_mono22(stems["drums"]), separated=ai)
        report(0.6, "Transcribing")
        b_lead, b_vocal, b_bass, b_harmony = _basic_notes(stems, full, ai)
        if not sheet:
            if parts:
                vocal = parts.voice
                lead, b_harmony = transcribe.melody_from(parts.other)
            else:
                lead, vocal = b_lead, b_vocal
        if not parts:
            bass, harmony = b_bass, b_harmony
        else:
            harmony = harmony or b_harmony
    if not secs:
        secs = analysis.sections(full, beats, duration)
    genre, genre_conf = analysis.suggest_genre(tempo, key, drums, beats)

    score = Score(path.stem, duration, tempo, key, key_conf, genre, genre_conf, beats, chords, secs,
                  lead, vocal, bass, harmony, drums, warnings)
    for name, info in score.confidence_report().items():
        if info["mean_confidence"] < 0.5 or info["low_confidence"] > info["notes"] * 0.3:
            score.warnings.append(f"Low-confidence {name} transcription: {info['low_confidence']} of "
                                  f"{info['notes']} notes are doubtful (shown hatched in the arrangement).")
    for name in ("lead", "bass"):
        if not getattr(score, name) and not (name == "lead" and vocal):
            score.warnings.append(f"No {name} line could be transcribed.")
    if key_conf < 0.4:
        score.warnings.append(f"Key estimate ({key}) is uncertain.")
    return Project(str(path), score, audio, stems)


def _run_engines(audio, options: Options, report: Reporter, warnings: list[str]):
    """SheetSage2 and MuScriptor results, or None for whichever cannot run."""
    if options.engine == "basic":
        return None, None
    have = engines.available()
    jobs = (("sheetsage", "SheetSage2", 0.05, lambda: engines.lead_sheet(audio, log=report.log)),
            ("muscriptor", "MuScriptor", 0.2, lambda: engines.instrument_parts(
                audio, progress=lambda f: report(0.2 + 0.2 * f, "Transcribing instruments"),
                cancel=report.check, log=report.log)))
    results = []
    for key, name, at, run in jobs:
        result = None
        if have[key]:
            report(at, f"Transcribing with {name}")
            try:
                result = run()
            except Cancelled:
                raise
            except Exception as exc:
                if options.engine == "best":
                    raise RuntimeError(f"{name} failed: {exc}") from exc
                warnings.append(f"{name} could not run, so the built-in method was used instead: "
                                f"{str(exc).splitlines()[0][:300]}")
        elif options.engine == "best":
            raise RuntimeError(f"{name} is not installed. Run: sudo sid-alchemist-setup best")
        results.append(result)
    return tuple(results)


def _run_cloud(audio, report: Reporter, warnings: list[str]):
    """(lead sheet, instrument parts, vocal stem) from the cloud; None for whatever failed."""
    report(0.05, "Running the models in the cloud")
    try:
        result, vocals = cloud.run(audio, log=report.log, cancel=report.check)
    except Cancelled:
        raise
    except Exception as exc:
        first = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:300]
        warnings.append(f"The cloud engines could not run, so the built-in methods were used: {first}")
        return None, None, None
    for name, error in result.get("errors", {}).items():
        warnings.append(f"{name} could not run in the cloud: {error}")
    sheet = engines.parse_lead_sheet(result["labs"]) if result.get("labs") else None
    parts = engines.parts_from_dict(result["parts"]) if result.get("parts") else None
    return sheet, parts, vocals


def _stems(audio, options: Options, report: Reporter, warnings: list[str], need_transcription: bool,
           vocals=None):
    stems: dict[str, np.ndarray] = {}
    use_demucs = options.separation in ("auto", "demucs") and demucs_available()
    if options.separation == "demucs" and not use_demucs:
        raise RuntimeError("Demucs is not installed. Run: sudo sid-alchemist-setup-ai")
    if options.engine not in ("basic", "cloud") and options.separation != "hpss" and engines.available()["roformer"]:
        report(0.42, "Isolating vocals")
        try:
            vocals = engines.separate_vocals(audio, progress=lambda f: report(0.42 + 0.06 * f, "Isolating vocals"),
                                             cancel=report.check, log=report.log)
        except Cancelled:
            raise
        except Exception as exc:
            warnings.append(f"Mel-Band RoFormer could not run: {str(exc).splitlines()[0][:300]}")
    backing = audio if vocals is None else audio - vocals
    if use_demucs:
        report(0.48, "Separating stems (AI)")
        try:
            stems = separate_demucs(backing, progress=lambda f: report(0.48 + 0.06 * f, "Separating stems (AI)"),
                                    cancel=report.check, log=report.log)
        except Cancelled:
            raise
        except Exception as exc:
            if options.separation == "demucs":
                raise
            warnings.append(f"AI separation failed, using the basic split instead: {exc}")
    if vocals is not None:
        if stems:
            stems["other"] = stems["other"] + stems["vocals"]        # what Demucs still heard as voice
        else:
            split = separate_hpss(backing)
            stems = {"drums": split["drums"], "other": split["harmonic"], "bass": np.zeros_like(audio)}
        stems["vocals"] = vocals
    if not stems:
        report(0.1, "Splitting harmonic and percussive sound")
        stems = separate_hpss(audio)
        if need_transcription:
            warnings.append("No AI stem separation: vocals cannot be isolated or removed, and bass, melody "
                            "and drums are estimated from the full mix. Expect lower accuracy.")
    return stems


def _basic_notes(stems, full, ai: bool):
    """(lead, vocal, bass, harmony) from Basic Pitch and pYIN."""
    vocal = []
    if ai:
        other = _mono22(stems["other"])
        lead, harmony = transcribe.melody_from(transcribe.polyphonic(other, analysis.SR_A, fmin=110))
        bass = transcribe.monophonic(_mono22(stems["bass"]), analysis.SR_A, 32.7, 330)
        vox = _mono22(stems["vocals"])
        # Skip pitch tracking when the vocal stem holds only separation bleed.
        if np.sqrt(np.mean(vox ** 2)) > 0.08 * np.sqrt(np.mean(full ** 2)):
            vocal = transcribe.monophonic(vox, analysis.SR_A, 80, 1100, min_len=0.09)
    else:
        import librosa
        from scipy.signal import butter, sosfiltfilt
        harmonic = _mono22(stems["harmonic"])
        notes = transcribe.polyphonic(harmonic, analysis.SR_A, fmin=41)
        lead, harmony = transcribe.melody_from([n for n in notes if n.pitch >= 52])
        low = sosfiltfilt(butter(6, 260, fs=analysis.SR_A, output="sos"), librosa.to_mono(harmonic))
        bass = transcribe.monophonic(low.astype(np.float32), analysis.SR_A, 32.7, 262)
    return lead, vocal, bass, harmony


def render(project: Project, options: Options, report: Reporter | None = None) -> Project:
    report = report or Reporter()
    report(0.78, "Arranging for SID")
    hybrid = options.drums == "original"
    drums_stem = backing = None
    notes = []
    if options.replace_vocals_only:
        if "vocals" not in project.stems:
            raise RuntimeError("Vocal replacement needs AI stem separation (the vocals must be isolated).")
        if not project.score.vocal:
            raise RuntimeError("No vocal melody was found to replace.")
        backing = sum(project.stems[k] for k in ("drums", "bass", "other"))
    elif hybrid:
        if "drums" in project.stems:
            drums_stem = project.stems["drums"]
        else:
            hybrid = False
            notes.append("Original percussion is not available for this source; using SID drums.")

    arr = arrange(project.score, options.mode, options.preset, options.model, options.assignments,
                  use_vocals=options.vocals == "lead" or options.replace_vocals_only,
                  drums=options.drums == "sid" or (options.drums == "original" and not hybrid),
                  overrides=options.overrides, muted=options.muted,
                  dynamics=options.dynamics, smooth=options.smooth,
                  quantize=options.quantize, bpm=options.bpm)
    if options.replace_vocals_only:
        # Only the lead voices play, and only where somebody was singing.
        sung = [(n.start, n.end) for n in project.score.vocal]
        for v in arr.voices:
            v.events = [e for e in v.events if v.lane.role == "lead" and
                        any(e.start < b + 0.3 and e.end > a - 0.3 for a, b in sung)]
    arr.notes += notes

    report(0.82, f"Emulating {arr.chips} SID chip(s), MOS {arr.model}")
    chips = render_chips(arr, progress=lambda f: report(0.82 + 0.1 * f, "Emulating SID"), cancel=report.check)
    report(0.93, "Mixing and mastering")
    remix = mix(arr, chips, options.mix, drums_stem, backing)
    report(0.97, "Checking the result")
    project.arrangement, project.chips, project.remix = arr, chips, remix
    project.report = check(remix, project.original)
    project.report["transcription"] = project.score.confidence_report()
    project.report["warnings"] = project.score.warnings + arr.notes
    report(1.0, "Done")
    return project


def export(project: Project, path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() in MIDI_EXT:
        return export_midi(project.arrangement, project.score.tempo, path)
    return encode(project.remix, path, title=f"{project.score.title} (SID Alchemist)")


def remix(project: Project, options: Options) -> Project:
    """Re-balance already emulated chips (mixer changes only; no re-arranging)."""
    stems = project.stems
    drums = stems.get("drums") if options.drums == "original" and not options.replace_vocals_only else None
    backing = sum(stems[k] for k in ("drums", "bass", "other")) \
        if options.replace_vocals_only and "vocals" in stems else None
    project.remix = mix(project.arrangement, project.chips, options.mix, drums, backing)
    return project


def convert(source: str | Path, outputs: list[str | Path], options: Options | None = None,
            report: Reporter | None = None) -> Project:
    options = options or Options()
    project = render(analyse(source, options, report), options, report)
    for out in outputs:
        export(project, out)
    return project
