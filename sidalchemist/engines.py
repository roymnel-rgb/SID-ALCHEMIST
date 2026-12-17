"""Optional higher-accuracy engines, each loaded only when installed.

* SheetSage2 (m-a-p, CC BY-NC 4.0): melody, chords, beats, key and song structure.
* MuScriptor (Kyutai/Mirelo, CC BY-NC 4.0, gated): notes per instrument, including drums.
* Mel-Band RoFormer (Kimberley Jensen, MIT): vocal isolation.

Weights are never shipped; they download to the user's Hugging Face cache on first use.
"""
from __future__ import annotations

import gc
import importlib
import importlib.util
from dataclasses import asdict, dataclass, field

import numpy as np

from . import paths
from .audio import SR
from .model import Chord, Hit, Note, Section

SHEETSAGE_REPO = "m-a-p/SheetSage2"
ROFORMER_REPO, ROFORMER_FILE, ROFORMER_REV = "KimberleyJSN/melbandroformer", "MelBandRoformer.ckpt", None
MUSCRIPTOR_SIZE = "medium"

ROFORMER_CONFIG = dict(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1,
                       freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8, attn_dropout=0.0,
                       ff_dropout=0.0, flash_attn=True, dim_freqs_in=1025, sample_rate=44100,
                       stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
                       stft_normalized=False, mask_estimator_depth=2)
ROFORMER_CHUNK = 352800


def _has(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


def available() -> dict[str, bool]:
    return {"sheetsage": _has("torch", "transformers"), "muscriptor": _has("torch", "muscriptor"),
            "roformer": _has("torch", "bs_roformer", "huggingface_hub")}


def locked_revision(repo: str) -> str:
    """The model version first downloaded, kept from then on.

    SheetSage2 runs Python shipped with the model, so a later change upstream must not be
    picked up silently. Delete the file to move to a newer version on purpose.
    """
    record = paths.data_dir() / (repo.replace("/", "--") + ".revision")
    if record.is_file():
        return record.read_text().strip()
    from huggingface_hub import HfApi
    revision = HfApi().model_info(repo).sha
    record.write_text(revision + "\n")
    return revision


def diagnose() -> list[tuple[str, str]]:
    """(check, problem) pairs; an empty problem means the check passed."""
    results = []

    def check(name, fn):
        try:
            fn()
            results.append((name, ""))
        except Exception as exc:
            results.append((name, f"{type(exc).__name__}: {str(exc).strip()[:300]}"))

    for name, module in (("PyTorch", "torch"), ("torchaudio", "torchaudio"), ("SheetSage2 libraries", "transformers"),
                         ("MuScriptor", "muscriptor"), ("beat detector", "beat_this.inference"),
                         ("Mel-Band RoFormer", "bs_roformer")):
        check(name, lambda: importlib.import_module(module))

    def access(repo):
        from huggingface_hub import HfApi
        HfApi().auth_check(repo)

    for size in ("small", "medium"):
        check(f"access to muscriptor-{size}", lambda: access(f"MuScriptor/muscriptor-{size}"))
    return results


def _device(min_free_gb: float) -> str:
    import torch
    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 2**30 >= min_free_gb:
        return "cuda"
    return "cpu"


def _free():
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ vocal isolation
def separate_vocals(audio: np.ndarray, progress=None, cancel=None, log=None) -> np.ndarray:
    """Vocal stem of 44.1 kHz stereo audio, by overlap-added chunks."""
    import torch
    from bs_roformer.mel_band_roformer import MelBandRoformer
    from huggingface_hub import hf_hub_download

    ckpt = hf_hub_download(ROFORMER_REPO, ROFORMER_FILE, revision=ROFORMER_REV)
    model = MelBandRoformer(**ROFORMER_CONFIG)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)    # never unpickle code
    model.load_state_dict(state.get("state_dict", state))
    device = _device(4.0)
    if log:
        log(f"Isolating vocals on the {'GPU' if device == 'cuda' else 'CPU'}")
    model.to(device).eval()
    n, size = audio.shape[1], ROFORMER_CHUNK
    step = size // 2
    window = np.hanning(size + 2)[1:-1].astype(np.float32)
    padded = np.pad(audio, ((0, 0), (step, size)))
    out = np.zeros_like(padded)
    weight = np.zeros(padded.shape[1], np.float32)
    starts = range(0, n + step, step)
    with torch.inference_mode():
        for k, a in enumerate(starts):
            if cancel:
                cancel()
            x = torch.from_numpy(np.ascontiguousarray(padded[:, a:a + size])).float()[None].to(device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                y = model(x)
            y = y.float().cpu().numpy().reshape(2, -1)
            m = min(y.shape[1], size)
            out[:, a:a + m] += y[:, :m] * window[:m]
            weight[a:a + m] += window[:m]
            if progress:
                progress((k + 1) / len(starts))
    del model
    _free()
    return (out / np.maximum(weight, 1e-6))[:, step:step + n].astype(np.float32)


# ------------------------------------------------------------------ SheetSage2
@dataclass
class LeadSheet:
    vocal: list[Note] = field(default_factory=list)
    instrumental: list[Note] = field(default_factory=list)
    chords: list[Chord] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    beats: list[float] = field(default_factory=list)
    key: str = ""


PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def chord_from_label(start: float, end: float, label: str) -> Chord | None:
    """'Bb:min7/5' style labels, reduced to the triads the arranger plays."""
    root, _, quality = label.split("/")[0].partition(":")
    if not root or root[0] not in PITCH_CLASS:
        return None                                    # N (no chord), X, ?
    pc = (PITCH_CLASS[root[0]] + root.count("#") - root[1:].count("b")) % 12
    kind = "min" if quality.startswith("min") else "dim" if quality.startswith(("dim", "hdim")) else "maj"
    return Chord(start, end, pc, kind)


def section_label(label: str) -> str:
    """Map song-structure names to how full the arrangement should be."""
    s = label.lower().replace("-", "").replace("_", "")
    for name in ("intro", "outro", "verse"):
        if name in s:
            return name
    if "prechorus" in s:
        return "verse"
    if "break" in s or "silence" in s:
        return "break"
    return "chorus"                                    # chorus, bridge, solo, instrumental


def _rows(text: str) -> list[list[str]]:
    return [line.split("\t") for line in text.splitlines() if line.strip()]


def parse_lead_sheet(labs: dict[str, str]) -> LeadSheet:
    sheet = LeadSheet()
    for name, out in (("melody_vocal", sheet.vocal), ("melody_instrumental", sheet.instrumental)):
        for start, end, pitch in _rows(labs.get(name, "")):
            out.append(Note(float(start), float(end), int(float(pitch)), 0.85, 1.0))
    for start, end, label in _rows(labs.get("chord", "")):
        chord = chord_from_label(float(start), float(end), label)
        if chord:
            sheet.chords.append(chord)
    for start, end, label in _rows(labs.get("structure", "")):
        label = section_label(label)
        if sheet.sections and sheet.sections[-1].label == label:
            sheet.sections[-1].end = float(end)
        else:
            sheet.sections.append(Section(float(start), float(end), label))
    sheet.beats = [float(r[0]) for r in _rows(labs.get("beat", ""))]
    keys = _rows(labs.get("key", ""))
    if keys:
        longest = max(keys, key=lambda r: float(r[1]) - float(r[0]))[2]
        sheet.key = longest.replace(":", " ")
    return sheet


def lead_sheet(audio: np.ndarray, log=None) -> LeadSheet:
    import librosa
    from transformers import AutoModel

    mono = librosa.resample(audio.mean(axis=0), orig_sr=SR, target_sr=24000)
    device = _device(4.5)
    if log:
        log(f"SheetSage2 is writing the lead sheet on the {'GPU' if device == 'cuda' else 'CPU'}")
    model = AutoModel.from_pretrained(SHEETSAGE_REPO, revision=locked_revision(SHEETSAGE_REPO),
                                      trust_remote_code=True).eval().to(device)
    result = model.transcribe(mono, sampling_rate=24000)
    sheet = parse_lead_sheet(result["labs"])
    del model
    _free()
    return sheet


# ------------------------------------------------------------------ MuScriptor
BASS = {"acoustic_bass", "electric_bass", "contrabass"}
DRUM_KIND = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 39: "snare", 40: "snare",
             41: "kick", 43: "kick", 45: "snare", 47: "snare", 48: "snare", 50: "snare"}


@dataclass
class Parts:
    voice: list[Note] = field(default_factory=list)
    bass: list[Note] = field(default_factory=list)
    other: list[Note] = field(default_factory=list)
    drums: list[Hit] = field(default_factory=list)


def parse_parts(events) -> Parts:
    """events: iterable of (instrument, pitch, start, end)."""
    parts = Parts()
    for instrument, pitch, start, end in events:
        if instrument == "drums":
            parts.drums.append(Hit(start, DRUM_KIND.get(pitch, "hat"), 0.8))
            continue
        bucket = parts.bass if instrument in BASS else parts.voice if instrument == "voice" else parts.other
        bucket.append(Note(start, max(end, start + 0.03), int(pitch), 0.8, 1.0))
    for notes in (parts.voice, parts.bass, parts.other):
        notes.sort(key=lambda n: (n.start, -n.pitch))
    parts.drums.sort(key=lambda h: h.time)
    return parts


def parts_to_dict(parts: Parts) -> dict:
    return asdict(parts)


def parts_from_dict(data: dict) -> Parts:
    return Parts(*([Note(**n) for n in data[k]] for k in ("voice", "bass", "other")),
                 [Hit(**h) for h in data["drums"]])


def instrument_parts(audio: np.ndarray, progress=None, cancel=None, log=None) -> Parts:
    import torch
    from muscriptor import TranscriptionModel

    device = _device(3.0)
    if log:
        log(f"MuScriptor is transcribing each instrument on the {'GPU' if device == 'cuda' else 'CPU'}")
    size = MUSCRIPTOR_SIZE if device == "cuda" else "small"
    model = TranscriptionModel.load_model(size, device=device)
    events = []
    wav = torch.from_numpy(np.ascontiguousarray(audio)).float()
    for ev in model.transcribe((wav, SR)):
        if cancel:
            cancel()
        kind = type(ev).__name__
        if kind == "NoteEndEvent":
            s = ev.start_event
            events.append((s.instrument, s.pitch, s.start_time, ev.end_time))
        elif kind == "ProgressEvent" and progress and ev.total:
            progress(ev.completed / ev.total)
    del model
    _free()
    return parse_parts(events)


def without_melody(notes: list[Note], melody: list[Note]) -> list[Note]:
    """Drop accompaniment notes that only repeat the tune, so it is not played twice."""
    starts = [(m.start, m.pitch % 12) for m in melody]
    return [n for n in notes if not any(abs(n.start - t) < 0.1 and n.pitch % 12 == p for t, p in starts)]
