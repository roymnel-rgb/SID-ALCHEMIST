"""Audio to notes: Basic Pitch (polyphonic, ONNX) and pYIN (monophonic)."""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np

from .model import Note

_model = None


def _basic_pitch_model():
    global _model
    if _model is None:
        logging.getLogger().setLevel(logging.ERROR)      # silence missing-backend notices
        import basic_pitch
        from basic_pitch.inference import Model
        path = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
        _model = Model(path)
    return _model


def polyphonic(y: np.ndarray, sr: int, fmin: float = 55.0, fmax: float = 2100.0) -> list[Note]:
    import soundfile as sf
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-3:
        return []
    model = _basic_pitch_model()
    from basic_pitch.inference import predict
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "in.wav"
        sf.write(wav, (y / peak * 0.9).astype(np.float32), sr)
        _, _, events = predict(str(wav), model, onset_threshold=0.5, frame_threshold=0.3,
                               minimum_note_length=70, minimum_frequency=fmin, maximum_frequency=fmax)
    notes = []
    for start, end, pitch, amp, _bends in events:
        notes.append(Note(float(start), float(end), int(pitch), float(np.clip(0.35 + amp, 0.3, 1.0)),
                          float(np.clip(amp * 1.4, 0, 1))))
    return drop_harmonics(sorted(notes, key=lambda n: (n.start, -n.pitch)))


def drop_harmonics(notes: list[Note]) -> list[Note]:
    """Remove overtone ghosts: a weak, doubtful note that starts together with a much
    stronger note a harmonic interval below it. Real octave doublings are about as loud
    as the note below, so they survive."""
    def ghost(n: Note) -> bool:
        return n.confidence < 0.7 and any(
            n.pitch - m.pitch in (12, 19, 24) and abs(m.start - n.start) < 0.06
            and n.velocity < 0.85 * m.velocity for m in notes)
    return [n for n in notes if not ghost(n)]


def monophonic(y: np.ndarray, sr: int, fmin: float, fmax: float, min_len: float = 0.07) -> list[Note]:
    """pYIN f0 track segmented into notes; confidence is the mean voicing probability."""
    import librosa
    if y.size == 0 or np.max(np.abs(y)) < 1e-3:
        return []
    hop = 256
    frame = 4096 if fmin < 60 else 2048
    f0, voiced, prob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop, frame_length=frame)
    rms = librosa.feature.rms(y=y, hop_length=hop, frame_length=frame)[0]
    gate = max(1e-4, 0.08 * float(np.percentile(rms, 95)))
    n = min(len(f0), len(rms))
    midi = np.where(voiced[:n] & (rms[:n] > gate), np.round(librosa.hz_to_midi(np.nan_to_num(f0[:n], nan=1.0))), -1)
    onsets = set(librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, units="frames", delta=0.15).tolist())
    notes: list[Note] = []
    loud = float(np.percentile(rms, 95)) + 1e-9
    i = 0
    while i < n:
        if midi[i] < 0:
            i += 1
            continue
        j = i + 1
        while j < n and midi[j] == midi[i] and not (j in onsets and j - i > 8):
            j += 1
        start, end = i * hop / sr, j * hop / sr
        if end - start >= min_len:
            vel = float(np.clip(np.mean(rms[i:j]) / loud, 0.35, 1.0))
            notes.append(Note(start, end, int(midi[i]), vel, _confidence(prob[i:j])))
        i = j
    return notes


def _confidence(prob: np.ndarray) -> float:
    """Voicing probability of the note body; attack and release frames are always doubtful."""
    k = len(prob) // 4
    return float(np.clip(np.median(prob[k:len(prob) - k]), 0, 1))


def melody_from(notes: list[Note], low: int = 55, high: int = 96) -> tuple[list[Note], list[Note]]:
    """Split polyphonic notes into a continuous top melody and the remaining harmony."""
    groups: list[list[Note]] = []
    for n in sorted(notes, key=lambda n: n.start):
        if groups and n.start - groups[-1][0].start < 0.05:
            groups[-1].append(n)
        else:
            groups.append([n])
    melody, harmony, last = [], [], None
    for g in groups:
        cands = [n for n in g if low <= n.pitch <= high]
        best = None
        if cands:
            def score(n):
                jump = 0 if last is None else abs(n.pitch - last.pitch)
                return n.confidence * 2 + (n.pitch - 60) / 24 - max(0, jump - 5) / 16
            best = max(cands, key=score)
            sounding = melody and melody[-1].end > best.start + 0.08
            if sounding and best.pitch < melody[-1].pitch - 7:
                best = None          # accompaniment under a held melody note
        for n in g:
            if n is best:
                melody.append(n)
                last = n
            else:
                harmony.append(n)
    return melody, harmony
