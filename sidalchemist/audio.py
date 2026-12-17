"""Decoding and encoding through FFmpeg."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

SR = 44100
AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".aif", ".wma"}


class AudioError(RuntimeError):
    pass


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise AudioError("FFmpeg is not installed (sudo apt install ffmpeg).")
    return exe


def decode(path: str | Path, sr: int = SR) -> np.ndarray:
    """Decode any supported file to float32 stereo, shape (2, n)."""
    path = Path(path).resolve()
    if not path.is_file():
        raise AudioError(f"No such file: {path}")
    proc = subprocess.run(
        [ffmpeg(), "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
         "-i", str(path), "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True)
    if proc.returncode or not proc.stdout:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()
        raise AudioError(f"Could not decode {path.name} (protected or unsupported file). "
                         + (msg[-1] if msg else ""))
    return np.frombuffer(proc.stdout, np.float32).reshape(-1, 2).T.copy()


def encode(audio: np.ndarray, path: str | Path, sr: int = SR, title: str | None = None) -> Path:
    """Write float audio (2, n) as MP3 320k, 24-bit WAV or FLAC, chosen by extension."""
    path = Path(path).resolve()
    codec = {".mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
             ".wav": ["-c:a", "pcm_s24le"],
             ".flac": ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]}.get(path.suffix.lower())
    if codec is None:
        raise AudioError(f"Unsupported export format: {path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(np.clip(audio, -1.0, 1.0).T, dtype=np.float32).tobytes()
    meta = ["-metadata", f"title={title}"] if title else []
    part = path.with_name(path.stem + ".part" + path.suffix)
    proc = subprocess.run(
        [ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
         *codec, *meta, str(part)], input=data, capture_output=True)
    if proc.returncode:
        part.unlink(missing_ok=True)
        raise AudioError(proc.stderr.decode(errors="replace").strip())
    part.replace(path)
    return path
