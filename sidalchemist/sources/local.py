from pathlib import Path

from ..audio import AUDIO_EXT
from .base import SourceAdapter, SourceError, Track, register

SUPPORTED = AUDIO_EXT | {".mid", ".midi"}


@register
class LocalAdapter(SourceAdapter):
    name = "Local files"

    def matches(self, text):
        return "://" not in text and not text.startswith("spotify:") and Path(text).expanduser().exists()

    def fetch(self, text, ctx):
        p = Path(text).expanduser().resolve()
        files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
        tracks = [Track(f, f.stem, "local") for f in files if f.suffix.lower() in SUPPORTED]
        if not tracks:
            raise SourceError(f"No supported audio or MIDI files in {p}")
        return tracks
