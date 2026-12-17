"""Source adapters. To support a new provider, subclass SourceAdapter and @register it.
Nothing in the SID engine knows where audio came from."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


class SourceError(RuntimeError):
    """A permanent problem with a source; retrying will not help."""


class NeedsAuthorization(SourceError):
    pass


@dataclass
class Track:
    path: Path
    title: str
    origin: str
    licence: str = ""


@dataclass
class Context:
    authorized: bool = False               # the user confirmed they may download this
    library: list[str] | None = None       # folders used to match identification-only links
    reporter: object = None


class SourceAdapter:
    name = "base"

    def matches(self, text: str) -> bool:
        raise NotImplementedError

    def fetch(self, text: str, ctx: Context) -> list[Track]:
        raise NotImplementedError


ADAPTERS: list[SourceAdapter] = []


def register(cls):
    ADAPTERS.append(cls())
    return cls


def host_of(url: str) -> str:
    parts = urlsplit(url.strip())
    return (parts.hostname or "").lower() if parts.scheme in ("http", "https") else ""


def host_in(url: str, *domains: str) -> bool:
    h = host_of(url)
    return any(h == d or h.endswith("." + d) for d in domains)


def adapter_for(text: str) -> SourceAdapter:
    for a in ADAPTERS:
        if a.matches(text.strip()):
            return a
    raise SourceError("Unsupported input. Use a file or folder, or a YouTube, YouTube Music, SoundCloud, "
                      "Bandcamp, Internet Archive or Spotify track link.")


def fetch(text: str, ctx: Context | None = None) -> list[Track]:
    return adapter_for(text).fetch(text.strip(), ctx or Context())
