"""Spotify links are identification only: nothing is ever downloaded from Spotify.

The public oEmbed endpoint gives the track title. It does not give the artist or
duration, so matches are only automatic when the title is unambiguous; otherwise the
user chooses, or types "Artist - Title" to match precisely."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from . import matching
from .base import SourceAdapter, SourceError, Track, host_of, register


class AmbiguousMatch(SourceError):
    def __init__(self, message, candidates):
        super().__init__(message)
        self.candidates = candidates          # [(score, Info)]


def track_id(text: str) -> str | None:
    if m := re.fullmatch(r"spotify:track:([A-Za-z0-9]{22})", text):
        return m.group(1)
    if host_of(text) == "open.spotify.com":
        if m := re.search(r"/track/([A-Za-z0-9]{22})(?:/|$)", urllib.parse.urlsplit(text).path):
            return m.group(1)
    return None


def lookup_title(tid: str) -> str:
    url = "https://open.spotify.com/oembed?url=" + urllib.parse.quote(f"https://open.spotify.com/track/{tid}", "")
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r)["title"]


@register
class SpotifyAdapter(SourceAdapter):
    name = "Spotify (identify and match only)"

    def matches(self, text):
        return text.startswith("spotify:") or host_of(text) == "open.spotify.com"

    def fetch(self, text, ctx):
        tid = track_id(text)
        if not tid:
            raise SourceError("Only Spotify track links are supported.")
        title = lookup_title(tid)
        if not ctx.library:
            raise SourceError(f"Identified “{title}”. Add your music folder so it can be matched "
                              "to a file you already have.")
        found = matching.best_matches(matching.from_query(title), matching.index(ctx.library))
        good = [f for f in found if f[0] >= matching.EXACT]
        if len(good) == 1:
            info = good[0][1]
            return [Track(Path(info.path), info.title, f"matched from Spotify: {title}")]
        if not found:
            raise SourceError(f"“{title}” is not in your library. Import a copy you are permitted to use.")
        raise AmbiguousMatch(f"Choose which local file is “{title}”.", found)
