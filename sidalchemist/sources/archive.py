"""Internet Archive items, through the public metadata API."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from ..paths import cache_dir
from .base import NeedsAuthorization, SourceAdapter, SourceError, Track, host_in, register

FORMATS = (".flac", ".wav", ".mp3", ".ogg", ".opus", ".m4a")
MAX_BYTES = 600 * 1024 * 1024
UA = {"User-Agent": "SIDAlchemist/0.1 (desktop music tool)"}


def parse(url: str) -> tuple[str, str | None]:
    m = re.match(r"^/(?:details|download|embed)/([A-Za-z0-9._-]+)(?:/(.+))?$", urllib.parse.urlsplit(url).path)
    if not m or m.group(1).startswith("."):
        raise SourceError("Use an archive.org/details/... link.")
    return m.group(1), urllib.parse.unquote(m.group(2)) if m.group(2) else None


def choose(files: list[dict], wanted: str | None) -> list[dict]:
    """One file per recording, best format first; never private files."""
    ok = [f for f in files if str(f.get("private", "")).lower() != "true"
          and Path(f.get("name", "")).suffix.lower() in FORMATS]
    if wanted:
        return [f for f in ok if f["name"] == wanted]
    best: dict[str, dict] = {}
    rank = lambda f: FORMATS.index(Path(f["name"]).suffix.lower())
    for f in ok:
        key = Path(f.get("original") or f["name"]).with_suffix("").as_posix()
        if key not in best or rank(f) < rank(best[key]):
            best[key] = f
    return sorted(best.values(), key=lambda f: f["name"])


@register
class ArchiveAdapter(SourceAdapter):
    name = "Internet Archive"

    def matches(self, text):
        return host_in(text, "archive.org")

    def fetch(self, text, ctx):
        ident, wanted = parse(text)
        with urllib.request.urlopen(urllib.request.Request(
                f"https://archive.org/metadata/{ident}", headers=UA), timeout=30) as r:
            meta = json.load(r)
        md = meta.get("metadata") or {}
        if not meta.get("files"):
            raise SourceError("That Internet Archive item does not exist or has no files.")
        if str(md.get("access-restricted-item", "")).lower() == "true":
            raise SourceError("That item is access-restricted (lending only) and will not be downloaded.")
        licence = md.get("licenseurl") or ""
        if not licence and not ctx.authorized:
            raise NeedsAuthorization("The item states no open licence. Confirm you are permitted to use it.")
        files = choose(meta["files"], wanted)[:50]
        if not files:
            raise SourceError("No downloadable audio in that item.")
        dest = cache_dir() / "downloads" / ident
        tracks = []
        for f in files:
            out = dest / Path(f["name"]).name
            if not out.is_file():
                self._download(ident, f["name"], out, ctx)
            tracks.append(Track(out, f.get("title") or out.stem, text, licence))
        return tracks

    def _download(self, ident, name, out: Path, ctx):
        url = f"https://archive.org/download/{ident}/{urllib.parse.quote(name)}"
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(part, "wb") as fh:
            size = 0
            while chunk := r.read(1 << 18):
                if ctx.reporter:
                    ctx.reporter.check()
                size += len(chunk)
                if size > MAX_BYTES:
                    raise SourceError("File is too large.")
                fh.write(chunk)
        part.replace(out)
