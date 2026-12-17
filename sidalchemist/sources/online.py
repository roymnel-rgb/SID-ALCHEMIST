"""YouTube, YouTube Music, SoundCloud and Bandcamp through yt-dlp.

yt-dlp is used without cookies, logins or DRM workarounds. Downloading requires the
user to confirm they have the right to do so."""
from __future__ import annotations

import shutil
from pathlib import Path

from ..paths import cache_dir
from .base import NeedsAuthorization, SourceAdapter, SourceError, Track, host_in, register

DOMAINS = ("youtube.com", "youtu.be", "soundcloud.com", "bandcamp.com")
MAX_ITEMS = 50


@register
class OnlineAdapter(SourceAdapter):
    name = "YouTube / SoundCloud / Bandcamp"

    def matches(self, text):
        return host_in(text, *DOMAINS)

    def options(self, dest: Path, ctx) -> dict:
        rep = ctx.reporter

        def hook(d):
            if rep:
                rep.check()
                total = d.get("total_bytes") or d.get("total_bytes_estimate")
                if total and d.get("status") == "downloading":
                    rep(0.02 * d.get("downloaded_bytes", 0) / total, "Downloading")

        opts = {"format": "bestaudio/best", "outtmpl": str(dest / "%(title).150B [%(id)s].%(ext)s"),
                "noplaylist": True, "playlistend": MAX_ITEMS, "quiet": True, "no_warnings": True,
                "progress_hooks": [hook], "max_filesize": 600 * 1024 * 1024, "restrictfilenames": False}
        runtimes = {n: {} for n in ("deno", "node") if shutil.which(n)}
        if runtimes:
            opts["js_runtimes"] = runtimes
        return opts

    def fetch(self, text, ctx):
        if not ctx.authorized:
            raise NeedsAuthorization("Confirm that you own this audio or are permitted to download it.")
        import yt_dlp
        dest = cache_dir() / "downloads"
        dest.mkdir(exist_ok=True)
        try:
            with yt_dlp.YoutubeDL(self.options(dest, ctx)) as ydl:
                info = ydl.extract_info(text, download=True)
                entries = info.get("entries") if info.get("_type") == "playlist" else [info]
                tracks = []
                for e in filter(None, entries):
                    path = next((d.get("filepath") for d in e.get("requested_downloads", [])), None)
                    if path and Path(path).is_file():
                        tracks.append(Track(Path(path), e.get("title") or Path(path).stem, text,
                                            e.get("license") or ""))
        except yt_dlp.utils.DownloadError as exc:
            msg = str(exc).replace("ERROR: ", "")
            if "DRM" in msg:
                raise SourceError("This track is DRM-protected and will not be downloaded.") from exc
            raise RuntimeError(f"Download failed: {msg}") from exc
        if not tracks:
            raise SourceError("Nothing downloadable was found at that link.")
        return tracks
