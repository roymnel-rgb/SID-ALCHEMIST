"""Find a track in the user's own library by artist, title, duration and version."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

from ..audio import AUDIO_EXT
from ..paths import cache_dir

VERSIONS = {
    "extended": r"extended|12[\"”]|12 ?inch|club mix|maxi",
    "radio": r"radio (edit|mix|version)|single (edit|version)|7[\"”]|short (mix|version)",
    "live": r"\blive\b|in concert|unplugged",
    "remix": r"remix|rework|bootleg|\bdub\b| vs\.? ",
    "instrumental": r"instrumental|karaoke",
    "acoustic": r"acoustic",
    "remaster": r"remaster(ed)?",
    "demo": r"\bdemo\b",
}
EXACT = 0.82       # at or above this the match is used automatically


@dataclass
class Info:
    title: str
    artist: str = ""
    duration: float = 0.0
    versions: tuple = ()
    path: str = ""


def versions_of(text: str) -> tuple:
    # Version markers live in brackets or after a dash, so "Live and Let Die" is not a live take.
    extra = " ".join(re.findall(r"[\(\[]([^\)\]]*)[\)\]]", text) + re.split(r"\s[-–]\s", text)[1:]).lower()
    return tuple(sorted(k for k, pat in VERSIONS.items() if re.search(pat, extra)))


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[\(\[].*?[\)\]]", " ", t)
    t = re.sub(r"\s-\s.*(remaster|version|edit|mix|live).*$", " ", t)
    t = re.sub(r"\b(feat|ft|featuring)\b.*$", " ", t)
    t = re.sub(r"[^a-z0-9]+", " ", t.replace("&", " and "))
    return t.strip()


def from_query(text: str, duration: float = 0.0) -> Info:
    parts = re.split(r"\s+[-–—]\s+", text.strip(), maxsplit=1)
    artist, title = parts if len(parts) == 2 else ("", parts[0])
    if re.fullmatch(r"(?i).*(remaster|radio edit|extended|live).*", title) and artist:
        artist, title = "", text.strip()      # "Title - Remastered 2011", not "Artist - Title"
    return Info(title, artist, duration, versions_of(text))


def score(want: Info, have: Info) -> float:
    sim = lambda a, b: SequenceMatcher(None, a, b).ratio()
    t = sim(normalise(want.title), normalise(have.title))
    total, weight = t * 0.6, 0.6
    if want.artist:
        total += sim(normalise(want.artist), normalise(have.artist)) * 0.3 if have.artist else 0.1
        weight += 0.3
    if want.duration and have.duration:
        total += max(0.0, 1 - abs(want.duration - have.duration) / 30) * 0.25
        weight += 0.25
    s = total / weight
    # A different recording is not a match; a remaster of the same recording nearly is.
    diff = set(want.versions) ^ set(have.versions)
    s -= 0.04 if "remaster" in diff else 0
    s -= 0.25 * len(diff - {"remaster"})
    if t < 0.6:
        s = min(s, 0.4)
    return max(0.0, min(1.0, s))


def probe(path: Path) -> Info:
    title, artist, duration = path.stem, "", 0.0
    if shutil.which("ffprobe"):
        out = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries",
                              "format=duration:format_tags=title,artist", "-of", "json", str(path)],
                             capture_output=True, text=True)
        try:
            fmt = json.loads(out.stdout).get("format", {})
            duration = float(fmt.get("duration", 0))
            tags = {k.lower(): v for k, v in fmt.get("tags", {}).items()}
            title, artist = tags.get("title", title), tags.get("artist", "")
        except ValueError:
            pass
    if not artist:
        guess = from_query(re.sub(r"^\d+[\s._-]+", "", path.stem))
        artist = guess.artist
        title = guess.title if title == path.stem else title
    return Info(title, artist, duration, versions_of(f"{title} - {path.stem}" if title != path.stem else path.stem),
                str(path))


def index(folders: list[str]) -> list[Info]:
    cache_file = cache_dir() / "library.json"
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    out, fresh = [], {}
    for folder in folders:
        for p in sorted(Path(folder).expanduser().rglob("*")):
            if p.suffix.lower() not in AUDIO_EXT or not p.is_file():
                continue
            key = f"{p}|{p.stat().st_mtime_ns}"
            info = Info(**{**cache[key], "versions": tuple(cache[key]["versions"])}) if key in cache else probe(p)
            fresh[key] = asdict(info)
            out.append(info)
    cache_file.write_text(json.dumps(fresh))
    return out


def best_matches(want: Info, library: list[Info], limit: int = 5) -> list[tuple[float, Info]]:
    ranked = sorted(((score(want, h), h) for h in library), key=lambda x: -x[0])
    return [r for r in ranked[:limit] if r[0] > 0.45]
