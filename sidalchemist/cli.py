"""Command line front end."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .arrange import MODES
from .hardware import detect
from .instruments import PRESETS
from .pipeline import Options, Reporter, convert


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("sid-alchemist-cli", description="Turn music into SID arrangements.")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--hardware", action="store_true", help="show detected hardware and exit")
    ap.add_argument("--check", action="store_true", help="test that the AI engines load and are accessible")
    ap.add_argument("source", nargs="?", help="audio file, MIDI file, or supported link")
    ap.add_argument("-o", "--output", action="append", default=[], help="output file (.mp3 .wav .flac .mid)")
    ap.add_argument("--mode", choices=MODES, default="dual")
    ap.add_argument("--preset", choices=PRESETS)
    ap.add_argument("--model", type=int, choices=(6581, 8580))
    ap.add_argument("--separation", choices=("auto", "demucs", "hpss"), default="auto")
    ap.add_argument("--vocals", choices=("lead", "remove"), default="lead")
    ap.add_argument("--flat", action="store_true", help="same arrangement throughout (ignore song sections)")
    ap.add_argument("--smooth", action="store_true", help="remove pitch bends, vibrato and glides")
    ap.add_argument("--quantize", choices=("off", "1/8", "1/8 triplets", "1/16"), default="off")
    ap.add_argument("--bpm", type=float, help="tempo of the quantize grid, if the detected one is wrong")
    ap.add_argument("--engine", choices=("auto", "best", "cloud", "basic"), default="auto",
                    help="best = require SheetSage2 and MuScriptor; cloud = run on your private Hugging Face Space; basic = built-in methods only")
    ap.add_argument("--drums", choices=("sid", "original", "none"), default="sid")
    ap.add_argument("--replace-vocals-only", action="store_true")
    ap.add_argument("--project", help="also save the editable project (.sidproj)")
    ap.add_argument("--i-am-authorized", action="store_true",
                    help="confirm you may download the linked audio")
    ap.add_argument("--library", action="append", default=[], help="music folder for Spotify matching")
    ap.add_argument("--batch", metavar="OUTDIR", help="queue the source (file, folder or link) into OUTDIR")
    a = ap.parse_args(argv)
    if a.hardware:
        hw = detect()
        print(hw.summary())
        print("Processing device:", hw.device()[2])
        return 0
    if a.check:
        from .engines import diagnose
        results = diagnose()
        for name, problem in results:
            print(f"{'FAIL' if problem else 'ok  '} {name}" + (f": {problem}" if problem else ""))
        return 1 if any(problem for _, problem in results) else 0
    if not a.source:
        ap.error("a source is required")

    opts = Options(mode=a.mode, preset=a.preset, model=a.model, separation=a.separation, vocals=a.vocals,
                   drums=a.drums, replace_vocals_only=a.replace_vocals_only,
                   dynamics=not a.flat,
                   smooth=a.smooth, engine=a.engine, quantize=a.quantize, bpm=a.bpm)
    rep = Reporter(on_progress=lambda f, s: print(f"[{f * 100:5.1f}%] {s}", file=sys.stderr),
                   on_log=lambda m: print(m, file=sys.stderr))
    try:
        if a.batch:
            from dataclasses import asdict
            from .jobs import Job, Queue
            queue = Queue()
            queue.add(Job(a.source, str(Path(a.batch).resolve()), asdict(opts),
                          authorized=a.i_am_authorized, library=a.library))
            queue.run(lambda j: print(f"{j.status:9} {j.progress * 100:5.1f}% {j.source} {j.error}", file=sys.stderr))
            return 1 if any(j.status == "failed" for j in queue.jobs) else 0
        source = a.source
        if source.startswith(("http://", "https://", "spotify:")):
            from .sources import Context, fetch
            source = str(fetch(source, Context(a.i_am_authorized, a.library, rep))[0].path)
        outputs = a.output or [Path(source).stem + " (SID).mp3"]
        project = convert(source, outputs, opts, rep)
        if a.project:
            project.save(a.project, opts)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    s = project.score
    print(f"{s.title}: {s.tempo:.1f} BPM, {s.key}, preset {project.arrangement.preset.name}")
    print(json.dumps(project.report, indent=2))
    for o in outputs:
        print("wrote", Path(o).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
