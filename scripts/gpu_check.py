"""Run every optional engine on the synthetic test songs and report accuracy and speed.

For a machine with the engines installed:  python scripts/gpu_check.py
"""
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

root = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(root), str(root / "tests")]
import benchmark  # noqa: E402
import synth  # noqa: E402

from sidalchemist import engines  # noqa: E402
from sidalchemist.pipeline import Options, analyse, export, render  # noqa: E402

out = Path("/tmp/gpu_check")
out.mkdir(exist_ok=True)


def step(name, fn):
    t = time.time()
    try:
        result = fn()
        print(f"OK   {name} {time.time() - t:.1f}s", flush=True)
        return result
    except Exception:
        print(f"FAIL {name}\n{traceback.format_exc()[-1500:]}", flush=True)


audio, stems, truth = synth.render(bars=16)
sf.write(out / "song.wav", audio.T, synth.SR)
print("installed:", engines.available())

sheet = step("sheetsage2", lambda: engines.lead_sheet(audio, log=print))
if sheet:
    notes = sheet.instrumental + sheet.vocal
    print("  vocal/instrumental notes", len(sheet.vocal), len(sheet.instrumental), "key", sheet.key,
          "beats", len(sheet.beats), "sections", [(round(s.start, 1), s.label) for s in sheet.sections])
    print("  melody P/R/F1", [round(x, 2) for x in benchmark.note_scores(sorted(notes, key=lambda n: n.start),
                                                                        truth["melody"])])
    print("  chords", [(round(c.start, 1), c.root, c.quality) for c in sheet.chords[:8]])

parts = step("muscriptor", lambda: engines.instrument_parts(audio, log=print))
if parts:
    print("  voice/bass/other/drums", len(parts.voice), len(parts.bass), len(parts.other), len(parts.drums))
    if parts.bass:
        print("  bass P/R/F1", [round(x, 2) for x in benchmark.note_scores(parts.bass, truth["bass"])])

vocals = step("roformer", lambda: engines.separate_vocals(audio, log=print))
if vocals is not None:
    print("  vocal stem level on an instrumental song (should be near 0):",
          round(float(np.sqrt(np.mean(vocals ** 2)) / np.sqrt(np.mean(audio ** 2))), 3))


def whole():
    options = Options(engine="best")
    project = render(analyse(out / "song.wav", options), options)
    export(project, out / "remix.mp3")
    print("  report", json.dumps(project.report)[:400])
    print("  warnings", project.score.warnings)


step("full pipeline", whole)
