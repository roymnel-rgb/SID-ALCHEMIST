"""Private Hugging Face ZeroGPU Space that runs SID Alchemist's three heavy models.

It holds no logic of its own: the engine code is the same file the desktop app uses.
"""
import spaces  # must be imported before torch

import io
import json
import os
import tempfile

import gradio as gr
import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download

from sidalchemist import engines
from sidalchemist.audio import SR, decode

# Download outside GPU time, so the daily quota is spent on the models only.
PREFETCH = [(engines.ROFORMER_REPO, [engines.ROFORMER_FILE]), (engines.SHEETSAGE_REPO, None),
            (f"MuScriptor/muscriptor-{engines.MUSCRIPTOR_SIZE}", None), ("m-a-p/MERT-v2-FullSong", None)]
SETUP = []
for repo, files in PREFETCH:
    try:
        snapshot_download(repo, allow_patterns=files)
    except Exception as exc:
        SETUP.append(f"{repo}: {str(exc).splitlines()[0][:200]}")


@spaces.GPU(duration=int(os.environ.get("GPU_SECONDS", "120")))
def run_models(audio):
    """Each model may fail on its own; the app falls back for whichever is missing."""
    out, errors, vocals = {}, {}, None

    def attempt(name, fn):
        try:
            return fn()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"

    captured = {}
    parse = engines.parse_lead_sheet
    engines.parse_lead_sheet = lambda labs: captured.setdefault("labs", labs) and parse(labs)
    try:
        attempt("sheetsage", lambda: engines.lead_sheet(audio))
    finally:
        engines.parse_lead_sheet = parse
    out["labs"] = captured.get("labs")
    parts = attempt("muscriptor", lambda: engines.instrument_parts(audio))
    out["parts"] = engines.parts_to_dict(parts) if parts else None
    vocals = attempt("roformer", lambda: engines.separate_vocals(audio))
    out["errors"] = errors
    return out, vocals


def transcribe(path):
    result, vocals = run_models(decode(path))
    result["errors"].update({"setup": "; ".join(SETUP)} if SETUP else {})
    folder = tempfile.mkdtemp()
    data = os.path.join(folder, "result.json")
    with open(data, "w") as f:
        json.dump(result, f)
    voice = None
    if vocals is not None:
        voice = os.path.join(folder, "vocals.flac")
        sf.write(voice, np.clip(vocals.T, -1, 1), SR, subtype="PCM_16")
    return data, voice


demo = gr.Interface(transcribe, gr.File(type="filepath"), [gr.File(), gr.File()], api_name="transcribe",
                    title="SID Alchemist engines", flagging_mode="never")
demo.queue().launch()
