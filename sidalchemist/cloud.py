"""Run the heavy models on the user's own private Hugging Face ZeroGPU Space.

The song is uploaded there, so this only happens when the cloud engine is chosen.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from .audio import decode, encode

SPACE_NAME = "sid-alchemist-engines"


class CloudError(RuntimeError):
    pass


def _connect():
    from gradio_client import Client
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise CloudError("Not signed in to Hugging Face. Run: /opt/sid-alchemist/venv/bin/hf auth login")
    api = HfApi(token=token)
    space = f"{api.whoami()['name']}/{SPACE_NAME}"
    try:
        info = api.space_info(space)
    except Exception as exc:
        raise CloudError(f"Your cloud Space {space} was not found.") from exc
    if not info.private:          # never upload somebody's music to a Space others can use
        raise CloudError(f"{space} is public. Make it private in its settings, then try again.")
    return Client(space, token=token, verbose=False, download_files=tempfile.mkdtemp())


def run(audio: np.ndarray, log=None, cancel=None) -> tuple[dict, np.ndarray | None]:
    """Returns (result dict, vocal stem or None)."""
    from gradio_client import handle_file

    client = _connect()
    with tempfile.TemporaryDirectory() as folder:
        upload = encode(audio, Path(folder) / "song.flac")
        if log:
            log("Uploading to your private Space and running the models there (it may queue first)")
        job = client.submit(handle_file(str(upload)), api_name="/transcribe")
        while not job.done():
            if cancel:
                try:
                    cancel()
                except BaseException:
                    job.cancel()
                    raise
            try:
                job.result(timeout=1)
            except TimeoutError:
                pass
        data, voice = job.result()
    result = json.loads(Path(data).read_text())
    vocals = None
    if voice:
        vocals = decode(voice)
        vocals = np.pad(vocals, ((0, 0), (0, max(0, audio.shape[1] - vocals.shape[1]))))[:, :audio.shape[1]]
    return result, vocals
