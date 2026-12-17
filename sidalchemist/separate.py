"""Stem separation: Demucs (htdemucs) with GPU→CPU fallback, or plain HPSS."""
from __future__ import annotations

import numpy as np

from .audio import SR
from .hardware import detect


class SeparationError(RuntimeError):
    pass


def demucs_available() -> bool:
    try:
        import demucs.apply  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def separate_demucs(audio: np.ndarray, model_name: str = "htdemucs", progress=None, cancel=None,
                    log=None) -> dict[str, np.ndarray]:
    """Returns drums, bass, other, vocals at 44.1 kHz stereo."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    try:
        model = get_model(model_name)
    except BaseException as exc:          # demucs raises SystemExit on some failures
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise SeparationError("Could not load the Demucs model. The first run downloads it from "
                              f"huggingface.co, so check the connection. ({exc})") from exc
    model.eval()
    hw = detect()
    device, segment, why = hw.device()
    if log:
        log(f"Separating stems on {why}")
    wav = torch.from_numpy(np.ascontiguousarray(audio)).float()
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    x = ((wav - mean) / std)[None]
    total = audio.shape[1]

    def callback(info):
        if cancel:
            cancel()
        if progress and info.get("state") == "end":
            progress(min(1.0, info.get("segment_offset", 0) / max(1, total)))

    max_segment = float(getattr(model, "max_allowed_segment", 7.8))
    if segment:
        segment = min(segment, max_segment)

    def run(dev, seg):
        with torch.no_grad():
            return apply_model(model, x, device=dev, segment=seg, split=True, overlap=0.25,
                               shifts=0, callback=callback)[0]

    try:
        out = run(device, segment)
    except RuntimeError as exc:
        if device != "cuda" or "memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        if log:
            log("GPU ran out of memory; falling back to the CPU.")
        out = run("cpu", None)
    out = out.cpu() * std + mean
    stems = {name: out[i].numpy().astype(np.float32) for i, name in enumerate(model.sources)}
    if device == "cuda":
        torch.cuda.empty_cache()
    return stems


def separate_hpss(audio: np.ndarray) -> dict[str, np.ndarray]:
    """Harmonic/percussive split. Not source separation: vocals stay in the harmonic part."""
    import librosa
    harm, perc = librosa.effects.hpss(audio, margin=(1.0, 2.0))
    return {"harmonic": harm.astype(np.float32), "drums": perc.astype(np.float32)}


__all__ = ["separate_demucs", "separate_hpss", "demucs_available", "SeparationError", "SR"]
