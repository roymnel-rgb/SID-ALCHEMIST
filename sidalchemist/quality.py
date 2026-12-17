"""Objective checks on the rendered audio. They catch failures; they do not judge taste."""
from __future__ import annotations

import numpy as np

from .audio import SR


def check(remix: np.ndarray, original: np.ndarray | None) -> dict:
    import librosa
    mono = remix.mean(axis=0)
    report: dict = {
        "peak_dbfs": round(float(20 * np.log10(np.max(np.abs(remix)) + 1e-9)), 2),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(remix ** 2)) + 1e-9)), 2),
        "clipped_samples": int(np.sum(np.abs(remix) >= 0.999)),
    }
    issues = []
    if report["rms_dbfs"] < -45:
        issues.append("The render is nearly silent.")
    if report["clipped_samples"]:
        issues.append("The render clips.")
    if original is not None:
        a = librosa.resample(original.mean(axis=0), orig_sr=SR, target_sr=22050)
        b = librosa.resample(mono, orig_sr=SR, target_sr=22050)
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        ca = librosa.feature.chroma_cqt(y=a, sr=22050, hop_length=2048)
        cb = librosa.feature.chroma_cqt(y=b, sr=22050, hop_length=2048)
        num = (ca * cb).sum(axis=0)
        den = np.linalg.norm(ca, axis=0) * np.linalg.norm(cb, axis=0) + 1e-9
        loud = librosa.feature.rms(y=a, hop_length=2048)[0][:len(num)]
        mask = loud > 0.1 * loud.max()
        report["harmony_match"] = round(float(np.mean((num / den)[:len(mask)][mask])), 3) if mask.any() else 0.0
        oa = librosa.onset.onset_strength(y=a, sr=22050)
        ob = librosa.onset.onset_strength(y=b, sr=22050)
        m = min(len(oa), len(ob))
        if m > 10 and oa[:m].std() > 0 and ob[:m].std() > 0:
            report["rhythm_match"] = round(float(np.corrcoef(oa[:m], ob[:m])[0, 1]), 3)
        if report["harmony_match"] < 0.6:
            issues.append("Harmony differs noticeably from the original; review the transcription.")
        if report.get("rhythm_match", 1.0) < 0.2:
            issues.append("Rhythm follows the original poorly; check tempo and drums.")
    report["issues"] = issues
    return report
