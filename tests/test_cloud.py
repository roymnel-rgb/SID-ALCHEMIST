import numpy as np
import pytest

from sidalchemist import cloud, engines
from sidalchemist.model import Hit, Note
from sidalchemist.pipeline import Reporter, _run_cloud



def test_parts_survive_the_trip():
    parts = engines.Parts(bass=[Note(0.0, 0.5, 40, 0.8, 1.0)], drums=[Hit(0.25, "kick", 0.8)])
    assert engines.parts_from_dict(engines.parts_to_dict(parts)) == parts


def test_cloud_failure_falls_back(monkeypatch):
    def fail(*a, **k):
        raise cloud.CloudError("You have exceeded your GPU quota")
    monkeypatch.setattr(cloud, "run", fail)
    warnings = []
    assert _run_cloud(np.zeros((2, 100)), Reporter(), warnings) == (None, None, None)
    assert "quota" in warnings[0] and "could not run" in warnings[0]


def test_cloud_partial_result(monkeypatch):
    parts = engines.parts_to_dict(engines.Parts(voice=[Note(0.0, 0.5, 60, 0.8, 1.0)]))
    monkeypatch.setattr(cloud, "run", lambda *a, **k: (
        {"labs": None, "parts": parts, "errors": {"sheetsage": "boom"}}, None))
    warnings = []
    sheet, got, vocals = _run_cloud(np.zeros((2, 100)), Reporter(), warnings)
    assert sheet is None and vocals is None and got.voice[0].pitch == 60 and "sheetsage" in warnings[0]


def test_public_space_is_refused(monkeypatch):
    import huggingface_hub

    class Api:
        def __init__(self, **k): pass
        def whoami(self): return {"name": "someone"}
        def space_info(self, repo): return type("I", (), {"private": False})()
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "t")
    with pytest.raises(cloud.CloudError, match="public"):
        cloud._connect()


