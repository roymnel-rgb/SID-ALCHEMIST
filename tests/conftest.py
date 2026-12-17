import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    for var in ("XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var))


@pytest.fixture(scope="session")
def song(tmp_path_factory):
    import soundfile as sf
    import synth
    audio, stems, truth = synth.render(bars=8)
    path = tmp_path_factory.mktemp("audio") / "test song.wav"
    sf.write(path, audio.T, synth.SR)
    return path, truth


@pytest.fixture(scope="session")
def analysed(song):
    from sidalchemist.pipeline import Options, analyse
    return analyse(song[0], Options(separation="hpss"))
