"""Per-user directories (XDG)."""
import os
from pathlib import Path


def _xdg(var: str, default: str) -> Path:
    p = Path(os.environ.get(var) or Path.home() / default) / "sid-alchemist"
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share")


def cache_dir() -> Path:
    return _xdg("XDG_CACHE_HOME", ".cache")


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config")
