"""ctypes wrapper around the libresidfp shim."""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np

PAL_CLOCK = 985248.0
NTSC_CLOCK = 1022727.0

_lib = None


def _load():
    global _lib
    if _lib is None:
        path = os.environ.get("SIDALCHEMIST_LIB") or str(Path(__file__).parent / "native" / "libsidshim.so")
        if not Path(path).is_file():
            raise RuntimeError(f"SID engine not built: {path} (run scripts/build_native.sh)")
        lib = C.CDLL(path)
        lib.sid_create.restype = C.c_void_p
        lib.sid_create.argtypes = [C.c_int, C.c_double, C.c_double, C.c_double]
        lib.sid_destroy.argtypes = [C.c_void_p]
        lib.sid_write.argtypes = [C.c_void_p, C.c_int, C.c_int]
        lib.sid_read.argtypes = [C.c_void_p, C.c_int]
        lib.sid_clock.restype = C.c_long
        lib.sid_clock.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_long]
        lib.sid_render.restype = C.c_long
        lib.sid_render.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t,
                                   C.c_uint64, C.c_void_p, C.c_long]
        _lib = lib
    return _lib


class SID:
    """One emulated chip."""

    def __init__(self, model: int = 6581, rate: int = 44100, clock: float = PAL_CLOCK, curve: float = 0.5):
        if model not in (6581, 8580):
            raise ValueError("model must be 6581 or 8580")
        self.lib, self.clock_hz, self.rate = _load(), clock, rate
        self.h = self.lib.sid_create(model, clock, float(rate), curve)
        if not self.h:
            raise RuntimeError("could not initialise the SID emulation")

    def close(self):
        if self.h:
            self.lib.sid_destroy(self.h)
            self.h = None

    __del__ = close

    def write(self, reg: int, val: int):
        self.lib.sid_write(self.h, reg, val & 0xFF)

    def read(self, reg: int) -> int:
        return self.lib.sid_read(self.h, reg)

    def clock(self, cycles: int) -> np.ndarray:
        cap = int(cycles * self.rate / self.clock_hz) + 64
        out = np.empty(cap, np.int16)
        n = self.lib.sid_clock(self.h, cycles, out.ctypes.data, cap)
        if n < 0:
            raise RuntimeError("SID output buffer overflow")
        return out[:n]

    def render(self, cycles: np.ndarray, regs: np.ndarray, vals: np.ndarray, total_cycles: int) -> np.ndarray:
        cycles = np.ascontiguousarray(cycles, np.uint64)
        regs = np.ascontiguousarray(regs, np.uint8)
        vals = np.ascontiguousarray(vals, np.uint8)
        cap = int(total_cycles * self.rate / self.clock_hz) + 4096
        out = np.empty(cap, np.int16)
        n = self.lib.sid_render(self.h, cycles.ctypes.data, regs.ctypes.data, vals.ctypes.data,
                                len(cycles), int(total_cycles), out.ctypes.data, cap)
        if n < 0:
            raise RuntimeError("SID output buffer overflow")
        return out[:n]

    def render_exact(self, cycles, regs, vals, total_cycles: int) -> np.ndarray:
        """Render as float32 on an exact sample clock.

        libresidfp's resampler uses integer ratios, so it runs about 0.02 % off the
        requested rate: inaudible in pitch, but tens of milliseconds over a song."""
        import soxr
        x = self.render(cycles, regs, vals, total_cycles).astype(np.float32) / 32768.0
        want = int(round(total_cycles * self.rate / self.clock_hz))
        if abs(len(x) - want) > 1:
            x = soxr.resample(x, len(x), want, quality="HQ")
        return x
