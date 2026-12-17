"""Detect CPU, memory and NVIDIA GPU, and pick a safe processing device."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class Hardware:
    cpu: str = "unknown"
    cores: int = 1
    ram_gb: float = 0.0
    ram_free_gb: float = 0.0
    gpu: str = ""
    vram_gb: float = 0.0
    vram_free_gb: float = 0.0
    cuda: bool = False
    torch: bool = False

    def device(self) -> tuple[str, float | None, str]:
        """(device, demucs segment seconds, explanation)"""
        if not self.torch:
            return "none", None, "PyTorch is not installed; AI separation is unavailable."
        if self.cuda and self.vram_free_gb >= 5.5:
            return "cuda", None, f"GPU: {self.gpu}"
        if self.cuda and self.vram_free_gb >= 1.6:
            return "cuda", 7.0 if self.vram_free_gb >= 3 else 4.0, f"GPU in low-memory mode: {self.gpu}"
        why = "CUDA not available" if not self.cuda else "not enough free VRAM"
        return "cpu", 7.0 if self.ram_free_gb < 6 else None, f"CPU ({why})"

    def summary(self) -> str:
        gpu = f"{self.gpu}, {self.vram_gb:.1f} GB VRAM" if self.gpu else "no NVIDIA GPU detected"
        return (f"{self.cpu} · {self.cores} threads · {self.ram_gb:.1f} GB RAM · {gpu} · "
                f"CUDA {'ready' if self.cuda else 'unavailable'}")


def detect() -> Hardware:
    hw = Hardware(cores=os.cpu_count() or 1)
    try:
        with open("/proc/cpuinfo") as f:
            hw.cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
        with open("/proc/meminfo") as f:
            mem = {line.split(":")[0]: int(line.split()[1]) for line in f}
        hw.ram_gb, hw.ram_free_gb = mem["MemTotal"] / 1048576, mem["MemAvailable"] / 1048576
    except (OSError, StopIteration, KeyError):
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
            name, total, free = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
            hw.gpu, hw.vram_gb, hw.vram_free_gb = name, float(total) / 1024, float(free) / 1024
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
    try:
        import torch
        hw.torch = True
        hw.cuda = bool(torch.cuda.is_available())
    except Exception:
        pass
    return hw
