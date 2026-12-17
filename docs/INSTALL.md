# Installation

## Requirements
* Zorin OS 18.x or Ubuntu 24.04, x86-64 (CPU with x86-64-v2, i.e. any Core i-series).
* Internet during installation: Python components come from PyPI.
* Disk: about 1.5 GB for the app; roughly 6-8 GB more with NVIDIA (CUDA) PyTorch.
* First AI separation also downloads the Demucs weights from huggingface.co into `~/.cache`.

## Install
    sudo apt install ./sid-alchemist_0.4.1_amd64.deb

Use a terminal rather than double-clicking: the download step takes several minutes and the
terminal shows progress.

To skip AI separation (small, fast install):

    sudo SID_ALCHEMIST_NO_AI=1 apt install ./sid-alchemist_0.4.1_amd64.deb

## NVIDIA
The CUDA build of PyTorch 2.15 targets CUDA 13, which needs a recent driver (580 series or
newer). Check with `nvidia-smi`. With an older driver, or none, separation runs on the CPU.
Check what the app sees with `sid-alchemist-cli --hardware`. With 2 GB of VRAM it uses short
segments and falls back to the CPU if the GPU runs out of memory.

## Repair and update
    sudo sid-alchemist-setup                     # rebuild the environment
    sudo sid-alchemist-setup ai                  # add AI separation later
    sudo sid-alchemist-setup update-downloader   # when YouTube links stop working

## Remove
    sudo apt remove sid-alchemist
Your music, projects and `~/.local/share/sid-alchemist` queue are left alone.

## Reproducibility
`requirements.txt`, `requirements-ai.txt` and `requirements-nodeps.txt` pin every Python
package (compiled for Python 3.12 from the `.in` files with `uv pip compile`). Hashes are not
pinned. The SID engine source is vendored in `third_party/` at the commit in `UPSTREAM_COMMIT`.

## Higher-accuracy engines
Installed with the package (or `sudo sid-alchemist-setup best`). Models download on the first
import, several GB in total, into `~/.cache/huggingface`. SheetSage2 and MuScriptor weights are
for non-commercial use (CC BY-NC 4.0).

MuScriptor needs one manual step, as yourself (not with sudo):
1. Accept the licence at https://huggingface.co/MuScriptor/muscriptor-medium
   (and `muscriptor-small`, used when no suitable GPU is found).
2. Run `/opt/sid-alchemist/venv/bin/hf auth login` with a read-only token.

Without this, bass and drums come from the built-in methods and a warning says so.
The GPU is used only if PyTorch 2.15 supports your NVIDIA driver (about 580 or newer);
otherwise everything runs on the CPU, much more slowly.
