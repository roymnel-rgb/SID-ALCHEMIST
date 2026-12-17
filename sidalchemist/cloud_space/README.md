---
title: SID Alchemist engines
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
python_version: "3.12"
startup_duration_timeout: 30m
---
Private helper for the SID Alchemist desktop app. Keep it private.

It needs a secret named `HF_TOKEN` (read access) so it can fetch the gated MuScriptor model,
and the hardware setting "ZeroGPU".

Models: SheetSage2 and MuScriptor are CC BY-NC 4.0 (non-commercial); Mel-Band RoFormer is MIT.
