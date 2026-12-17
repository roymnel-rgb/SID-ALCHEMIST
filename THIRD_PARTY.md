# Third-party components

Checked December 2026.

| Component | Use | Licence | Shipped how |
|---|---|---|---|
| libresidfp 1.3.0 | SID 6581/8580 emulation | GPL-2.0-or-later | source vendored, compiled into the package |
| Basic Pitch 0.4.0 (ONNX model) | polyphonic transcription | Apache-2.0 | pip at install |
| Demucs 4.1.0 | stem separation | code MIT; **model weights: licence unclear per upstream** | pip at install; weights downloaded on first use |
| PyTorch | runs Demucs | BSD-3-Clause (+ NVIDIA CUDA runtime terms) | pip at install |
| librosa | analysis, pYIN | ISC | pip |
| pedalboard | mastering effects | GPL-3.0 | pip |
| PySide6 / Qt 6 | interface | LGPL-3.0 | pip |
| yt-dlp, yt-dlp-ejs, Deno | authorised downloads | Unlicense, Unlicense, MIT | pip |
| FFmpeg | decode and encode | LGPL/GPL (distribution package) | apt |
| pretty_midi, mido, pyloudnorm, soundfile | MIDI, loudness, WAV | MIT / MIT / MIT / BSD | pip |

SID Alchemist itself is GPL-3.0-or-later (compatible with all of the above).

## Considered and not used
* **BS-RoFormer**: higher vocal quality, but community checkpoints have unclear or varying
  licences and need more VRAM than a 2-4 GB laptop GPU offers comfortably.
* **MT3**: heavy JAX research stack; Basic Pitch + pYIN is far lighter and runs on CPU.
* **Essentia**: AGPL-3.0 and no clear gain over librosa for what is needed here.
* **madmom**: pretrained models are licensed non-commercial.

The Demucs weight licence matters if you distribute or sell output that depends on it.
This file is not legal advice.

## Optional engines (0.4.0), downloaded by the user, never bundled
| Component | Code | Model weights |
|---|---|---|
| SheetSage2 (m-a-p), on MERT-v2 | shipped with the model | CC BY-NC 4.0: **non-commercial only** |
| MuScriptor (Kyutai, Mirelo) | MIT | CC BY-NC 4.0: **non-commercial only**, licence must be accepted on Hugging Face |
| Mel-Band RoFormer (Kimberley Jensen) | BS-RoFormer 0.3.10, MIT | MIT on the model card |
