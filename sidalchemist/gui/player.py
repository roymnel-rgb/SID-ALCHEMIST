"""Preview playback with sample-accurate A/B switching between original and remix."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

from ..audio import SR

TICK_MS = 15


class Player(QObject):
    tick = Signal(float, object)      # position in seconds, audible block (2, n)
    state_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self.tracks: dict[str, np.ndarray] = {}
        self.current = "remix"
        self.pos = 0                  # next frame to hand to the device
        self.sink = self.io = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._pump)
        self.error = ""

    def set_track(self, name: str, audio: np.ndarray | None):
        if audio is None:
            self.tracks.pop(name, None)
        else:
            self.tracks[name] = audio

    def length(self) -> int:
        a = self.tracks.get(self.current)
        return 0 if a is None else a.shape[1]

    @property
    def playing(self) -> bool:
        return self.timer.isActive()

    def play(self):
        if self.playing or not self.length():
            return
        fmt = QAudioFormat()
        fmt.setSampleRate(SR)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.Int16)
        device = QMediaDevices.defaultAudioOutput()
        if device.isNull():
            self.error = "No audio output device was found."
            return
        self.sink = QAudioSink(device, fmt)
        self.sink.setBufferSize(SR * 4 // 8)           # 125 ms
        self.io = self.sink.start()
        if self.pos >= self.length():
            self.pos = 0
        self.timer.start(TICK_MS)
        self.state_changed.emit(True)

    def pause(self):
        if self.sink:
            self.pos = self._audible()
            self.sink.stop()
            self.sink = self.io = None
        self.timer.stop()
        self.state_changed.emit(False)

    def stop(self):
        self.pause()
        self.pos = 0
        self.tick.emit(0.0, np.zeros((2, 0)))

    def seek(self, seconds: float):
        was = self.playing
        if was:
            self.pause()
        self.pos = int(max(0, min(seconds * SR, self.length())))
        if was:
            self.play()
        else:
            self.tick.emit(self.pos / SR, np.zeros((2, 0)))

    def _audible(self) -> int:
        if not self.sink:
            return self.pos
        queued = (self.sink.bufferSize() - self.sink.bytesFree()) // 4
        return max(0, self.pos - queued)

    def _pump(self):
        audio = self.tracks.get(self.current)
        if audio is None or self.io is None:
            return self.pause()
        frames = min(self.sink.bytesFree() // 4, audio.shape[1] - self.pos)
        if frames > 0:
            block = audio[:, self.pos:self.pos + frames]
            data = (np.clip(block.T, -1, 1) * 32767).astype(np.int16).tobytes()
            self.pos += self.io.write(data) // 4
        now = self._audible()
        self.tick.emit(now / SR, audio[:, max(0, now - SR // 50):now])
        if self.pos >= audio.shape[1] and now >= audio.shape[1] - SR // 50:
            self.stop()
