"""Multitrack view of what every SID voice plays."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..model import LOW_CONFIDENCE

COLOURS = {"lead": "#7ee0ff", "vocal": "#ff9bd2", "bass": "#ffb454", "arp": "#a6e26a", "pad": "#8d8cf0",
           "counter": "#e8d86a", "drums": "#d0d0d0"}
DRUM_COLOURS = {"kick": "#ff6b5e", "snare": "#e8e8e8", "hat": "#8a8a96"}
LABEL_W, HEAD_H, ROW_H = 150, 36, 34
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class Timeline(QWidget):
    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.arr = self.score = None
        self.position = 0.0
        self.pps = 40.0            # pixels per second
        self.setMinimumHeight(200)

    def set_data(self, arr, score):
        self.arr, self.score = arr, score
        self._resize()

    def set_zoom(self, pps: float):
        self.pps = pps
        self._resize()

    def _resize(self):
        if self.arr:
            self.setMinimumSize(int(LABEL_W + self.score.duration * self.pps + 40),
                                HEAD_H + ROW_H * len(self.arr.voices))
        self.update()

    def set_position(self, t: float):
        self.position = t
        self.update()

    def mousePressEvent(self, e):
        if self.arr and e.position().x() > LABEL_W:
            self.seek.emit((e.position().x() - LABEL_W) / self.pps)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#14141c"))
        if not self.arr:
            p.setPen(QColor("#888"))
            p.drawText(self.rect(), Qt.AlignCenter, "Import a song to see its SID arrangement here.")
            return
        clip = event.rect()
        x = lambda t: LABEL_W + t * self.pps
        t0, t1 = (clip.left() - LABEL_W) / self.pps - 1, (clip.right() - LABEL_W) / self.pps + 1
        p.setPen(QColor("#c9c9d6"))
        for s in self.score.sections:
            p.drawText(int(x(s.start)) + 4, 14, s.label)
            p.drawLine(int(x(s.start)), 0, int(x(s.start)), 17)
        p.setPen(QColor("#8fa0c0"))
        for c in self.score.chords:
            if c.end >= t0 and c.start <= t1:
                suffix = {"maj": "", "min": "m", "dim": "°"}[c.quality]
                p.drawText(int(x(c.start)) + 3, 31, NAMES[c.root] + suffix)
        for row, v in enumerate(self.arr.voices):
            y = HEAD_H + row * ROW_H
            p.fillRect(QRectF(0, y, self.width(), ROW_H - 2), QColor("#1c1c27" if v.chip % 2 == 0 else "#202030"))
            pitches = [e.pitch for e in v.events if e.kind in ("note", "arp")]
            lo, hi = (min(pitches), max(pitches)) if pitches else (0, 1)
            for e in v.events:
                if e.end < t0 or e.start > t1:
                    continue
                width = max(2.0, (e.end - e.start) * self.pps - 1)
                if e.kind in DRUM_COLOURS:
                    h = {"kick": 16, "snare": 12, "hat": 6}[e.kind]
                    p.fillRect(QRectF(x(e.start), y + ROW_H - 5 - h, width, h), QColor(DRUM_COLOURS[e.kind]))
                    continue
                rel = (e.pitch - lo) / max(1, hi - lo)
                rect = QRectF(x(e.start), y + 3 + (1 - rel) * (ROW_H - 14), width, 7)
                colour = QColor(COLOURS.get(v.lane.role, "#ccc"))
                if e.confidence < LOW_CONFIDENCE:      # doubtful transcription: hatched
                    p.setPen(QPen(colour, 1))
                    p.setBrush(QBrush(colour, Qt.BDiagPattern))
                    p.drawRect(rect)
                else:
                    p.fillRect(rect, colour)
        p.setPen(QPen(QColor("#ff4060"), 1))
        p.drawLine(int(x(self.position)), 0, int(x(self.position)), self.height())
        left = self.visibleRegion().boundingRect().left()      # sticky voice labels
        for row, v in enumerate(self.arr.voices):
            y = HEAD_H + row * ROW_H
            p.fillRect(QRectF(left, y, LABEL_W - 4, ROW_H - 2), QColor("#2a2a3a"))
            p.setPen(QColor("#e6e6f0"))
            name = v.instrument.name if v.instrument else "SID percussion"
            if v.modulator_for is not None:
                name = "modulator"
            p.drawText(QRectF(left + 6, y + 1, LABEL_W - 12, 16), Qt.AlignVCenter,
                       f"SID{v.chip + 1}·V{v.voice + 1}  {v.lane.role}")
            p.setPen(QColor("#9a9ab0"))
            p.drawText(QRectF(left + 6, y + 16, LABEL_W - 12, 14), Qt.AlignVCenter, name)
