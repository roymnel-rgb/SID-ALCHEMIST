"""Analogue VU meters and LED bar meters."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QWidget

VU_REFERENCE_DBFS = -14.0      # 0 VU


class VUMeter(QWidget):
    """Needle meter with the 300 ms ballistics of a VU meter."""

    def __init__(self, label: str):
        super().__init__()
        self.label, self.vu, self.value = label, -30.0, 0.0
        self.setMinimumSize(170, 100)

    def feed(self, block: np.ndarray, dt: float):
        rms = float(np.sqrt(np.mean(block ** 2))) if block.size else 0.0
        target = 10 ** ((20 * math.log10(rms + 1e-9) - VU_REFERENCE_DBFS) / 20)
        self.value += (target - self.value) * (1 - math.exp(-dt / 0.065))
        self.vu = 20 * math.log10(self.value + 1e-9)
        self.update()

    @staticmethod
    def _angle(vu: float) -> float:
        frac = 10 ** (max(-40.0, min(3.0, vu)) / 20) / 10 ** (3 / 20)    # linear in voltage
        return math.radians(140 - 100 * frac)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        face = QLinearGradient(0, 0, 0, h)
        face.setColorAt(0, QColor("#f7ecc9"))
        face.setColorAt(1, QColor("#e3cf95"))
        p.setBrush(face)
        p.setPen(QPen(QColor("#3a3226"), 3))
        p.drawRoundedRect(QRectF(2, 2, w - 4, h - 4), 8, 8)
        centre = QPointF(w / 2, h * 1.12)
        r = min(w * 0.55, h * 0.86)
        point = lambda a, k: QPointF(centre.x() + math.cos(a) * r * k, centre.y() - math.sin(a) * r * k)
        p.setFont(QFont("Sans", 7, QFont.Bold))
        for mark in (-20, -10, -7, -5, -3, -2, -1, 0, 1, 2, 3):
            a, red = self._angle(mark), mark > 0
            p.setPen(QPen(QColor("#b3261e" if red else "#3a3226"), 1.5))
            p.drawLine(point(a, 0.96), point(a, 1.05))
            if mark in (-20, -10, -5, -3, 0, 3):
                q = point(a, 1.17)
                p.drawText(QRectF(q.x() - 12, q.y() - 6, 24, 12), Qt.AlignCenter, str(abs(mark)))
        p.setPen(QPen(QColor("#b3261e"), 3))
        arc = QRectF(centre.x() - r, centre.y() - r, 2 * r, 2 * r)
        start = math.degrees(self._angle(3))
        p.drawArc(arc, int(start * 16), int((math.degrees(self._angle(0)) - start) * 16))
        p.setPen(QColor("#3a3226"))
        p.drawText(QRectF(0, h * 0.55, w, 14), Qt.AlignCenter, f"VU  {self.label}")
        p.setClipRect(QRectF(3, 3, w - 6, h - 6))
        p.setPen(QPen(QColor("#141414"), 2))
        p.drawLine(centre, point(self._angle(self.vu), 1.03))


class LEDMeter(QWidget):
    """Stereo peak meter in 30 segments with peak hold."""
    FLOOR, SEGMENTS = -48.0, 30

    def __init__(self):
        super().__init__()
        self.level = [self.FLOOR] * 2
        self.hold = [self.FLOOR] * 2
        self.age = [0.0] * 2
        self.setMinimumSize(260, 46)

    def feed(self, block: np.ndarray, dt: float):
        for ch in range(2):
            peak = float(np.max(np.abs(block[ch]))) if block.size else 0.0
            db = max(self.FLOOR, 20 * math.log10(peak + 1e-9))
            self.level[ch] = max(db, self.level[ch] - 24 * dt)
            self.age[ch] += dt
            if db >= self.hold[ch] or self.age[ch] > 1.5:
                self.hold[ch], self.age[ch] = db, 0.0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#0c0c10"))
        seg = (w - 22) / self.SEGMENTS
        for ch, name in enumerate("LR"):
            y = 5 + ch * (h - 6) / 2
            p.setPen(QColor("#999"))
            p.drawText(QRectF(2, y, 14, (h - 14) / 2), Qt.AlignCenter, name)
            held = int((self.hold[ch] - self.FLOOR) / -self.FLOOR * self.SEGMENTS) - 1
            for i in range(self.SEGMENTS):
                db = self.FLOOR + (i + 1) * -self.FLOOR / self.SEGMENTS
                on = self.level[ch] >= db or i == held
                colour = QColor("#ff3b30" if db > -3 else "#ffcc00" if db > -12 else "#34e06a")
                if not on:
                    colour = colour.darker(520)
                p.fillRect(QRectF(19 + i * seg, y, seg - 2, (h - 14) / 2), colour)
