"""The signature 'thinking' stage.

When the user submits input (typed or transcribed from speech), the words appear
spread around an open space and then spiral inward, rotating and fading into a
central void — visually representing the assistant taking time to think. When the
animation completes, `thinking_finished` fires and the response is revealed in the
same space.
"""

import math
import random

from PySide6.QtCore import Qt, QElapsedTimer, QPointF, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget


class SpiralView(QWidget):
    thinking_finished = Signal()

    DURATION_MS = 4800  # how long the "thinking" spiral runs (slower = calmer)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(380)
        self._words = []
        self._seeds = []           # per-word (base_angle, stagger)
        self._progress = 0.0
        self._mode = "idle"        # idle | thinking | response
        self._emitted = False      # thinking_finished fired for the current run
        self._response = ""
        self._idle_hint = ""
        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 fps
        self._timer.timeout.connect(self._tick)

    # --- public API ---
    def set_idle_hint(self, text: str):
        self._idle_hint = text
        if self._mode == "idle":
            self.update()

    def start_thinking(self, text: str):
        self._words = text.split() or ["..."]
        n = len(self._words)
        self._seeds = []
        for i in range(n):
            base_angle = (i / n) * 2 * math.pi + random.uniform(-0.35, 0.35)
            stagger = (i / max(1, n)) * 0.35   # words peel into the void in sequence
            self._seeds.append((base_angle, stagger))
        self._mode = "thinking"
        self._progress = 0.0
        self._response = ""
        self._emitted = False   # has thinking_finished fired for this run yet?
        self._clock.restart()
        self._timer.start()
        self.update()

    def show_response(self, text: str):
        # The reply landed — stop the waiting loop and reveal it.
        self._timer.stop()
        self._mode = "response"
        self._response = text
        self.update()

    # --- animation driver ---
    def _tick(self):
        t = self._clock.elapsed() / self.DURATION_MS
        if t >= 1.0:
            # The inward spiral is done. Fire thinking_finished ONCE so the reply
            # can be revealed as soon as it's ready — but DON'T stop the timer.
            # Keep ticking a gentle "waiting" pulse so a slow brain (e.g. scanning
            # several websites) never leaves the stage looking frozen. show_response()
            # stops the timer when the answer arrives.
            self._progress = 1.0
            if not self._emitted:
                self._emitted = True
                self.thinking_finished.emit()
            self.update()
            return
        self._progress = t
        self.update()

    @staticmethod
    def _ease(x: float) -> float:
        # Accelerate as words approach the void.
        return x * x * (3 - 2 * x) * x  # smoothstep, biased inward

    # --- painting ---
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        cx, cy = rect.width() / 2, rect.height() / 2

        if self._mode == "response":
            # Response gets its own calm background (no bright core) so text reads.
            self._paint_response(p, rect, cx, cy)
        elif self._mode == "thinking":
            # Only the thinking state shows the bright void core.
            self._paint_background(p, rect, cx, cy)
            self._paint_spiral(p, rect, cx, cy)
        else:
            self._paint_idle(p, rect, cx, cy)

    def _paint_background(self, p, rect, cx, cy):
        p.fillRect(rect, QColor(6, 14, 11))
        radius = max(rect.width(), rect.height()) / 2
        grad = QRadialGradient(cx, cy, radius)
        grad.setColorAt(0.0, QColor(8, 70, 48))    # deep emerald glow
        grad.setColorAt(0.18, QColor(5, 34, 25))
        grad.setColorAt(1.0, QColor(4, 12, 9))
        p.fillRect(rect, grad)
        # The void core.
        p.setBrush(QColor(0, 0, 0))
        p.setPen(QPen(QColor(24, 200, 130, 210), 2))
        p.drawEllipse(QPointF(cx, cy), 9, 9)

    def _paint_idle(self, p, rect, cx, cy):
        # Calm, even background with no bright center, so the greeting stays readable.
        p.fillRect(rect, QColor(6, 16, 12))
        radius = max(rect.width(), rect.height()) / 2
        grad = QRadialGradient(cx, cy, radius)
        grad.setColorAt(0.0, QColor(9, 30, 22))
        grad.setColorAt(1.0, QColor(4, 11, 8))
        p.fillRect(rect, grad)

        if not self._idle_hint:
            return
        p.setPen(QColor(210, 240, 224))
        p.setFont(QFont("Helvetica Neue", 16))
        p.drawText(rect.adjusted(40, 40, -40, -40),
                   Qt.AlignCenter | Qt.TextWordWrap, self._idle_hint)

    def _paint_spiral(self, p, rect, cx, cy):
        max_radius = min(rect.width(), rect.height()) * 0.42
        turns = 2.3
        font = QFont("Helvetica Neue", 16)
        p.setFont(font)
        for word, (base_angle, stagger) in zip(self._words, self._seeds):
            denom = max(0.0001, 1.0 - stagger)
            lt = max(0.0, min(1.0, (self._progress - stagger) / denom))
            e = self._ease(lt)
            radius = max_radius * (1.0 - e)
            angle = base_angle + lt * turns * 2 * math.pi
            x = cx + radius * math.cos(angle)
            y = cy + radius * math.sin(angle)
            opacity = max(0.0, 1.0 - e)
            scale = 0.45 + 0.55 * (1.0 - e)

            p.save()
            p.translate(x, y)
            p.rotate(math.degrees(angle) + 90)
            p.scale(scale, scale)
            color = QColor(46, 220, 140)  # emerald, fading as it nears the void
            color.setAlphaF(opacity)
            p.setPen(color)
            w = p.fontMetrics().horizontalAdvance(word)
            p.drawText(int(-w / 2), 0, word)
            p.restore()

        # Once the words have spiraled in, if we're still waiting on the reply,
        # sweep a slim arc around the void so it reads as "still working," not hung.
        if self._emitted:
            self._paint_waiting(p, cx, cy)

    def _paint_waiting(self, p, cx, cy):
        elapsed = self._clock.elapsed()
        # A 100°-ish arc rotating ~once per 1.2s.
        start = int((elapsed / 1200.0 * 360) % 360) * 16
        span = 100 * 16
        # Gentle radius pulse so the void "breathes".
        r = 24 + 4 * math.sin(elapsed / 500.0)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(46, 220, 140, 210), 3))
        p.drawArc(int(cx - r), int(cy - r), int(2 * r), int(2 * r), start, span)
        # A fainter counter-arc for a richer, orbiting feel.
        p.setPen(QPen(QColor(24, 200, 130, 110), 2))
        p.drawArc(int(cx - r), int(cy - r), int(2 * r), int(2 * r),
                  (start + 180 * 16) % (360 * 16), span)

    def _paint_response(self, p, rect, cx, cy):
        # Flat dark background — no bright center glow, nothing bleeds through text.
        p.fillRect(rect, QColor(6, 16, 12))

        # Solid (opaque) dark panel behind the text for guaranteed contrast.
        panel = rect.adjusted(34, 56, -34, -56)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(8, 22, 16))
        p.drawRoundedRect(panel, 18, 18)
        p.setPen(QPen(QColor(34, 170, 115, 160), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(panel, 18, 18)

        p.setPen(QColor(224, 250, 236))
        p.setFont(QFont("Helvetica Neue", 18))
        p.drawText(panel.adjusted(22, 22, -22, -22),
                   Qt.AlignCenter | Qt.TextWordWrap, self._response)
