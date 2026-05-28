"""PySide6 main window.

Flow for every input (typed or spoken):
    input -> spiral "thinking" animation -> reveal + speak the reply
Heavy work (transcription, speaking) runs in worker threads so the UI never
freezes. A text box offers the same loop without using your voice.
"""

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import config
from assistant import store
from assistant.brain import Brain
from assistant.stt import Recorder, Transcriber
from assistant.tts import Speaker
from ui.spiral_view import SpiralView


class TranscribeWorker(QThread):
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, transcriber, audio):
        super().__init__()
        self._transcriber = transcriber
        self._audio = audio

    def run(self):
        try:
            self.finished.emit(self._transcriber.transcribe(self._audio))
        except Exception as exc:  # surface failures instead of dying silently
            self.failed.emit(str(exc))


class SpeakWorker(QThread):
    def __init__(self, speaker, text):
        super().__init__()
        self._speaker = speaker
        self._text = text

    def run(self):
        self._speaker.speak(self._text)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._name = self._resolve_name()
        self.setWindowTitle(self._name)
        self.resize(600, 700)

        self._recorder = Recorder()
        self._transcriber = Transcriber()
        self._brain = Brain(self._name)
        self._speaker = Speaker()
        self._recording = False
        self._pending_reply = ""
        self._workers = []  # keep references so threads aren't garbage-collected

        # Silence detection: poll the mic level while recording and auto-stop.
        self._silence_ms = 0
        self._speech_seen = False
        self._silence_timer = QTimer(self)
        self._silence_timer.setInterval(100)
        self._silence_timer.timeout.connect(self._check_silence)

        self._build_ui()

    # --- naming ---
    def _resolve_name(self) -> str:
        name = store.get_assistant_name()
        if name:
            return name
        text, ok = QInputDialog.getText(
            self, "Name your assistant", "What would you like to name your assistant?"
        )
        name = text.strip() if ok and text.strip() else config.APP_NAME
        store.set_assistant_name(name)
        return name

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)

        self.stage = SpiralView()
        self.stage.set_idle_hint(f"Hi, I'm {self._name}.\nPress Talk and speak, or type below.")
        self.stage.thinking_finished.connect(self._on_thinking_done)
        layout.addWidget(self.stage)

        self.status = QLabel("Ready.")
        layout.addWidget(self.status)

        self.talk_button = QPushButton("\U0001F3A4  Talk")
        self.talk_button.clicked.connect(self._toggle_recording)
        layout.addWidget(self.talk_button)

        row = QHBoxLayout()
        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Or type a message and press Enter...")
        self.text_input.returnPressed.connect(self._send_typed)
        send = QPushButton("Send")
        send.clicked.connect(self._send_typed)
        row.addWidget(self.text_input)
        row.addWidget(send)
        layout.addLayout(row)

        self.setCentralWidget(central)

    # --- voice path ---
    def _toggle_recording(self):
        if not self._recording:
            self._recorder.start()
            self._recording = True
            self._silence_ms = 0
            self._speech_seen = False
            self._silence_timer.start()
            self.talk_button.setText("⏹  Stop")
            self.status.setText("Listening...")
        else:
            self._finish_recording()

    def _check_silence(self):
        """Auto-stop after a stretch of quiet, once the user has actually spoken."""
        if not self._recording:
            return
        if self._recorder.level() >= config.SILENCE_RMS:
            self._speech_seen = True
            self._silence_ms = 0
        elif self._speech_seen:
            self._silence_ms += self._silence_timer.interval()
            if self._silence_ms >= config.SILENCE_HANG_MS:
                self._finish_recording()

    def _finish_recording(self):
        self._silence_timer.stop()
        audio = self._recorder.stop()
        self._recording = False
        self.talk_button.setText("\U0001F3A4  Talk")
        self.status.setText("Transcribing...")
        worker = TranscribeWorker(self._transcriber, audio)
        worker.finished.connect(self._on_transcribed)
        worker.failed.connect(self._on_transcribe_failed)
        self._workers.append(worker)
        worker.start()

    def _on_transcribed(self, text):
        if not text.strip():
            self.status.setText("Didn't catch that. Try again.")
            return
        self._handle(text)

    def _on_transcribe_failed(self, message):
        self.status.setText(f"Voice error: {message}")

    # --- text path ---
    def _send_typed(self):
        text = self.text_input.text().strip()
        if not text:
            return
        self.text_input.clear()
        self._handle(text)

    # --- shared: animate, then reveal + speak ---
    def _handle(self, text):
        # Compute the reply now; reveal it after the thinking animation finishes.
        # (When the brain becomes a real LLM, run it in a thread during the spiral.)
        self._pending_reply = self._brain.respond(text)
        self.status.setText("Thinking...")
        self.stage.start_thinking(text)

    def _on_thinking_done(self):
        reply = self._pending_reply
        self.stage.show_response(reply)
        self.status.setText("Ready.")
        worker = SpeakWorker(self._speaker, reply)
        self._workers.append(worker)
        worker.start()
