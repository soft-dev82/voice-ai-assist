"""PySide6 main window wiring the voice loop together.

Heavy work (transcription, speaking) runs in worker threads so the UI never
freezes. The flow:
    click Talk -> record -> click Stop -> transcribe -> brain replies -> speak
A text box offers the same loop without using your voice.
"""

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import config
from assistant.brain import Brain
from assistant.stt import Recorder, Transcriber
from assistant.tts import Speaker


class TranscribeWorker(QThread):
    finished = Signal(str)

    def __init__(self, transcriber, audio):
        super().__init__()
        self._transcriber = transcriber
        self._audio = audio

    def run(self):
        text = self._transcriber.transcribe(self._audio)
        self.finished.emit(text)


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
        self.setWindowTitle(config.APP_NAME)
        self.resize(560, 640)

        self._recorder = Recorder()
        self._transcriber = Transcriber()
        self._brain = Brain()
        self._speaker = Speaker()
        self._recording = False
        self._workers = []  # keep references so threads aren't garbage-collected

        self._build_ui()
        self._add_message("Assistant", "Hi! Press Talk and speak, or type below.")

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log)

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

    # --- Conversation display ---
    def _add_message(self, who, text):
        self.log.append(f"<b>{who}:</b> {text}")

    # --- Voice path ---
    def _toggle_recording(self):
        if not self._recording:
            self._recorder.start()
            self._recording = True
            self.talk_button.setText("⏹  Stop")
            self.status.setText("Listening...")
        else:
            audio = self._recorder.stop()
            self._recording = False
            self.talk_button.setText("\U0001F3A4  Talk")
            self.status.setText("Transcribing...")
            worker = TranscribeWorker(self._transcriber, audio)
            worker.finished.connect(self._on_transcribed)
            self._workers.append(worker)
            worker.start()

    def _on_transcribed(self, text):
        if not text:
            self.status.setText("Didn't catch that.")
            return
        self._add_message("You", text)
        self._handle(text)

    # --- Text path ---
    def _send_typed(self):
        text = self.text_input.text().strip()
        if not text:
            return
        self.text_input.clear()
        self._add_message("You", text)
        self._handle(text)

    # --- Shared: brain + speak ---
    def _handle(self, text):
        reply = self._brain.respond(text)
        self._add_message("Assistant", reply)
        self.status.setText("Ready.")
        worker = SpeakWorker(self._speaker, reply)
        self._workers.append(worker)
        worker.start()
